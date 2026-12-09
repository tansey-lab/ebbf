import functools
import logging
import math
import operator
from collections.abc import Iterator
from copy import deepcopy

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import torch
from scipy.sparse import csr_array
from torch.utils.data import Dataset, IterableDataset

from ebbf.data.patch import NuclearBatch
from ebbf.data.utils import RTree, TensorSequence, TorchCSR

logger = logging.getLogger(__name__)

## TxPatchDataset reads the transcripts of this many consecutive boxes in one
## scan of the transcript file
BOXES_PER_SCAN = 32


class NuclearPatchDataset(Dataset):
    def __init__(
        self,
        nuc2xy: np.ndarray,  ## n_nucs x 2
        nuc2total_gene_count: np.ndarray,  ## n_nucs
        nuc2gene_probs: csr_array,  ## n_nucs x n_genes
        nuc2cell_count: np.ndarray,
        punch_bounds: np.ndarray,  ## n_punches x 4 (minx, miny, maxx, maxy)
        patch_size: float,
        patch_padding: float,
        dataset_size: int,
        min_nucs: int = 5,
        nuc2ellipse_mat: np.ndarray | None = None,  ## n_nucs x 2 x 2
        cell_triangle_num: np.ndarray | None = None,
        cell_triangle_xy: np.ndarray | None = None,
        cell_triangle_probs: np.ndarray | None = None,
    ):

        self.n_punches: int = punch_bounds.shape[0]
        self.punch_scale_factor = torch.from_numpy(
            punch_bounds[:, [2, 3]] - punch_bounds[:, [0, 1]]
        ).float()
        self.punch_translate_factor = torch.from_numpy(punch_bounds[:, [0, 1]]).float()

        self.nuc2gene_probs = TorchCSR(nuc2gene_probs)
        self.n_genes: int = nuc2gene_probs.shape[1]
        self.nuc2total_gene_count = torch.from_numpy(nuc2total_gene_count).float()
        self.nuc2xy = torch.from_numpy(nuc2xy).float()
        self.nuc2ellipse_mat = (
            torch.from_numpy(nuc2ellipse_mat).float() if nuc2ellipse_mat is not None else None
        )
        # Store raw numpy array for lazy RTree initialization
        # (RTree uses C extension that doesn't survive fork())
        self._nuc2xy_numpy = nuc2xy
        self._rtree = None
        self._rtree_pid = None  # Track which process created the RTree
        self.nuc2cell_count = torch.from_numpy(nuc2cell_count).float()

        if cell_triangle_num is None:
            self.cell_polygons = None
        else:
            self.cell_polygons = TensorSequence(
                seqlens=torch.from_numpy(cell_triangle_num).long(),
                cell_triangle_xy=torch.from_numpy(cell_triangle_xy).float(),
                cell_triangle_probs=torch.from_numpy(cell_triangle_probs).float(),
            )

        self.patch_size = patch_size
        self.patch_padding = patch_padding
        self.min_nucs = min_nucs
        self.dataset_size = dataset_size

    @property
    def rtree(self):
        """Lazy initialization of RTree to handle fork() correctly.

        The rtree library uses C extensions that don't survive fork().
        By checking the process ID, we ensure each forked process creates
        its own RTree instance.
        """
        import os

        current_pid = os.getpid()
        if self._rtree is None or self._rtree_pid != current_pid:
            self._rtree = RTree(self._nuc2xy_numpy)
            self._rtree_pid = current_pid
        return self._rtree

    def __len__(self):
        n = self.dataset_size
        return n

    def _sample_patch(self):
        ## Sample a patch from the data region
        n_nuc = 0
        n_tries = 0
        while n_nuc < self.min_nucs:
            n_tries += 1
            if n_tries % 10000 == 0:
                logger.warning(
                    f"_sample_patch: {n_tries} tries to find patch with "
                    f">={self.min_nucs} nuclei (found {n_nuc})"
                )

            ## Sample a punch (box) uniformly, then the patch center uniformly within it
            punch_idx: int = torch.randint(self.n_punches, size=()).item()
            patch_center = torch.rand(1, 2)
            patch_center = (
                self.punch_scale_factor[punch_idx] * patch_center
                + self.punch_translate_factor[punch_idx]
            )

            idx = self.rtree.lookup_center_radius(
                x_center=patch_center[0, 0].item(),
                y_center=patch_center[0, 1].item(),
                radius=(0.5 * self.patch_size + self.patch_padding),
            )

            nuc2xy = self.nuc2xy[idx]

            ## Count the number of nuclei that fall within the actual patch
            inner_min = patch_center - 0.5 * self.patch_size
            inner_max = patch_center + 0.5 * self.patch_size
            inner_min_mask = (inner_min <= nuc2xy).all(axis=-1)  ## n_nuc
            inner_max_mask = (inner_max >= nuc2xy).all(axis=-1)  ## n_nuc
            inner_mask = inner_min_mask & inner_max_mask
            n_nuc = torch.count_nonzero(inner_mask).item()

        nuc2genes_idx_seq, nuc2genes_probs_seq, nuc2genes_seqlens = (
            self.nuc2gene_probs.slice_rows_sequence(idx)
        )
        nuc2total_gene_count = self.nuc2total_gene_count[idx]
        nuc2cell_count = self.nuc2cell_count[idx]

        result = {
            "patch_center": patch_center,
            "nuc_idx": idx,
            "nuc2xy": nuc2xy,
            "nuc2total_gene_count": nuc2total_gene_count,
            "nuc2cell_count": nuc2cell_count,
            "nuc2genes_idx_seq": nuc2genes_idx_seq,
            "nuc2genes_probs_seq": nuc2genes_probs_seq,
            "nuc2genes_seqlens": nuc2genes_seqlens,
        }

        if self.nuc2ellipse_mat is not None:
            result["nuc2ellipse_mat"] = self.nuc2ellipse_mat[idx]
        else:
            result["nuc2ellipse_mat"] = torch.zeros(1)

        if self.cell_polygons is not None:
            cell_result = self.cell_polygons.slice(idx)
            result["nuc2cell_triangle_xy"] = cell_result["cell_triangle_xy"]
            result["nuc2cell_triangle_probs"] = cell_result["cell_triangle_probs"]
            result["nuc2cell_triangle_seqlens"] = cell_result["seqlens"]

        return result

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self._sample_patch()


class MultiNuclearPatchDataset(Dataset):
    """Draw each patch from one of several NuclearPatchDatasets, chosen at random.

    Every patch is self-contained (its nuclei, gene distributions and polygons come from
    a single dataset), so batches can freely mix datasets. The children must share one
    gene panel (see ``ebbf.data.st_dataset.build_gene_panel``).
    """

    def __init__(
        self,
        datasets: list[NuclearPatchDataset],
        weights: np.ndarray,
        dataset_size: int,
    ):
        if len(datasets) == 0:
            raise ValueError("MultiNuclearPatchDataset needs at least one dataset")
        n_genes = {d.n_genes for d in datasets}
        if len(n_genes) != 1:
            raise ValueError(f"Datasets must share one gene panel; got n_genes={n_genes}")
        has_polygons = {d.cell_polygons is not None for d in datasets}
        if len(has_polygons) != 1:
            raise ValueError(
                "Datasets must all have cell polygons or all lack them, so patches can be "
                "batched together"
            )
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(datasets),) or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(f"Invalid dataset weights: {weights}")
        self.datasets = datasets
        self.weights = torch.from_numpy(weights / weights.sum()).double()
        self.n_genes: int = n_genes.pop()
        self.dataset_size = dataset_size

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        k = torch.multinomial(self.weights, 1).item()
        return self.datasets[k]._sample_patch()


def nuclear_patch_collate_fn(batch: tuple[dict[str, torch.Tensor]]):
    batch = NuclearBatch(
        patch_center=torch.concat([x["patch_center"] for x in batch], dim=0),
        nuc_idx=torch.concat([x["nuc_idx"] for x in batch], dim=0),
        nuc2xy=torch.concat([x["nuc2xy"] for x in batch], dim=0),
        nuc2total_gene_count=torch.concat([x["nuc2total_gene_count"] for x in batch], dim=0),
        nuc2cell_count=torch.concat([x["nuc2cell_count"] for x in batch], dim=0),
        nuc2genes_idx_seq=torch.concat([x["nuc2genes_idx_seq"] for x in batch], dim=0),
        nuc2genes_probs_seq=torch.concat([x["nuc2genes_probs_seq"] for x in batch], dim=0),
        nuc2ellipse_mat=torch.concat([x["nuc2ellipse_mat"] for x in batch], dim=0),
        nuc2genes_seqlens=torch.concat([x["nuc2genes_seqlens"] for x in batch], dim=0),
        nuc_seqlens=torch.tensor([x["nuc2xy"].shape[0] for x in batch]),
        nuc2cell_triangle_xy=torch.concat([x["nuc2cell_triangle_xy"] for x in batch], dim=0),
        nuc2cell_triangle_probs=torch.concat([x["nuc2cell_triangle_probs"] for x in batch], dim=0),
        nuc2cell_triangle_seqlens=torch.concat(
            [x["nuc2cell_triangle_seqlens"] for x in batch], dim=0
        ),
    )
    return batch


class TxPatchDataset(IterableDataset):
    def __init__(
        self,
        boxes: np.ndarray,  ## xmin, ymin, xmax, ymax
        tx_dataset: ds.Dataset,
        nuc_xy: np.ndarray,
        genes: np.ndarray,
        patch_size: float,  # width = height
        patch_padding: float,
        overlap: float,  # x_overlap = y_overlap
        max_tx: int,
        shuffle: bool = False,
        nuc_ellipse_mat: np.ndarray | None = None,
        x_col: str = "x",
        y_col: str = "y",
        output_genes: np.ndarray | None = None,
    ):
        """``genes`` is the model's gene panel and sets ``tx_gene_idx`` (the model input).

        ``output_genes`` (optional) is the slide's own panel. When set, each element also
        carries ``tx_out_gene_idx``, the gene's index in that panel, which is what gets
        written to inference shards as ``tx_gene_idx`` for older consumers. Shards also
        carry the gene names (``feature_name``, see ``output_gene_names``), so they do
        not depend on any panel's numbering.
        """

        self.boxes = boxes
        self.patch_padding = patch_padding
        self.patch_size = patch_size
        self.overlap = overlap
        self.tx_dataset = tx_dataset
        self.nuc_xy = nuc_xy
        self.nmax = max_tx
        self.shuffle = shuffle
        self.nuc_ellipse_mat = nuc_ellipse_mat
        self.x_col = x_col
        self.y_col = y_col
        self.gene2idx = {str(x): i for i, x in enumerate(genes)}
        self._warned_unknown_genes = False
        self.out_gene2idx = (
            {str(x): i for i, x in enumerate(output_genes)} if output_genes is not None else None
        )
        ## Names for the indices written to shards (tx_out_gene_idx if set, else tx_gene_idx)
        self.output_gene_names = np.asarray(
            output_genes if output_genes is not None else genes
        ).astype(str)

        # Calculate patch grid
        self.step_size = patch_size - overlap
        self.patch_coords = []
        self._box_patch_counts = []
        for box_idx, (xmin, ymin, xmax, ymax) in enumerate(self.boxes):
            nx_patches = math.ceil((xmax - xmin - overlap) / self.step_size)
            ny_patches = math.ceil((ymax - ymin - overlap) / self.step_size)
            self._box_patch_counts.append((nx_patches, ny_patches))
            self.patch_coords.extend(
                [(box_idx, i, j) for i in range(nx_patches) for j in range(ny_patches)]
            )
        self.seeds = {x: (i + 100) for i, x in enumerate(self.patch_coords)}

        ## Gene transcripts of the boxes whose patches are being generated, read
        ## for BOXES_PER_SCAN consecutive boxes at a time. Each process holds one
        ## group's transcripts in memory; because __iter__ walks patch_coords,
        ## which is grouped by box, the transcript file is scanned once per group
        ## of boxes instead of once per patch. Groups are drawn only from the
        ## boxes this process iterates over (see _set_scan_boxes), so DataLoader
        ## workers do not load each other's boxes.
        self._tx_columns = ["transcript_id", self.x_col, self.y_col, "feature_name"]
        self._cached_box_tx: dict[int, _TranscriptIndex] = {}
        self._set_scan_boxes(self.patch_coords)

    def __len__(self):
        return len(self.patch_coords)

    def __getstate__(self) -> dict:
        ## Do not ship cached transcripts to DataLoader workers; each worker
        ## loads its own boxes
        state = self.__dict__.copy()
        state["_cached_box_tx"] = {}
        return state

    def _set_scan_boxes(self, patches: list[tuple[int, int, int]]) -> None:
        """Set the boxes, in iteration order, that transcript scans are grouped from"""
        self._scan_boxes = list(dict.fromkeys(box_idx for box_idx, _, _ in patches))
        self._scan_box_pos = {b: i for i, b in enumerate(self._scan_boxes)}
        self._cached_box_tx = {}

    def _bounds_filter(self, xmin: float, xmax: float, ymin: float, ymax: float) -> ds.Expression:
        """Select transcripts inside the bounds, edges included"""
        min_cond = (ds.field(self.x_col) >= xmin) & (ds.field(self.y_col) >= ymin)
        max_cond = (ds.field(self.x_col) <= xmax) & (ds.field(self.y_col) <= ymax)
        return min_cond & max_cond

    def _box_bounds(self, box_idx: int) -> tuple[float, float, float, float]:
        """Get the union of a box's patch bounds; the last patches extend past the box"""
        nx_patches, ny_patches = self._box_patch_counts[box_idx]
        xmin, _, ymin, _ = self._get_patch_bounds(box_idx, 0, 0)
        _, xmax, _, ymax = self._get_patch_bounds(box_idx, nx_patches - 1, ny_patches - 1)
        return xmin, xmax, ymin, ymax

    def _box_transcripts(self, box_idx: int) -> "_TranscriptIndex":
        """Get the gene transcripts covering every patch of a box, indexed for patch queries"""
        ## The scan keeps file order and the bounds nest (group, box, patch), so a patch
        ## query selects the same rows, in the same order, as a filter over the full
        ## transcript file.
        if box_idx not in self._cached_box_tx:
            pos = self._scan_box_pos.get(box_idx)
            if pos is None:
                group = [box_idx]
            else:
                first = pos - pos % BOXES_PER_SCAN
                group = self._scan_boxes[first : first + BOXES_PER_SCAN]
            box_bounds = {b: self._box_bounds(b) for b in group}
            ## Keep only rows inside one of the boxes, so boxes far apart (e.g.
            ## different TMA punches) do not pull in the transcripts between
            ## them. The overall bounding box is redundant but lets the scan skip
            ## row groups by their min/max statistics.
            xmins, xmaxs, ymins, ymaxs = zip(*box_bounds.values(), strict=True)
            in_any_box = functools.reduce(
                operator.or_, (self._bounds_filter(*bounds) for bounds in box_bounds.values())
            )
            group_tx = self.tx_dataset.filter(
                ds.field("is_gene")
                & self._bounds_filter(min(xmins), max(xmaxs), min(ymins), max(ymaxs))
                & in_any_box
            ).to_table(self._tx_columns)
            ## One index serves every box of the group
            index = _TranscriptIndex(
                group_tx,
                x_col=self.x_col,
                y_col=self.y_col,
                ymin=min(ymins),
                gene2idx=self.gene2idx,
                out_gene2idx=self.out_gene2idx,
                bin_height=self.step_size,
            )
            self._cached_box_tx = {b: index for b in group}
        return self._cached_box_tx[box_idx]

    def _get_patch_bounds(
        self, box_idx: int, patch_i: int, patch_j: int
    ) -> tuple[float, float, float, float]:
        """Get the bounding box for patch (i, j)"""
        box_xmin, box_ymin, _, _ = self.boxes[box_idx]
        xmin = box_xmin + patch_i * self.step_size
        ymin = box_ymin + patch_j * self.step_size
        xmax = xmin + self.patch_size
        ymax = ymin + self.patch_size
        return xmin, xmax, ymin, ymax

    def _generate_subsets_for_patch(
        self, box_idx: int, patch_i: int, patch_j: int
    ) -> Iterator[dict]:
        """Generate all dataset elements for a single patch"""
        res = {}

        # Get patch bounds
        xmin, xmax, ymin, ymax = self._get_patch_bounds(box_idx, patch_i, patch_j)

        ## Patch-level info
        res["patch_center"] = torch.tensor(
            [[xmin + 0.5 * self.patch_size, ymin + 0.5 * self.patch_size]],
            dtype=torch.float32,
        )
        res["patch_indices"] = torch.tensor([[box_idx, patch_i, patch_j]], dtype=torch.int64)

        # Get the transcript info (rows in file order, as a filter of the file returns them)
        index = self._box_transcripts(box_idx)
        patch = index.query(xmin, xmax, ymin, ymax)
        n_tx = patch["transcript_id"].shape[0]

        ## No transcripts here, we create an empty element
        if n_tx == 0:
            return

        ## Genes outside the model's panel (possible when the model was trained on other
        ## slides) are dropped and left unassigned, like non-gene control transcripts.
        gene_idx = patch["gene_idx"]
        known = gene_idx >= 0
        if not known.all():
            if not self._warned_unknown_genes:
                logger.warning(
                    "Dropping transcripts of genes not in the model's gene panel "
                    "(e.g. %s); further drops are not logged.",
                    index.unknown_gene_names()[:20],
                )
                self._warned_unknown_genes = True
            patch = {k: v[known] for k, v in patch.items()}
            gene_idx = patch["gene_idx"]
            n_tx = gene_idx.shape[0]
            if n_tx == 0:
                return

        res["tx_xy"] = torch.from_numpy(np.stack((patch["x"], patch["y"]), axis=1)).float()
        res["tx_gene_idx"] = torch.from_numpy(gene_idx).long()
        if self.out_gene2idx is not None:
            res["tx_out_gene_idx"] = torch.from_numpy(patch["out_gene_idx"]).long()
        res["tx_nuc_idx"] = torch.from_numpy(np.full((n_tx,), fill_value=-1, dtype=np.int64)).long()
        res["tx_idx"] = torch.from_numpy(patch["transcript_id"]).long()

        ## Get nuclei info
        pad = self.patch_padding
        nuc_mask = (
            (self.nuc_xy[:, 0] > (xmin - pad))
            & (self.nuc_xy[:, 1] > (ymin - pad))
            & (self.nuc_xy[:, 0] < (xmax + pad))
            & (self.nuc_xy[:, 1] < (ymax + pad))
        )
        res["nuc_xy"] = torch.from_numpy(self.nuc_xy[nuc_mask]).float()

        if self.nuc_ellipse_mat is not None:
            res["nuc_ellipse_mat"] = torch.from_numpy(
                2 * self.nuc_ellipse_mat[nuc_mask] / self.patch_size
            ).float()

        res["n_nuc"] = res["nuc_xy"].shape[0]

        ## Standardize coordinates
        res["tx_xy"] = 2.0 * (res["tx_xy"] - res["patch_center"]) / self.patch_size
        res["nuc_xy"] = 2.0 * (res["nuc_xy"] - res["patch_center"]) / self.patch_size

        if n_tx <= self.nmax:
            res["n_tx"] = n_tx
            res["subset_index"] = 0
            yield res
        else:
            # Multiple subsets needed
            n_subsets = math.ceil(n_tx / self.nmax)

            # Shuffle points if requested
            if self.shuffle:
                ## There is a single seed per patch
                seed = self.seeds[box_idx, patch_i, patch_j]
                indices = torch.randperm(n_tx, generator=torch.Generator().manual_seed(seed))
            else:
                indices = torch.arange(n_tx)

            for subset_idx in range(n_subsets):
                start_idx = subset_idx * self.nmax
                end_idx = min(start_idx + self.nmax, n_tx)

                # If this is the last subset and it's smaller than nmax,
                # include some overlap to ensure we have exactly nmax points
                if ((end_idx - start_idx) < self.nmax) and subset_idx > 0:
                    start_idx = max(0, n_tx - self.nmax)
                    end_idx = n_tx

                sub_indices = indices[start_idx:end_idx]

                sub_res = {}
                for key in res.keys():
                    if key.startswith("tx_"):
                        sub_res[key] = res[key][sub_indices]
                    else:
                        sub_res[key] = deepcopy(res[key])
                sub_res["n_tx"] = sub_indices.shape[0]
                sub_res["subset_index"] = subset_idx
                yield sub_res

    def __iter__(self) -> Iterator[dict]:
        """Iterate over all dataset elements"""
        # Create random number generator
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            # Multi-process data loading
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

            # Split patches across workers
            patches_per_worker = len(self.patch_coords) // num_workers
            start_idx = worker_id * patches_per_worker
            if worker_id == num_workers - 1:
                end_idx = len(self.patch_coords)
            else:
                end_idx = start_idx + patches_per_worker

            worker_patches = self.patch_coords[start_idx:end_idx]
        else:
            # Single process
            worker_patches = self.patch_coords

        ## Group transcript scans from this worker's boxes only
        self._set_scan_boxes(worker_patches)

        # Iterate through patches
        for box_idx, patch_i, patch_j in worker_patches:
            # Generate all subsets for this patch
            for element in self._generate_subsets_for_patch(box_idx, patch_i, patch_j):
                if (element["n_tx"] > 0) and (element["n_nuc"] > 0):
                    yield element


class _TranscriptIndex:
    """A group's gene transcripts, sorted once for fast patch queries.

    A patch used to be selected by an Arrow filter over every row of its group and its
    genes mapped one transcript at a time in Python. Here rows are sorted by (y bin, x)
    once: a patch query is a binary search per y bin it overlaps plus an exact bounds
    check, and genes are mapped through the table's dictionary of distinct names.
    Queries return rows in table (file) order with the same inclusive bounds as the
    Arrow filter, so patch contents, the seeded shuffle and the subsets are unchanged.
    """

    def __init__(
        self,
        table: pa.Table,
        x_col: str,
        y_col: str,
        ymin: float,
        gene2idx: dict[str, int],
        out_gene2idx: dict[str, int] | None,
        bin_height: float,
    ):
        names = table["feature_name"].combine_chunks()
        if not pa.types.is_dictionary(names.type):
            names = names.dictionary_encode()
        dictionary = np.asarray(names.dictionary.to_pylist(), dtype=object).astype(str)
        codes = names.indices.to_numpy(zero_copy_only=False).astype(np.int64)
        gene_lut = np.array([gene2idx.get(g, -1) for g in dictionary], dtype=np.int64)
        self._unknown = sorted(str(g) for g in dictionary[gene_lut < 0])

        x = table[x_col].to_numpy()
        y = table[y_col].to_numpy()
        ## Bounds checks in float64, as Arrow's filter promotes float32 coordinates
        ## (numpy would compare a float32 array with a Python float in float32)
        x64 = x.astype(np.float64)
        self._y64 = y.astype(np.float64)

        self.ymin = float(ymin)
        self.bin_height = float(bin_height)
        ybin = np.floor((self._y64 - self.ymin) / self.bin_height).astype(np.int64)
        order = np.lexsort((x64, ybin))  ## sort by y bin, then x
        self._order = order  ## sorted position -> row
        self._x_sorted = x64[order]
        n_bins = int(ybin.max()) + 1 if len(ybin) else 0
        self._bin_starts = np.searchsorted(ybin[order], np.arange(n_bins + 1))

        self.cols = {
            "transcript_id": table["transcript_id"].to_numpy(),
            "x": x,
            "y": y,
            "gene_idx": gene_lut[codes],
        }
        if out_gene2idx is not None:
            out_lut = np.array([out_gene2idx.get(g, -1) for g in dictionary], dtype=np.int64)
            self.cols["out_gene_idx"] = out_lut[codes]

    def unknown_gene_names(self) -> list[str]:
        return self._unknown

    def query(self, xmin: float, xmax: float, ymin: float, ymax: float) -> dict[str, np.ndarray]:
        n_bins = len(self._bin_starts) - 1
        b0 = max(int(np.floor((ymin - self.ymin) / self.bin_height)), 0)
        b1 = min(int(np.floor((ymax - self.ymin) / self.bin_height)), n_bins - 1)
        pieces = []
        for b in range(b0, b1 + 1):
            lo, hi = self._bin_starts[b], self._bin_starts[b + 1]
            xs = self._x_sorted[lo:hi]
            i0 = lo + np.searchsorted(xs, xmin, side="left")
            i1 = lo + np.searchsorted(xs, xmax, side="right")
            pieces.append(self._order[i0:i1])
        rows = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)
        y = self._y64[rows]
        rows = np.sort(rows[(y >= ymin) & (y <= ymax)])  ## back to file order
        return {k: v[rows] for k, v in self.cols.items()}


def tx_patch_collate_fn(batch: list[dict]):
    result = {}
    elem1 = batch[0]
    keys = list(elem1.keys())
    for key in keys:
        if torch.is_tensor(elem1[key]):
            result[key] = torch.concat([elem[key] for elem in batch], dim=0)
        else:
            result[key] = torch.tensor([elem[key] for elem in batch])
    result["tx_seqlens"] = result.pop("n_tx")
    result["nuc_seqlens"] = result.pop("n_nuc")
    return result
