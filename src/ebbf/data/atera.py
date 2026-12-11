"""
Read 10x Genomics Atera onboard-analysis output and convert it to a SpatialData zarr.

Atera output directories (``experiment.spatial``, analysis software ``atera-*``) carry no
parquet files: transcripts, segmentation and counts come only as zipped zarr stores::

    transcripts.zarr.zip          RnaDataset: transcripts in 2000 µm grid tiles
    cells.zarr.zip                CellSegmentationDataset: cell ids, nucleus/cell polygons
    cell_feature_matrix.zarr.zip  AnnData (zarr encoding): cells x features counts

The pipeline reads SpatialData zarr directories already (``points/transcripts``,
``shapes/{nucleus,cell}_boundaries``, ``tables/table``), so
:func:`convert_atera_to_spatialdata` writes one, and nothing downstream needs to know
about this format.

Layout facts the reader relies on (read from the files themselves, RnaDataset major
version 6, CellSegmentationDataset 6.3):

* ``transcripts.zarr.zip``: root attrs ``codeword_gene_mapping`` (codeword -> gene index),
  ``gene_names``; ``codeword_category`` (codewords x 9 booleans, column 0 = is_gene).
  ``grid/<gx>,<gy>/`` holds per-tile arrays ``location`` (n, 3: x, y, z in µm),
  ``codeword_identity`` (n, 1), ``cell_id`` (n, 2: prefix, dataset suffix; suffix
  0xFFFFFFFF = unassigned), ``overlaps_nucleus`` (n, 1), ``quality_score`` (n, 1).
* ``cells.zarr.zip``: ``cell_id`` (cells, 2) and ``polygon_sets/{0 = nucleus, 1 = cell}``
  with ``cell_index``, ``num_vertices`` and ``vertices`` (polygons, 2 * max vertices; x, y
  interleaved, padded by repeating the last vertex). A cell can own several nuclei.
* Cell id strings follow Xenium: the prefix as 8 hex digits shifted to ``a``-``p``, then
  ``-<suffix>`` (prefix 25465, suffix 1 -> ``aaaagdhj-1``).

Choices made in the conversion:

* All decoded transcripts are kept with their quality score in ``qv`` (as in Xenium's
  transcripts.parquet); nothing is filtered on quality.
* ``transcript_id`` is synthesized as ``(tile ordinal << 32) | row within tile``; the
  format has no transcript ids of its own.
* Within each tile, transcripts are written ordered by 250 µm blocks so that parquet row
  group statistics on x/y let spatial queries skip most of the file.
* A cell with several nuclei keeps its largest nucleus: the pipeline models one nucleus
  per cell.
"""

import json
import logging
import os
import shutil

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UNASSIGNED_SUFFIX = 0xFFFFFFFF
TRANSCRIPTS_ZIP = "transcripts.zarr.zip"
CELLS_ZIP = "cells.zarr.zip"
MATRIX_ZIP = "cell_feature_matrix.zarr.zip"
EXPERIMENT_FILE = "experiment.spatial"
SORT_BLOCK_UM = 250.0

# codeword_category columns -> Xenium-style codeword_category label, most specific first
_CATEGORY_PRECEDENCE = [
    "is_negative_control_codeword",
    "is_negative_control_probe",
    "is_unassigned_codeword",
    "is_deprecated_codeword",
    "is_genomic_control",
    "is_custom_gene",
    "is_predesigned_gene",
]


def is_atera_dir(input_dir: str) -> bool:
    """True if ``input_dir`` is an Atera onboard-analysis output directory."""
    return all(
        os.path.exists(os.path.join(input_dir, f))
        for f in (EXPERIMENT_FILE, TRANSCRIPTS_ZIP, CELLS_ZIP)
    )


def _open_zip_group(path: str):
    import zarr

    return zarr.open_group(zarr.storage.ZipStore(path, mode="r"), mode="r")


def encode_cell_ids(prefix: np.ndarray, suffix: np.ndarray) -> np.ndarray:
    """Xenium/Atera cell id strings from (prefix, dataset suffix) integer pairs.

    Unassigned pairs (suffix 0xFFFFFFFF) become ``"UNASSIGNED"``.
    """
    prefix = np.asarray(prefix, dtype=np.uint32)
    suffix = np.asarray(suffix, dtype=np.uint32)
    # 8 hex digits, most significant first, each mapped 0-f -> a-p
    shifts = np.arange(28, -1, -4, dtype=np.uint32)
    digits = ((prefix[:, None] >> shifts) & 0xF).astype(np.uint8) + ord("a")
    letters = digits.view("S8").ravel().astype(str)
    out = np.char.add(np.char.add(letters, "-"), suffix.astype(str))
    out = out.astype(object)
    out[suffix == UNASSIGNED_SUFFIX] = "UNASSIGNED"
    return out


def _codeword_tables(tx_root):
    """Per-codeword gene index, gene names, is_gene flag and category label."""
    attrs = tx_root.attrs
    gene_names = np.asarray(attrs["gene_names"], dtype=object)
    cw_gene = np.asarray(attrs["codeword_gene_mapping"], dtype=np.int64)
    cats = tx_root["codeword_category"][:]
    col_names = list(tx_root["codeword_category"].attrs["column_names"])
    is_gene = cats[:, col_names.index("is_gene")].astype(bool)
    label = np.full(len(cw_gene), "gene", dtype=object)
    for name in reversed(_CATEGORY_PRECEDENCE):  # most specific written last, wins
        if name in col_names:
            label[cats[:, col_names.index(name)].astype(bool)] = name.removeprefix("is_")
    return gene_names, cw_gene, is_gene, label


def read_tile(tx_path: str, tile_key: str, tile_ordinal: int, index_start: int = 0) -> pd.DataFrame:
    """Read one transcripts grid tile as a DataFrame with Xenium-like columns.

    Columns: x, y, z, feature_name, cell_id, overlaps_nucleus, transcript_id, qv,
    codeword_index, codeword_category, is_gene. Rows are ordered by 250 µm blocks. The
    index runs from ``index_start``, so tiles read in order form one increasing index.
    """
    import pyarrow as pa

    root = _open_zip_group(tx_path)
    gene_names, cw_gene, cw_is_gene, cw_label = _codeword_tables(root)
    g = root["grid"][tile_key]
    loc = g["location"][:]
    n = loc.shape[0]
    if n == 0:
        return _empty_frame()
    order = np.lexsort(
        (
            loc[:, 0],
            np.floor(loc[:, 0] / SORT_BLOCK_UM),
            np.floor(loc[:, 1] / SORT_BLOCK_UM),
        )
    )
    loc = loc[order]
    cw = g["codeword_identity"][:, 0][order].astype(np.int64)
    cid = g["cell_id"][:][order]
    overlaps = g["overlaps_nucleus"][:, 0][order].astype(np.uint8)
    qv = g["quality_score"][:, 0][order].astype(np.float32)
    row = order.astype(np.uint64)

    # Cell ids: encode each distinct (prefix, suffix) pair once
    key = (cid[:, 0].astype(np.uint64) << np.uint64(32)) | cid[:, 1].astype(np.uint64)
    ukey, inv = np.unique(key, return_inverse=True)
    ustr = encode_cell_ids(
        (ukey >> np.uint64(32)).astype(np.uint32), (ukey & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    )
    cell_id = pa.DictionaryArray.from_arrays(
        pa.array(inv.astype(np.int32)), pa.array(ustr, pa.string())
    ).cast(pa.string())
    feature = pa.DictionaryArray.from_arrays(
        pa.array(cw_gene[cw].astype(np.int32)), pa.array(gene_names, pa.string())
    ).cast(pa.string())
    category = pa.array(cw_label[cw], pa.string())

    return pd.DataFrame(
        {
            "x": loc[:, 0].astype(np.float32),
            "y": loc[:, 1].astype(np.float32),
            "z": loc[:, 2].astype(np.float32),
            "feature_name": pd.arrays.ArrowStringArray(feature),
            "cell_id": pd.arrays.ArrowStringArray(cell_id),
            "overlaps_nucleus": overlaps,
            "transcript_id": (np.uint64(tile_ordinal) << np.uint64(32)) | row,
            "qv": qv,
            "codeword_index": cw.astype(np.int32),
            "codeword_category": pd.arrays.ArrowStringArray(category),
            "is_gene": cw_is_gene[cw],
        },
        index=pd.RangeIndex(index_start, index_start + n),
    )


def _empty_frame() -> pd.DataFrame:
    s = pd.StringDtype("pyarrow")
    return pd.DataFrame(
        {
            "x": pd.Series(dtype=np.float32),
            "y": pd.Series(dtype=np.float32),
            "z": pd.Series(dtype=np.float32),
            "feature_name": pd.Series(dtype=s),
            "cell_id": pd.Series(dtype=s),
            "overlaps_nucleus": pd.Series(dtype=np.uint8),
            "transcript_id": pd.Series(dtype=np.uint64),
            "qv": pd.Series(dtype=np.float32),
            "codeword_index": pd.Series(dtype=np.int32),
            "codeword_category": pd.Series(dtype=s),
            "is_gene": pd.Series(dtype=bool),
        }
    )


def tile_keys(tx_path: str) -> tuple[list[str], list[int]]:
    """Grid tile keys in stored order (their position is the tile ordinal) and the
    number of transcripts in each."""
    grid = _open_zip_group(tx_path)["grid"]
    keys = list(grid.attrs["grid_keys"])
    counts = grid.attrs.get("grid_number_objects")
    if counts is None:
        counts = [grid[k]["location"].shape[0] for k in keys]
    return keys, [int(c) for c in counts]


def _polygons(polygon_set, cell_ids: np.ndarray):
    """(cell id strings, shapely polygons, areas) of one polygon set."""
    import shapely

    cell_index = polygon_set["cell_index"][:].astype(np.int64)
    num_vertices = polygon_set["num_vertices"][:].astype(np.int64)
    vertices = polygon_set["vertices"][:]
    n, width = vertices.shape
    max_v = width // 2
    xy = vertices.reshape(n, max_v, 2)
    keep = num_vertices >= 3
    xy, num_vertices, cell_index = xy[keep], num_vertices[keep], cell_index[keep]
    # flatten the valid vertices of every polygon into one coordinate array
    mask = np.arange(max_v)[None, :] < num_vertices[:, None]
    coords = xy[mask]
    ring_idx = np.repeat(np.arange(len(num_vertices)), num_vertices)
    polys = shapely.polygons(shapely.linearrings(coords, indices=ring_idx))
    return cell_ids[cell_index], polys, shapely.area(polys)


def read_boundaries(cells_path: str):
    """Nucleus and cell boundaries as GeoDataFrames indexed by cell id string.

    Cells with several nuclei keep their largest one.
    """
    import geopandas as gpd

    root = _open_zip_group(cells_path)
    names = list(root.attrs.get("polygon_set_names", ["nucleus", "cell"]))
    raw_ids = root["cell_id"][:]
    cell_ids = encode_cell_ids(raw_ids[:, 0], raw_ids[:, 1])

    out = {}
    for set_idx, name in enumerate(names):
        ids, polys, areas = _polygons(root["polygon_sets"][str(set_idx)], cell_ids)
        df = pd.DataFrame({"cell_id": ids, "area": areas, "i": np.arange(len(ids))})
        n_multi = int(df["cell_id"].duplicated().sum())
        if n_multi:
            logger.info(
                "%s boundaries: %d extra polygons on cells with several; keeping the largest",
                name,
                n_multi,
            )
            df = df.sort_values("area", ascending=False).drop_duplicates("cell_id")
            df = df.sort_values("i")
        gdf = gpd.GeoDataFrame(
            {"geometry": polys[df["i"].to_numpy()]}, index=pd.Index(df["cell_id"], name="cell_id")
        )
        out[name] = gdf
    return out["nucleus"], out["cell"]


def read_cell_feature_matrix(matrix_path: str):
    """Default-segmentation counts as AnnData (gene features only), indexed by cell id."""
    import anndata as ad
    import scipy.sparse as sp

    root = _open_zip_group(matrix_path)
    X = root["X"]
    shape = tuple(X.attrs["shape"])
    mat = sp.csr_matrix((X["data"][:], X["indices"][:], X["indptr"][:]), shape=shape)
    barcodes = np.asarray(root["obs"]["barcode"][:], dtype=object).astype(str)
    var = root["var"]
    feature_name = np.asarray(var["feature_name"][:], dtype=object).astype(str)
    feature_id = np.asarray(var["feature_id"][:], dtype=object).astype(str)
    ft = var["feature_type"]
    ft_cats = np.asarray(ft["categories"][:], dtype=object).astype(str)
    feature_type = ft_cats[ft["codes"][:]]
    genes = feature_type == "Gene Expression"
    obs = pd.DataFrame({"cell_id": barcodes}, index=pd.Index(barcodes, name=None))
    for col in ("transcript_counts", "cell_area", "nucleus_area", "total_counts"):
        if col in root["obs"]:
            obs[col] = root["obs"][col][:]
    adata = ad.AnnData(
        X=mat[:, genes].tocsr(),
        obs=obs,
        var=pd.DataFrame(
            {"gene_ids": feature_id[genes], "feature_types": feature_type[genes]},
            index=pd.Index(feature_name[genes]),
        ),
    )
    logger.info(
        "cell_feature_matrix: %d cells x %d gene features (%d non-gene features dropped)",
        adata.n_obs,
        adata.n_vars,
        int((~genes).sum()),
    )
    return adata


def convert_atera_to_spatialdata(
    atera_dir: str, output_path: str, n_threads: int | None = None, overwrite: bool = False
) -> str:
    """Write a SpatialData zarr with points/transcripts, shapes/{nucleus,cell}_boundaries
    and tables/table from an Atera output directory. Returns ``output_path``."""
    import dask

    if not is_atera_dir(atera_dir):
        raise ValueError(f"'{atera_dir}' is not an Atera output directory")
    if os.path.exists(output_path):
        if not overwrite:
            raise FileExistsError(f"{output_path} exists (pass overwrite=True to replace it)")
        shutil.rmtree(output_path)
    n_threads = n_threads or os.cpu_count() or 1
    # dask's default pool is every core of the node; each running tile holds ~6 GB
    with dask.config.set(scheduler="threads", num_workers=n_threads):
        return _convert(atera_dir, output_path, n_threads)


def _convert(atera_dir: str, output_path: str, n_threads: int) -> str:
    import dask.dataframe as dd
    from spatialdata import SpatialData
    from spatialdata.models import PointsModel, ShapesModel, TableModel

    tx_path = os.path.join(atera_dir, TRANSCRIPTS_ZIP)
    keys, counts = tile_keys(tx_path)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int).tolist()
    logger.info("Transcripts: %d grid tiles, %d transcripts", len(keys), sum(counts))
    points = dd.from_map(
        read_tile,
        [tx_path] * len(keys),
        keys,
        list(range(len(keys))),
        starts,
        meta=_empty_frame(),
        enforce_metadata=False,
    )
    # The index increases across tiles by construction; saying so (sort=True) stops
    # spatialdata from computing every partition to check it.
    points = PointsModel.parse(points, coordinates={"x": "x", "y": "y", "z": "z"}, sort=True)

    logger.info("Reading boundaries")
    nucs, cells = read_boundaries(os.path.join(atera_dir, CELLS_ZIP))
    logger.info("Boundaries: %d nuclei, %d cells", len(nucs), len(cells))

    logger.info("Reading cell_feature_matrix")
    table = read_cell_feature_matrix(os.path.join(atera_dir, MATRIX_ZIP))
    table.obs["region"] = pd.Categorical(["cell_boundaries"] * table.n_obs)
    table = TableModel.parse(
        table, region="cell_boundaries", region_key="region", instance_key="cell_id"
    )

    sdata = SpatialData(
        points={"transcripts": points},
        shapes={
            "nucleus_boundaries": ShapesModel.parse(nucs),
            "cell_boundaries": ShapesModel.parse(cells),
        },
        tables={"table": table},
    )
    logger.info("Writing %s with %d threads", output_path, n_threads)
    sdata.write(output_path)

    with open(os.path.join(atera_dir, EXPERIMENT_FILE)) as f:
        experiment = json.load(f)
    with open(os.path.join(output_path, "atera_source.json"), "w") as f:
        json.dump({"source_dir": os.path.abspath(atera_dir), "experiment": experiment}, f, indent=1)
    return output_path
