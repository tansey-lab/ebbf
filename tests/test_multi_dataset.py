"""Tests for training on several STDatasets with one shared gene panel."""

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.dataset as ds
import pytest
import torch
from torch.utils.data import DataLoader

from ebbf.config import EBBFConfig
from ebbf.data.data import dataset_weights, instantiate_train_dataloader
from ebbf.data.datasets import (
    MultiNuclearPatchDataset,
    TxPatchDataset,
    nuclear_patch_collate_fn,
)
from ebbf.data.st_dataset import STDataset, build_gene_panel


def make_stdata(genes, x0=0.0, box_size=40.0, n_side=4, seed=0):
    """Grid of nuclei in one box at x-offset x0; each nucleus expresses all genes."""
    rng = np.random.default_rng(seed)
    xs = x0 + np.linspace(5.0, box_size - 5.0, n_side)
    nuc_xy = np.array([[x, y] for x in xs for y in np.linspace(5.0, box_size - 5.0, n_side)])
    n_nucs, n_genes = nuc_xy.shape[0], len(genes)
    counts = rng.integers(1, 10, size=(n_nucs, n_genes))
    rows, cols = np.nonzero(counts)
    # one small triangle per nucleus, centred on it
    tri = np.array([[-2.0, -2.0], [2.0, -2.0], [0.0, 2.0]])
    return STDataset(
        cell_triangle_num=np.ones(n_nucs, dtype=np.int64),
        cell_triangle_xy=nuc_xy[:, None, :] + tri[None],
        cell_triangle_probs=np.ones(n_nucs),
        boxes=np.array([[x0, 0.0, x0 + box_size, box_size]]),
        nuc_cell_id=np.arange(n_nucs),
        nuc_total_tx_counts=counts.sum(axis=1).astype(np.float64),
        nuc_cell_counts=np.ones(n_nucs),
        nuc_xy=nuc_xy,
        nuc_ellipse_mat=np.tile(np.eye(2) * 4.0, (n_nucs, 1, 1)),
        nuc_countmat_nuc_idx=rows,
        nuc_countmat_gene_idx=cols,
        nuc_countmat_counts=counts[rows, cols],
        genes=np.array(genes, dtype=object),
    )


NUC_KW = dict(patch_size=20, patch_padding=5, dataset_size=16, min_nucs=1)


class TestGenePanel:
    def test_single_dataset_panel_unchanged(self):
        s = make_stdata(["A", "B", "C"])
        assert list(build_gene_panel([s])) == ["A", "B", "C"]

    def test_union_is_sorted(self):
        a, b = make_stdata(["B", "D"]), make_stdata(["A", "B", "C"])
        assert list(build_gene_panel([a, b])) == ["A", "B", "C", "D"]

    def test_base_panel_kept(self):
        s = make_stdata(["B", "A"])
        assert list(build_gene_panel([s], base_panel=["Z", "A", "B"])) == ["Z", "A", "B"]

    def test_base_panel_missing_gene_raises(self):
        with pytest.raises(ValueError, match="not in the checkpoint"):
            build_gene_panel([make_stdata(["A", "Q"])], base_panel=["A", "B"])

    def test_base_panel_missing_gene_dropped_when_allowed(self):
        s = make_stdata(["A", "Q"])
        panel = build_gene_panel([s], base_panel=["A", "B"], drop_unknown=True)
        assert list(panel) == ["A", "B"]

    def test_unknown_genes_still_raise_in_get_nuc_dataset_by_default(self):
        with pytest.raises(ValueError, match="Genes not in panel"):
            make_stdata(["A", "Q"]).get_nuc_dataset(**NUC_KW, gene_panel=np.array(["A", "B"]))

    def test_drop_unknown_genes_removes_counts_and_totals(self):
        s = make_stdata(["A", "Q", "B"])
        panel = np.array(["B", "A"])
        d = s.get_nuc_dataset(**NUC_KW, gene_panel=panel, drop_unknown_genes=True)
        assert d.n_genes == 2
        # totals lose exactly the dropped gene's counts
        q = np.zeros(s.n_nuclei)
        is_q = s.nuc_countmat_gene_idx == 1
        np.add.at(q, s.nuc_countmat_nuc_idx[is_q], s.nuc_countmat_counts[is_q])
        expected = np.asarray(s.nuc_total_tx_counts) - q
        assert np.allclose(d.nuc2total_gene_count.numpy(), expected)
        # probabilities renormalise over the kept genes, mapped by name
        idx = torch.arange(s.n_nuclei)
        g, p, lengths = d.nuc2gene_probs.slice_rows_sequence(idx)
        assert set(panel[g.numpy()]) == {"A", "B"}
        rows = torch.repeat_interleave(idx, lengths)
        row_sums = torch.zeros(s.n_nuclei, dtype=p.dtype).index_add_(0, rows, p)
        assert torch.allclose(row_sums, torch.ones_like(row_sums))

    def test_remap_preserves_probabilities_by_name(self):
        s = make_stdata(["B", "D"])
        panel = np.array(["A", "B", "C", "D"])
        own = s.get_nuc_dataset(**NUC_KW).nuc2gene_probs
        remapped = s.get_nuc_dataset(**NUC_KW, gene_panel=panel)
        assert remapped.n_genes == 4
        # densify both via their row slices and compare by gene name
        idx = torch.arange(s.n_nuclei)
        g_own, p_own, _ = own.slice_rows_sequence(idx)
        g_new, p_new, _ = remapped.nuc2gene_probs.slice_rows_sequence(idx)
        assert np.array_equal(np.array(["B", "D"])[g_own.numpy()], panel[g_new.numpy()])
        assert torch.allclose(p_own, p_new)


class TestMultiNuclearPatchDataset:
    def _datasets(self):
        a, b = make_stdata(["A", "B"], x0=0.0), make_stdata(["B", "C"], x0=1000.0, seed=1)
        panel = build_gene_panel([a, b])
        return [s.get_nuc_dataset(**NUC_KW, gene_panel=panel) for s in (a, b)]

    def test_zero_weight_never_drawn(self):
        ds_ = MultiNuclearPatchDataset(self._datasets(), weights=[1.0, 0.0], dataset_size=8)
        for i in range(50):
            assert ds_[i]["patch_center"][0, 0].item() < 500

    def test_frequencies_follow_weights(self):
        torch.manual_seed(0)
        ds_ = MultiNuclearPatchDataset(self._datasets(), weights=[0.25, 0.75], dataset_size=8)
        frac_b = np.mean([ds_[i]["patch_center"][0, 0].item() > 500 for i in range(800)])
        assert 0.68 < frac_b < 0.82

    def test_mismatched_panels_rejected(self):
        a, b = make_stdata(["A", "B"]), make_stdata(["A", "B", "C"])
        with pytest.raises(ValueError, match="share one gene panel"):
            MultiNuclearPatchDataset(
                [a.get_nuc_dataset(**NUC_KW), b.get_nuc_dataset(**NUC_KW)],
                weights=[1, 1],
                dataset_size=8,
            )

    def test_dataloader_with_fork_workers(self):
        ds_ = MultiNuclearPatchDataset(self._datasets(), weights=[1, 1], dataset_size=16)
        loader = DataLoader(
            ds_,
            batch_size=4,
            collate_fn=nuclear_patch_collate_fn,
            num_workers=2,
            multiprocessing_context="fork",
        )
        batches = list(loader)
        assert len(batches) == 4
        for batch in batches:
            assert batch.nuc_seqlens.shape[0] == 4
            assert int(batch.nuc2genes_idx_seq.max()) < 3


class TestTrainDataloader:
    def test_multi_dataset_loader(self, tmp_path):
        paths = []
        for i, genes in enumerate((["A", "B"], ["B", "C", "D"])):
            p = tmp_path / f"s{i}.npz"
            make_stdata(genes, x0=1000.0 * i, seed=i).save(str(p))
            paths.append(str(p))
        config = EBBFConfig()
        config.data.patch_size = 20
        config.data.patch_padding = 5
        config.data.dataset_size = 8
        config.data.min_nucs = 1
        config.train.batch_size = 4
        loader, panel = instantiate_train_dataloader(
            config, dataset_paths=paths, distributed=False, num_workers=0
        )
        assert list(panel) == ["A", "B", "C", "D"]
        assert config.n_genes == 4
        assert isinstance(loader.dataset, MultiNuclearPatchDataset)
        assert len(list(loader)) == 2

    def test_single_dataset_loader_unchanged(self, tmp_path):
        p = tmp_path / "s.npz"
        make_stdata(["A", "B", "C"]).save(str(p))
        config = EBBFConfig()
        loader, panel = instantiate_train_dataloader(
            config, dataset_paths=str(p), distributed=False, num_workers=0
        )
        assert list(panel) == ["A", "B", "C"]
        assert config.n_genes == 3
        assert not isinstance(loader.dataset, MultiNuclearPatchDataset)

    def test_weights(self):
        small = make_stdata(["A"], box_size=10.0, n_side=2)
        big = make_stdata(["A"], box_size=30.0, n_side=3)
        assert np.allclose(dataset_weights([small, big], "area"), [0.1, 0.9])
        assert np.allclose(dataset_weights([small, big], "nuclei"), [4 / 13, 9 / 13])
        assert np.allclose(dataset_weights([small, big], "uniform"), [0.5, 0.5])
        with pytest.raises(ValueError):
            dataset_weights([small, big], "bogus")


class TestTxPatchDatasetPanel:
    def _tx_dataset(self):
        table = pa.table(
            {
                "transcript_id": np.arange(4, dtype=np.int64),
                "x": np.array([10.0, 11.0, 12.0, 13.0]),
                "y": np.array([10.0, 10.0, 10.0, 10.0]),
                "feature_name": ["A", "Q", "B", "A"],
                "is_gene": [True, True, True, True],
            }
        )
        return ds.dataset(table)

    def test_out_of_panel_genes_dropped_and_output_index_in_slide_panel(self):
        slide_genes = np.array(["A", "B", "Q"])
        model_genes = np.array(["A", "B", "C"])  # Q not in model panel
        txd = TxPatchDataset(
            boxes=np.array([[0.0, 0.0, 20.0, 20.0]]),
            tx_dataset=self._tx_dataset(),
            nuc_xy=np.array([[10.0, 10.0]]),
            genes=model_genes,
            patch_size=20,
            patch_padding=5,
            overlap=0,
            max_tx=100,
            output_genes=slide_genes,
        )
        elems = list(txd)
        assert len(elems) == 1
        e = elems[0]
        assert e["tx_idx"].tolist() == [0, 2, 3]
        assert model_genes[e["tx_gene_idx"].numpy()].tolist() == ["A", "B", "A"]
        assert slide_genes[e["tx_out_gene_idx"].numpy()].tolist() == ["A", "B", "A"]
        assert e["tx_xy"].shape[0] == 3


class _StubFlow:
    """Stands in for FlowInference: identity flow, zero noise."""

    patch_size = 20.0

    def flow(self, batch):
        n = batch["tx_xy"].shape[0]
        return {
            "tx_idx": batch["tx_idx"],
            "tx_pos": batch["tx_xy"],
            "sq_dist": torch.zeros(n),
            "tx_noise_prob": torch.zeros(2, n),
        }


def _shard_columns(n, gene_idx):
    return {
        "tx_idx": np.arange(n, dtype=np.int64),
        "tx_x": np.zeros(n),
        "tx_y": np.zeros(n),
        "tx_initial_x": np.zeros(n),
        "tx_initial_y": np.zeros(n),
        "tx_gene_idx": np.asarray(gene_idx, dtype=np.int64),
        "tx_dist": np.zeros(n),
        "patch_idx_0": np.zeros(n, dtype=np.int64),
        "patch_idx_1": np.zeros(n, dtype=np.int64),
        "patch_idx_2": np.zeros(n, dtype=np.int64),
        "subset_idx": np.zeros(n, dtype=np.int64),
        "tx_noise_prob_0": np.zeros(n),
        "tx_noise_prob_1": np.zeros(n),
    }


class TestSelfDescribingShards:
    def test_shard_carries_gene_names(self):
        from ebbf.data.datasets import tx_patch_collate_fn
        from ebbf.inference.infer import _batch_to_table

        txd = TxPatchDataset(
            boxes=np.array([[0.0, 0.0, 20.0, 20.0]]),
            tx_dataset=TestTxPatchDatasetPanel()._tx_dataset(),
            nuc_xy=np.array([[10.0, 10.0]]),
            genes=np.array(["A", "B", "C"]),
            patch_size=20,
            patch_padding=5,
            overlap=0,
            max_tx=100,
            output_genes=np.array(["A", "B", "Q"]),
        )
        batch = tx_patch_collate_fn(list(txd))
        table = _batch_to_table(_StubFlow(), batch, gene_names=txd.output_gene_names)
        assert table["feature_name"].to_pylist() == ["A", "B", "A"]
        # tx_gene_idx stays in the slide's numbering for older consumers
        assert table["tx_gene_idx"].to_pylist() == [0, 1, 0]

    def test_postprocess_prefers_feature_name(self, tmp_path):
        from ebbf.inference.post_process import filter_unique_and_remap_tx

        cols = _shard_columns(3, [0, 1, 2])
        cols["feature_name"] = ["X", "Y", "Z"]
        pl.DataFrame(cols).write_parquet(tmp_path / "part-0000.parquet")
        out = tmp_path / "out.parquet"
        # idx2genes deliberately disagrees: names in the shard must win
        filter_unique_and_remap_tx(
            str(tmp_path / "part-0000.parquet"), str(out), {0: "A", 1: "B", 2: "C"}
        )
        got = pl.read_parquet(out).sort("transcript_id")["feature_name"].to_list()
        assert got == ["X", "Y", "Z"]

    def test_postprocess_legacy_shard_uses_indices(self, tmp_path):
        from ebbf.inference.post_process import filter_unique_and_remap_tx

        pl.DataFrame(_shard_columns(3, [2, 0, 1])).write_parquet(tmp_path / "part-0000.parquet")
        out = tmp_path / "out.parquet"
        filter_unique_and_remap_tx(
            str(tmp_path / "part-0000.parquet"), str(out), {0: "A", 1: "B", 2: "C"}
        )
        got = pl.read_parquet(out).sort("transcript_id")["feature_name"].to_list()
        assert got == ["C", "A", "B"]
