"""Tests for the static reporting plots (ebbf.inference.reporting)."""

import anndata
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ebbf.inference import reporting as rp


def _write_xenium_dir(root, tx_ids, default_cells):
    """Minimal Xenium-layout dir: transcripts.parquet (+ the nucleus file that marks the
    layout; reporting never reads it)."""
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "transcript_id": np.asarray(tx_ids, dtype=np.uint64),
            "cell_id": [c if c is not None else "UNASSIGNED" for c in default_cells],
        }
    ).to_parquet(root / "transcripts.parquet")
    pd.DataFrame({"cell_id": [], "vertex_x": [], "vertex_y": []}).to_parquet(
        root / "nucleus_boundaries.parquet"
    )


def _write_ebbf(root, tx_ids, genes, ebbf_cells, distances, obs, uns=None, overlaps=None):
    root.mkdir(parents=True, exist_ok=True)
    cols = {
        "transcript_id": np.asarray(tx_ids, dtype=np.uint64),
        "feature_name": genes,
        "distance": np.asarray(distances, dtype=np.float32),
        "ef_cell_id": [c if c is not None else "UNASSIGNED" for c in ebbf_cells],
    }
    if overlaps is not None:
        cols["overlaps_nucleus"] = np.asarray(overlaps, dtype=np.uint8)
    pl.DataFrame(cols).write_parquet(root / "ebbf.parquet")
    ad = anndata.AnnData(X=csr_matrix((len(obs), 1), dtype=np.float32), obs=obs)
    ad.uns.update(uns or {})
    ad.write_h5ad(root / "ebbf.h5ad")
    return root / "ebbf.h5ad", root / "ebbf.parquet"


def make_dataset(
    root,
    n_nuclei=800,
    n_types=5,
    genes_per_type=8,
    n_bg_genes=15,
    size=1500.0,
    seed=0,
):
    """Synthetic sample: nuclei with spatially banded cell types and marker genes;
    the default segmentation leaks more transcripts to neighbours than EBBF; de novo
    cells cluster in one corner, fragments are scattered, plus unassigned noise."""
    rng = np.random.default_rng(seed)
    genes = [f"T{t}_M{g}" for t in range(n_types) for g in range(genes_per_type)]
    genes += [f"BG{i}" for i in range(n_bg_genes)]
    profiles = np.ones((n_types, len(genes)))
    for t in range(n_types):
        profiles[t, t * genes_per_type : (t + 1) * genes_per_type] = 25.0
    profiles /= profiles.sum(axis=1, keepdims=True)

    xy = rng.uniform(0, size, (n_nuclei, 2))
    # an empty patch with no tissue, which the spatial maps should mask out
    hole = np.hypot(*(xy - 0.7 * size).T) < 0.15 * size
    xy[hole] = rng.uniform(0, size * 0.5, (hole.sum(), 2))
    types = np.clip(
        (xy[:, 0] / size * n_types + rng.normal(0, 0.4, n_nuclei)).astype(int), 0, n_types - 1
    )
    ids = np.array([f"cell{i:05d}" for i in range(n_nuclei)])
    _, nn = cKDTree(xy).query(xy, k=2)
    neighbour = nn[:, 1]

    tx_gene, tx_ebbf, tx_default, tx_dist = [], [], [], []

    def add(n, profile, ebbf_fn, default_fn, dist_scale):
        g = rng.choice(len(genes), n, p=profile)
        for k in range(n):
            tx_gene.append(genes[g[k]])
            tx_ebbf.append(ebbf_fn())
            tx_default.append(default_fn())
        tx_dist.extend(rng.exponential(dist_scale, n))

    def pick(own, other, p_own, p_other):
        def f():
            u = rng.random()
            return own if u < p_own else (other if u < p_own + p_other else None)

        return f

    # Leakage between neighbours increases with x, so added/subtracted varies over the slide.
    for i in range(n_nuclei):
        if i % 40 == 0:  # a few empty nuclei
            continue
        leak = 0.05 + 0.25 * xy[i, 0] / size
        add(
            rng.poisson(70),
            profiles[types[i]],
            pick(ids[i], ids[neighbour[i]], 0.9, 0.04),
            pick(ids[i], ids[neighbour[i]], 0.9 - leak, leak),
            3.0,
        )

    extra_ids, extra_cat, extra_xy = [], [], []
    for k in range(60):  # de novo cells, in the top-left corner
        cid = f"denovo_{k}"
        p = rng.uniform(0, size * 0.3, 2)
        extra_ids.append(cid), extra_cat.append("denovo"), extra_xy.append(p)
        add(
            rng.poisson(60),
            profiles[rng.integers(n_types)],
            lambda c=cid: c,
            pick(None, None, 0, 0),
            6.0,
        )
    for k in range(120):  # fragments, anywhere
        cid = f"fragment_{k}"
        (
            extra_ids.append(cid),
            extra_cat.append("fragment"),
            extra_xy.append(rng.uniform(0, size, 2)),
        )
        add(
            rng.poisson(12),
            profiles[rng.integers(n_types)],
            lambda c=cid: c,
            pick(None, None, 0, 0),
            2.0,
        )
    bg = np.zeros(len(genes))
    bg[n_types * genes_per_type :] = 1
    add(3000, bg / bg.sum(), lambda: None, lambda: None, 1.0)  # noise

    tx_ids = rng.permutation(len(tx_gene)).astype(np.uint64) + 1000
    all_ids = np.concatenate([ids, extra_ids])
    cats = np.array(["nucleus_anchored"] * n_nuclei + extra_cat)
    cxy = np.vstack([xy, np.array(extra_xy)])
    n_tx = pd.Series(tx_ebbf).value_counts().reindex(all_ids).fillna(0).astype(int)
    obs = pd.DataFrame(
        {
            "cell_category": cats,
            "x_centroid": cxy[:, 0],
            "y_centroid": cxy[:, 1],
            "n_tx": n_tx.to_numpy(),
        },
        index=pd.Index(all_ids, name="cell_id"),
    )
    nuclear_ids = set(ids)
    in_nucleus = np.array([c in nuclear_ids for c in tx_ebbf])
    overlaps = rng.random(len(tx_ebbf)) < np.where(in_nucleus, 0.6, 0.05)
    _write_xenium_dir(root / "xenium", tx_ids, tx_default)
    h5ad, parquet = _write_ebbf(
        root / "ebbf",
        tx_ids,
        tx_gene,
        tx_ebbf,
        tx_dist,
        obs,
        {"denovo_tx_threshold": 30.0},
        overlaps=overlaps,
    )
    return h5ad, parquet, root / "xenium"


def test_assignment_bookkeeping(tmp_path):
    # t1 shared by c1; t2 added to c1; t3 subtracted from c1 (to no cell);
    # t4 subtracted from c2 (to a de novo cell); t5 shared by c2.
    obs = pd.DataFrame(
        {
            "cell_category": ["nucleus_anchored", "nucleus_anchored", "denovo"],
            "x_centroid": [0.0, 1.0, 2.0],
            "y_centroid": [0.0, 1.0, 2.0],
            "n_tx": [2, 1, 1],
        },
        index=pd.Index(["c1", "c2", "denovo_1"], name="cell_id"),
    )
    tx_ids = [1, 2, 3, 4, 5]
    h5ad, parquet = _write_ebbf(
        tmp_path / "ebbf",
        tx_ids,
        ["A", "A", "B", "B", "C"],
        ["c1", "c1", None, "denovo_1", "c2"],
        [1.0] * 5,
        obs,
        overlaps=[1, 0, 1, 0, 1],
    )
    _write_xenium_dir(tmp_path / "xenium", tx_ids, ["c1", None, "c1", "c2", "c2"])

    tx_fname = str(tmp_path / "tx.parquet")
    loaded, _ = rp._load_obs(str(h5ad))
    rp.build_transcript_table(str(parquet), str(tmp_path / "xenium"), loaded, tx_fname)

    cells = rp.anchored_cell_stats(tx_fname)
    assert cells.loc[
        "c1", ["n_ebbf", "n_default", "n_shared", "n_added", "n_subtracted"]
    ].tolist() == [2, 2, 1, 1, 1]
    assert cells.loc[
        "c2", ["n_ebbf", "n_default", "n_shared", "n_added", "n_subtracted"]
    ].tolist() == [1, 2, 1, 0, 1]
    assert cells.loc["c1", "jaccard"] == pytest.approx(1 / 3)
    assert cells.loc["c2", "jaccard"] == pytest.approx(1 / 2)

    genes = rp.gene_stats(tx_fname)
    assert genes["n_overlaps_nucleus"].tolist() == [1, 1, 1]
    assert genes.loc["A", ["n_added", "n_subtracted", "n_nucleus_anchored"]].tolist() == [1, 0, 2]
    assert genes.loc["B", ["n_added", "n_subtracted", "n_unassigned", "n_denovo"]].tolist() == [
        0,
        2,
        1,
        1,
    ]
    assert genes["n_tx"].sum() == 5

    assert sorted(rp.default_cell_counts(tx_fname).tolist()) == [2, 2]


def test_match_clusters():
    lab_d = np.array(["0", "0", "0", "1", "1", "2"])
    lab_e = np.array(["7", "7", "5", "5", "5", "5"])
    d, e, matched = rp.match_clusters(lab_d, lab_e)
    # Hungarian maximizes overlap: 0<->7 (2 cells) + 1<->5 (2 cells); default 2 unmatched.
    assert matched == ["C1", "C2"]
    assert d.tolist() == ["C1", "C1", "C1", "C2", "C2", "D1"]
    assert e.tolist() == ["C1", "C1", "C2", "C2", "C2", "C2"]


def test_load_loss_history(tmp_path):
    import torch

    hist = [
        {"epoch": 1, "loss": 0.5, "velocity_loss": 0.4, "noise_loss": 0.1},
        {"epoch": 0, "loss": 1.0, "velocity_loss": 0.8, "noise_loss": 0.2},
    ]
    torch.save({"model": {}, "epoch": 1, "loss_history": hist}, tmp_path / "chkpoint.pt")
    df = rp.load_loss_history(str(tmp_path / "chkpoint.pt"))
    assert df["epoch"].tolist() == [0, 1]
    torch.save({"model": {}, "epoch": 1}, tmp_path / "old.pt")
    assert rp.load_loss_history(str(tmp_path / "old.pt")) is None


def test_trainer_records_epoch_loss(tmp_path):
    from types import SimpleNamespace

    from ebbf.train_parallel import Trainer

    # A resumed run carries the history in from the checkpoint and repeats the epoch
    # it was interrupted in; the repeat replaces the old value.
    trainer = SimpleNamespace(
        output_dir=str(tmp_path),
        loss_history=[
            {"epoch": 0, "loss": 2.0, "velocity_loss": 1.5, "noise_loss": 0.5},
            {"epoch": 1, "loss": 9.9, "velocity_loss": 9.9, "noise_loss": 9.9},
        ],
    )
    Trainer._record_epoch_loss(trainer, 1, 1.0, 0.8, 0.2)
    Trainer._record_epoch_loss(trainer, 2, 0.5, 0.5, None)
    assert [h["epoch"] for h in trainer.loss_history] == [0, 1, 2]
    df = rp.load_loss_history(str(tmp_path / "loss_history.csv"))
    assert df["loss"].tolist() == [2.0, 1.0, 0.5]
    assert np.isnan(df["noise_loss"].iloc[2])


def test_reporting_end_to_end(tmp_path):
    h5ad, parquet, xenium = make_dataset(tmp_path / "data")
    pd.DataFrame(
        {
            "epoch": range(20),
            "loss": np.linspace(2, 0.5, 20),
            "velocity_loss": np.linspace(1.8, 0.4, 20),
            "noise_loss": np.linspace(0.2, 0.1, 20),
        }
    ).to_csv(tmp_path / "loss_history.csv", index=False)
    out = tmp_path / "report"
    rp.reporting(
        anndata_fname=str(h5ad),
        ebbf_tx_fname=str(parquet),
        xenium_dir=str(xenium),
        output_dir=str(out),
        checkpoint_fname=str(tmp_path / "loss_history.csv"),
        n_cluster_cells=600,
        min_gene_tx=10,
        leiden_resolution=0.5,
    )
    expected = [
        "training_loss",
        "tx_per_cell_density",
        "tx_diffusion_distance_density",
        "jaccard_density",
        "genes_added_subtracted",
        "genes_pct_in_cells",
        "genes_pct_no_cell",
        "genes_pct_denovo",
        "genes_pct_fragment",
        "genes_nuclear_vs_denovo",
        "spatial_cell_scatter",
        "spatial_denovo_share",
        "spatial_fragment_share",
        "spatial_cell_density",
        "spatial_nuclear_added_subtracted",
        "spatial_tx_per_cell",
        "leiden_marker_dotplot",
    ]
    written = sorted(p.stem for p in (out / "plots").glob("*.pdf"))
    assert written == sorted(expected)
    assert not list((out / "plots").glob("*.png"))
    assert (out / "report.pdf").stat().st_size > 0
    # the temporary joined transcript table is cleaned up
    assert not any(p.name.startswith(".ebbf_report_") for p in out.iterdir())


def test_nuclear_vs_denovo_skipped_without_overlaps(tmp_path):
    genes = pd.DataFrame({"n_tx": [200], "n_denovo": [50]}, index=["A"])
    report = rp._Report(str(tmp_path))
    rp.plot_genes_nuclear_vs_denovo(genes, report, min_gene_tx=10)
    report.close()
    assert not list((tmp_path / "plots").iterdir())


def test_report_plot_format(tmp_path):
    import matplotlib.pyplot as plt

    for fmt in rp.PLOT_FORMATS:
        report = rp._Report(str(tmp_path), fmt=fmt)
        report.save(plt.figure(), "test")
        report.close()
        assert (tmp_path / "plots" / f"test.{fmt}").stat().st_size > 0
    with pytest.raises(ValueError):
        rp._Report(str(tmp_path), fmt="svg")
