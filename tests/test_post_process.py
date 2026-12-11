"""Tests for post-processing stages."""

import os

import anndata
import numpy as np
import polars as pl
import pyarrow.dataset as ds
import pytest

from ebbf.data.st_dataset import STDataset
from ebbf.inference.infer import DEDUP_SORT_COLS
from ebbf.inference.post_process import (
    calculate_tx_distances,
    ck_decode_cluster_id,
    ck_decode_grid_version,
    ck_decode_super_grid_label,
    ck_encode,
    classify_clusters,
    compute_cluster_to_cell_mapping,
    double_grid_and_group,
    filter_unique_and_remap_tx,
    map_clusters_to_cells,
    post_process_merge,
)


def _make_input_parquet(path: str, n_rows: int = 100_000, seed: int = 42):
    """Create a synthetic input parquet file mimicking Step 1 output.

    Generates transcript-like data scattered across a spatial region large
    enough to produce multiple grid cells at the default box_width=50.
    """
    rng = np.random.default_rng(seed)
    df = pl.DataFrame(
        {
            "transcript_id": np.arange(n_rows),
            "x": rng.uniform(0, 500, n_rows).astype(np.float32),
            "y": rng.uniform(0, 500, n_rows).astype(np.float32),
            "feature_name": rng.choice(["GeneA", "GeneB", "GeneC"], n_rows),
        }
    )
    df.write_parquet(path)
    return df


class TestClusterKeyPacking:
    """Round-trip and boundary tests for the cluster-key bit-packing helpers."""

    def _make_df(self, sgl, gv, cid) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "super_grid_label": pl.Series(sgl, dtype=pl.Int64),
                "grid_version": pl.Series(gv, dtype=pl.Int32),
                "cluster_id": pl.Series(cid, dtype=pl.Int64),
            }
        )

    def _roundtrip(self, df: pl.DataFrame) -> pl.DataFrame:
        encoded = df.with_columns(ck_encode())
        return encoded.with_columns(
            ck_decode_super_grid_label(),
            ck_decode_grid_version(),
            ck_decode_cluster_id(),
        )

    def test_zero_values(self):
        df = self._make_df([0], [0], [0])
        rt = self._roundtrip(df)
        assert rt["super_grid_label"][0] == 0
        assert rt["grid_version"][0] == 0
        assert rt["cluster_id"][0] == 0

    def test_typical_values(self):
        sgl = [0, 14_500, 1, 2_000_000]
        gv = [0, 0, 1, 1]
        cid = [0, 99, 42, 2_097_151]
        df = self._make_df(sgl, gv, cid)
        rt = self._roundtrip(df)
        assert rt["super_grid_label"].to_list() == sgl
        assert rt["grid_version"].to_list() == gv
        assert rt["cluster_id"].to_list() == cid

    def test_max_values(self):
        """All fields at their maximum supported value must survive a round-trip."""
        max31 = (1 << 31) - 1
        df = self._make_df([max31], [1], [max31])
        rt = self._roundtrip(df)
        assert rt["super_grid_label"][0] == max31
        assert rt["grid_version"][0] == 1
        assert rt["cluster_id"][0] == max31

    def test_packed_value_fits_in_signed_int64(self):
        """Packed key must be non-negative (sign bit clear)."""
        max31 = (1 << 31) - 1
        df = self._make_df([max31], [1], [max31])
        packed = df.with_columns(ck_encode())["_ck"][0]
        assert 0 <= packed <= (1 << 63) - 1

    def test_different_grid_versions_produce_different_keys(self):
        """Same (sgl, cid) but different grid_version must produce distinct keys."""
        df = self._make_df([5, 5], [0, 1], [10, 10])
        keys = df.with_columns(ck_encode())["_ck"].to_list()
        assert keys[0] != keys[1]

    def test_different_sgl_same_cid_produce_different_keys(self):
        df = self._make_df([0, 1], [0, 0], [42, 42])
        keys = df.with_columns(ck_encode())["_ck"].to_list()
        assert keys[0] != keys[1]

    def test_different_cid_same_sgl_produce_different_keys(self):
        df = self._make_df([7, 7], [1, 1], [0, 1])
        keys = df.with_columns(ck_encode())["_ck"].to_list()
        assert keys[0] != keys[1]

    def test_decode_accepts_arbitrary_expr(self):
        """Decode helpers should work when passed a non-default expression."""
        df = self._make_df([3], [0], [77])
        packed = df.with_columns(ck_encode()).rename({"_ck": "my_key"})
        sgl = packed.select(ck_decode_super_grid_label(pl.col("my_key")))["super_grid_label"][0]
        gv = packed.select(ck_decode_grid_version(pl.col("my_key")))["grid_version"][0]
        cid = packed.select(ck_decode_cluster_id(pl.col("my_key")))["cluster_id"][0]
        assert (sgl, gv, cid) == (3, 0, 77)


class TestDoubleGridAndGroup:
    """Tests for the chunked, disk-spilling double_grid_and_group function."""

    @pytest.fixture
    def work_dir(self, tmp_path):
        """Provide a temporary working directory with a synthetic input file."""
        input_path = str(tmp_path / "input.parquet")
        _make_input_parquet(input_path)
        return tmp_path, input_path

    def test_small_min_size_produces_more_partitions(self, work_dir):
        """Lowering min_size should produce more super_grid_label partitions."""
        tmp_path, input_path = work_dir

        output_large = str(tmp_path / "grid_large_min")
        output_small = str(tmp_path / "grid_small_min")

        double_grid_and_group(
            input_path=input_path,
            output_path=output_large,
            cluster_distance=1.5,
            min_size=50_000,
        )
        double_grid_and_group(
            input_path=input_path,
            output_path=output_small,
            cluster_distance=1.5,
            min_size=1_000,
        )

        frags_large = len(list(ds.dataset(output_large, format="parquet").get_fragments()))
        frags_small = len(list(ds.dataset(output_small, format="parquet").get_fragments()))

        assert frags_small >= frags_large


def _make_cluster_input_parquet(path: str):
    """Create synthetic Step 4 output with multiple row groups."""
    rows = 4000
    ef_cluster_id = np.repeat(np.arange(20), rows // 20)
    x_base = np.tile(np.linspace(0.0, 100.0, rows // 20), 20)
    y_base = np.tile(np.linspace(50.0, 150.0, rows // 20), 20)
    df = pl.DataFrame(
        {
            "transcript_id": np.arange(rows, dtype=np.int64),
            "feature_name": np.where(np.arange(rows) % 2 == 0, "GeneA", "GeneB"),
            "x": x_base + (ef_cluster_id * 0.2),
            "y": y_base + (ef_cluster_id * 0.1),
            "ef_cluster_id": ef_cluster_id.astype(np.int64),
        }
    )
    df.write_parquet(path, row_group_size=250)


def test_map_clusters_to_cells_sharded_matches_single(tmp_path):
    """Sharded (worker_id/worker_n) mapping should cover all rows when merged,
    matching single-worker output."""
    input_path = str(tmp_path / "cluster_input.parquet")
    out_single = str(tmp_path / "mapped_single.parquet")
    out_shard0 = str(tmp_path / "mapped_shard0.parquet")
    out_shard1 = str(tmp_path / "mapped_shard1.parquet")
    _make_cluster_input_parquet(input_path)

    nuc_centroid = np.array([[10.0, 60.0], [40.0, 90.0], [80.0, 130.0]])
    # Axis-aligned ellipses represented by linear transforms
    nuc_ellipse_mat = np.array(
        [
            [[5.0, 0.0], [0.0, 4.0]],
            [[6.0, 0.0], [0.0, 5.0]],
            [[7.0, 0.0], [0.0, 6.0]],
        ]
    )
    nuc_cell_id = np.array([101, 102, 103])
    common_kwargs = dict(
        input_path=input_path,
        nuc_centroid=nuc_centroid,
        nuc_ellipse_mat=nuc_ellipse_mat,
        nuc_cell_id=nuc_cell_id,
    )

    map_clusters_to_cells(**common_kwargs).sink_parquet(out_single)
    map_clusters_to_cells(worker_id=0, worker_n=2, **common_kwargs).sink_parquet(out_shard0)
    map_clusters_to_cells(worker_id=1, worker_n=2, **common_kwargs).sink_parquet(out_shard1)

    sort_cols = ["transcript_id", "ef_cluster_id"]
    df_single = pl.read_parquet(out_single).sort(sort_cols)
    df_sharded = pl.concat([pl.read_parquet(out_shard0), pl.read_parquet(out_shard1)]).sort(
        sort_cols
    )

    # Shards should not overlap
    assert df_sharded["transcript_id"].n_unique() == df_sharded.height

    for col in df_single.columns:
        if df_single[col].dtype.is_float():
            np.testing.assert_allclose(
                df_single[col].to_numpy(),
                df_sharded[col].to_numpy(),
                rtol=1e-12,
                atol=1e-12,
            )
        else:
            assert df_single[col].equals(df_sharded[col])


class TestComputeClusterToCellMapping:
    """Unit tests for the cluster→cell distance metric.

    ``nuc_ellipse_mat[i]`` (``M``) maps the unit circle to the ellipse for
    nucleus ``i``, so the Mahalanobis quadratic form uses
    ``Q = inv(M @ M.T)``. For a diagonal ``M = diag(a, b)`` this reduces to
    ``sqrt((dx/a)^2 + (dy/b)^2)``, which is what we exercise below.
    """

    def test_nearest_centroid_assignment(self):
        """Each cluster is paired with the closest nucleus centroid."""
        nuc_centroid = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        nuc_ellipse_mat = np.tile(np.eye(2), (3, 1, 1))
        nuc_cell_id = np.array([100, 200, 300])

        cluster_id = np.array([1, 2, 3])
        cluster_xy = np.array([[0.5, 0.1], [9.0, 0.2], [0.3, 9.5]])

        out = compute_cluster_to_cell_mapping(
            cluster_id=cluster_id,
            cluster_xy=cluster_xy,
            nuc_centroid=nuc_centroid,
            nuc_ellipse_mat=nuc_ellipse_mat,
            nuc_cell_id=nuc_cell_id,
        )

        assert out["ef_cluster_id"].to_list() == [1, 2, 3]
        assert out["cell_id"].to_list() == [100, 200, 300]

    def test_centroid_distance_is_euclidean(self):
        nuc_centroid = np.array([[0.0, 0.0], [100.0, 100.0]])
        nuc_ellipse_mat = np.tile(np.eye(2), (2, 1, 1))
        nuc_cell_id = np.array([1, 2])

        cluster_xy = np.array([[3.0, 4.0], [103.0, 104.0]])
        out = compute_cluster_to_cell_mapping(
            cluster_id=np.array([10, 20]),
            cluster_xy=cluster_xy,
            nuc_centroid=nuc_centroid,
            nuc_ellipse_mat=nuc_ellipse_mat,
            nuc_cell_id=nuc_cell_id,
        )

        np.testing.assert_allclose(out["centroid_distance"].to_numpy(), [5.0, 5.0])

    def test_mahalanobis_equals_euclidean_for_identity_ellipse(self):
        """With M = I, Mahalanobis collapses to Euclidean distance."""
        nuc_centroid = np.array([[0.0, 0.0]])
        nuc_ellipse_mat = np.array([np.eye(2)])
        nuc_cell_id = np.array([7])

        cluster_xy = np.array([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]])
        out = compute_cluster_to_cell_mapping(
            cluster_id=np.array([1, 2, 3]),
            cluster_xy=cluster_xy,
            nuc_centroid=nuc_centroid,
            nuc_ellipse_mat=nuc_ellipse_mat,
            nuc_cell_id=nuc_cell_id,
        )

        np.testing.assert_allclose(
            out["mahalanobis_distance"].to_numpy(),
            out["centroid_distance"].to_numpy(),
        )
        np.testing.assert_allclose(out["mahalanobis_distance"].to_numpy(), [5.0, 2.0, 1.0])

    def test_mahalanobis_diagonal_ellipse_scales_axes(self):
        """For M = diag(a, b), Mahalanobis distance = sqrt((dx/a)^2 + (dy/b)^2)."""
        a, b = 2.0, 5.0
        nuc_centroid = np.array([[0.0, 0.0]])
        nuc_ellipse_mat = np.array([[[a, 0.0], [0.0, b]]])
        nuc_cell_id = np.array([1])

        cluster_xy = np.array([[a, 0.0], [0.0, b], [a, b], [2 * a, 0.0]])
        out = compute_cluster_to_cell_mapping(
            cluster_id=np.arange(4),
            cluster_xy=cluster_xy,
            nuc_centroid=nuc_centroid,
            nuc_ellipse_mat=nuc_ellipse_mat,
            nuc_cell_id=nuc_cell_id,
        )

        # Points exactly on the ellipse boundary have Mahalanobis = 1
        # (a,0), (0,b) → 1; (a,b) → sqrt(2); (2a,0) → 2
        np.testing.assert_allclose(
            out["mahalanobis_distance"].to_numpy(),
            [1.0, 1.0, np.sqrt(2.0), 2.0],
        )

    def test_mahalanobis_rotated_ellipse(self):
        """A 45°-rotated ellipse: points along the major axis stay on boundary at d=1."""
        a, b = 4.0, 1.0
        theta = np.pi / 4
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        S = np.array([[a, 0.0], [0.0, b]])
        M = R @ S  # maps unit circle to rotated ellipse

        nuc_centroid = np.array([[0.0, 0.0]])
        nuc_ellipse_mat = np.array([M])
        nuc_cell_id = np.array([42])

        # Tip of major axis is R @ (a, 0) = (a/√2, a/√2)
        major_tip = R @ np.array([a, 0.0])
        # Tip of minor axis is R @ (0, b)
        minor_tip = R @ np.array([0.0, b])
        # Center
        center = np.array([0.0, 0.0])

        cluster_xy = np.stack([center, major_tip, minor_tip, 2 * major_tip])
        out = compute_cluster_to_cell_mapping(
            cluster_id=np.arange(4),
            cluster_xy=cluster_xy,
            nuc_centroid=nuc_centroid,
            nuc_ellipse_mat=nuc_ellipse_mat,
            nuc_cell_id=nuc_cell_id,
        )

        np.testing.assert_allclose(
            out["mahalanobis_distance"].to_numpy(),
            [0.0, 1.0, 1.0, 2.0],
            atol=1e-12,
        )

    def test_mahalanobis_uses_assigned_centroids_ellipse(self):
        """Each cluster's Mahalanobis distance uses the ellipse of its nearest centroid."""
        nuc_centroid = np.array([[0.0, 0.0], [100.0, 0.0]])
        # Nucleus 0: narrow in x. Nucleus 1: narrow in y.
        nuc_ellipse_mat = np.array(
            [
                [[1.0, 0.0], [0.0, 10.0]],
                [[10.0, 0.0], [0.0, 1.0]],
            ]
        )
        nuc_cell_id = np.array([0, 1])

        # Cluster A near nuc 0 offset by (1, 0): d = 1.0 (using nuc 0 ellipse)
        # Cluster B near nuc 1 offset by (1, 0): d = 0.1 (using nuc 1 ellipse)
        cluster_xy = np.array([[1.0, 0.0], [101.0, 0.0]])
        out = compute_cluster_to_cell_mapping(
            cluster_id=np.array([0, 1]),
            cluster_xy=cluster_xy,
            nuc_centroid=nuc_centroid,
            nuc_ellipse_mat=nuc_ellipse_mat,
            nuc_cell_id=nuc_cell_id,
        )

        np.testing.assert_allclose(out["mahalanobis_distance"].to_numpy(), [1.0, 0.1])
        assert out["cell_id"].to_list() == [0, 1]


def _make_mapped_tx() -> pl.DataFrame:
    """Step 5 output: three clusters near nucleus 10, one far from both nuclei."""
    return pl.DataFrame(
        {
            "transcript_id": np.arange(7, dtype=np.uint64),
            "feature_name": ["GeneA", "GeneA", "GeneB", "GeneB", "GeneA", "GeneB", "GeneB"],
            "cell_id": [10, 10, 10, 10, 20, 20, 20],
            "x": [0.0, 0.2, 1.0, 1.2, 5.0, 5.2, 5.4],
            "y": [0.0, 0.1, 1.0, 1.1, 5.0, 5.2, 5.4],
            "centroid_distance": [0.1, 0.1, 99.0, 99.0, 2.0, 2.0, 2.0],
            "mahalanobis_distance": [0.5, 0.5, 0.8, 0.8, 1.2, 1.2, 1.2],
            "ef_cluster_id": [1, 1, 2, 2, 3, 3, 3],
        }
    )


def _make_dataset() -> STDataset:
    return STDataset(
        boxes=np.array([[0.0, 0.0, 10.0, 10.0]]),
        nuc_cell_id=np.array([10, 20, 30]),
        nuc_total_tx_counts=np.array([10, 10, 10]),
        nuc_cell_counts=np.array([10, 10, 10]),
        nuc_xy=np.array([[0.0, 0.0], [5.0, 5.0], [50.0, 50.0]]),
        nuc_ellipse_mat=np.tile(np.eye(2), (3, 1, 1)),
        nuc_countmat_nuc_idx=np.array([], dtype=int),
        nuc_countmat_gene_idx=np.array([], dtype=int),
        nuc_countmat_counts=np.array([], dtype=int),
        genes=np.array(["GeneA", "GeneB"]),
    )


def _make_original_tx(path):
    pl.DataFrame(
        {
            "transcript_id": np.arange(9, dtype=np.uint64),
            "x": np.arange(9, dtype=np.float64),
            "y": np.zeros(9),
            "overlaps_nucleus": np.zeros(9, dtype=np.uint8),
        }
    ).write_parquet(path)


def test_classify_clusters_categories(tmp_path):
    """Anchored needs mahalanobis <= 1 AND centroid distance <= cd_cutoff; the rest
    are denovo / fragment by n_tx against max(percentile, min_tx_count)."""
    tx_path = tmp_path / "ef.parquet"
    _make_original_tx(tmp_path / "orig.parquet")
    calculate_tx_distances(_make_mapped_tx().lazy(), str(tmp_path / "orig.parquet")).sink_parquet(
        tx_path
    )

    info, thr = classify_clusters(
        str(tx_path),
        nuc_cell_counts=np.array([10, 10, 10]),
        denovo_min_tx_pctile=0.0,
        min_tx_count=3,
    )
    cats = dict(zip(info["ef_cluster_id"].to_list(), info["cell_category"].to_list()))
    ids = dict(zip(info["ef_cluster_id"].to_list(), info["unified_cell_id"].to_list()))
    assert thr == 3.0
    assert cats == {1: "nucleus_anchored", 2: "fragment", 3: "denovo"}
    assert ids == {1: "10", 2: "fragment_2", 3: "denovo_3"}

    ## Percentile wins over the floor when it is larger
    _, thr = classify_clusters(
        str(tx_path),
        nuc_cell_counts=np.array([10, 10, 10]),
        denovo_min_tx_pctile=50.0,
        min_tx_count=3,
    )
    assert thr == 10.0


def test_post_process_merge_outputs(tmp_path):
    """ef.parquet carries ef_cell_id (UNASSIGNED for noise) and x_initial from the original
    transcripts; ef.h5ad keeps every cell, including empty nuclei."""
    mapped = tmp_path / "mapped.parquet"
    orig = tmp_path / "orig.parquet"
    noise_meta = tmp_path / "noise_meta.parquet"
    _make_mapped_tx().write_parquet(mapped)
    _make_original_tx(orig)
    pl.DataFrame(
        {
            "transcript_id": np.arange(9, dtype=np.int64),
            "feature_name": ["GeneA"] * 9,
            "x": np.full(9, 7.0),
            "y": np.full(9, 7.0),
            "is_noise": [False] * 7 + [True, True],
            "tx_noise_prob_0": np.full(9, 0.1, dtype=np.float32),
            "tx_noise_prob_1": np.array([0.1] * 7 + [0.9, 0.9], dtype=np.float32),
        }
    ).write_parquet(noise_meta)

    post_process_merge(
        mapped_files=[str(mapped)],
        dataset=_make_dataset(),
        original_tx_fname=str(orig),
        output_fname=str(tmp_path / "ef.parquet"),
        anndata_fname=str(tmp_path / "ef.h5ad"),
        noise_meta_fname=str(noise_meta),
        work_dir=str(tmp_path),
        denovo_min_tx_pctile=0.0,
        min_tx_count=3,
    )

    ef = pl.read_parquet(tmp_path / "ef.parquet").sort("transcript_id")
    assert ef.height == 9
    assert (
        ef["ef_cell_id"].to_list()
        == ["10", "10"] + ["fragment_2"] * 2 + ["denovo_3"] * 3 + ["UNASSIGNED"] * 2
    )
    np.testing.assert_array_equal(ef["x_initial"].to_numpy(), np.arange(9, dtype=float))

    adata = anndata.read_h5ad(tmp_path / "ef.h5ad")
    obs = adata.obs
    assert set(obs.index) == {"10", "20", "30", "fragment_2", "denovo_3"}
    assert obs.loc["10", "cell_category"] == "nucleus_anchored"
    assert obs.loc["30", "cell_category"] == "nucleus_anchored"  # empty nucleus kept
    assert obs.loc["30", "n_tx"] == 0
    assert obs.loc["fragment_2", "cell_category"] == "fragment"
    assert obs.loc["denovo_3", "cell_category"] == "denovo"
    ## Anchored cells sit at their nucleus centroid; others at their mean flowed position
    assert (obs.loc["10", "x_centroid"], obs.loc["10", "y_centroid"]) == (0.0, 0.0)
    np.testing.assert_allclose(obs.loc["denovo_3", "x_centroid"], 5.2)
    assert adata.uns["denovo_tx_threshold"] == 3.0


def _write_inference_shards(tmp_path, n_tx=5_000, n_shards=3, feature_names=False, seed=0):
    """Inference-like shards: each transcript appears in 1-4 patches / subsets, with
    exact distance ties so the patch / subset tie-breakers matter."""
    rng = np.random.default_rng(seed)
    copies = rng.integers(1, 5, n_tx)
    tx_idx = np.repeat(np.arange(n_tx, dtype=np.int64) * 7 + 3, copies)  # sparse ids
    n = len(tx_idx)
    gene_idx = rng.integers(0, 5, n)
    df = pl.DataFrame(
        {
            "tx_idx": tx_idx,
            "tx_x": rng.normal(size=n),
            "tx_y": rng.normal(size=n),
            "tx_initial_x": rng.normal(size=n),
            "tx_initial_y": rng.normal(size=n),
            "tx_gene_idx": gene_idx,
            "tx_dist": rng.integers(0, 3, n).astype(np.float32),
            "patch_idx_0": rng.integers(0, 2, n),
            "patch_idx_1": rng.integers(0, 2, n),
            "patch_idx_2": rng.integers(0, 2, n),
            "subset_idx": rng.integers(0, 50, n),
            "tx_noise_prob_0": rng.random(n, dtype=np.float32),
            "tx_noise_prob_1": rng.random(n, dtype=np.float32),
        }
    )
    if feature_names:
        df = df.with_columns(pl.format("G{}", pl.col("tx_gene_idx")).alias("feature_name"))
    ## A transcript's copies must be distinguishable by the full sort key, as in inference
    df = df.unique(subset=["tx_idx", *DEDUP_SORT_COLS[1:]], keep="first").sample(
        fraction=1.0, shuffle=True, seed=seed
    )
    paths = []
    for i, part in enumerate(np.array_split(np.arange(df.height), n_shards)):
        paths.append(str(tmp_path / f"part-{i:04d}.parquet"))
        df[part].write_parquet(paths[-1])
    return paths, df


class TestFilterUniqueAndRemapTx:
    idx2genes = {i: f"g{i}" for i in range(5)}

    def _reference(self, df):
        return (
            df.sort(DEDUP_SORT_COLS)
            .unique(subset="tx_idx", keep="first")
            .sort("tx_idx")
            .select("tx_idx", "tx_x", "tx_y", "tx_dist")
        )

    @pytest.mark.parametrize("feature_names", [False, True])
    @pytest.mark.parametrize("rows_per_bucket", [10**9, 2_000, 1])
    def test_buckets_keep_the_same_copies(self, tmp_path, feature_names, rows_per_bucket):
        paths, df = _write_inference_shards(tmp_path, feature_names=feature_names)
        out = str(tmp_path / "out.parquet")
        filter_unique_and_remap_tx(paths, out, self.idx2genes, rows_per_bucket=rows_per_bucket)
        got = pl.read_parquet(out).sort("transcript_id")

        ref = self._reference(df)
        assert got.height == ref.height == df["tx_idx"].n_unique()
        assert got["transcript_id"].to_list() == ref["tx_idx"].to_list()
        for a, b in [("x", "tx_x"), ("y", "tx_y"), ("tx_dist", "tx_dist")]:
            np.testing.assert_array_equal(got[a].to_numpy(), ref[b].to_numpy())
        assert set(got.columns) >= {"transcript_id", "x", "y", "feature_name", "is_noise"}
        assert not {"tx_initial_x", "tx_initial_y", *DEDUP_SORT_COLS[1:]} & set(got.columns)
        prefix = "G" if feature_names else "g"
        assert got["feature_name"].str.starts_with(prefix).all()

    def test_bucketed_output_matches_single_pass(self, tmp_path):
        paths, _ = _write_inference_shards(tmp_path, feature_names=True, seed=3)
        one, many = str(tmp_path / "one.parquet"), str(tmp_path / "many.parquet")
        filter_unique_and_remap_tx(paths, one, self.idx2genes, rows_per_bucket=10**9)
        filter_unique_and_remap_tx(paths, many, self.idx2genes, rows_per_bucket=1_000)
        a = pl.read_parquet(one).sort("transcript_id")
        b = pl.read_parquet(many).sort("transcript_id")
        assert a.schema == b.schema
        assert a.equals(b)
        ## bucket scratch files are cleaned up
        assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("dedup-")) == []


def _pairs_single_linkage(xy: np.ndarray, epsilon: float) -> np.ndarray:
    """Reference: connected components over every pair within epsilon."""
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    n = xy.shape[0]
    pairs = KDTree(xy).query_pairs(epsilon, output_type="ndarray")
    if pairs.size == 0:
        return np.arange(n)
    graph = coo_array((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    n_joint = len(np.unique(np.stack([a, b], axis=1), axis=0))
    return n_joint == len(np.unique(a)) == len(np.unique(b))


class TestSingleLinkage:
    """The grid version of _single_linkage gives the same clusters as listing all pairs."""

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_pairs_on_blobs(self, seed):
        from ebbf.inference.post_process import _single_linkage

        rng = np.random.default_rng(seed)
        ## Dense blobs (converged cells), loose transcripts, and exact duplicates
        centers = rng.uniform(0, 60, size=(25, 2))
        blob = centers[rng.integers(0, 25, 4000)] + rng.normal(0, 0.4, size=(4000, 2))
        loose = rng.uniform(-5, 65, size=(1500, 2))
        xy = np.concatenate([blob, loose, blob[:300]])
        for eps in (0.5, 1.5, 3.0):
            got = _single_linkage(xy, eps)
            assert got.dtype == np.int64 and got.shape == (len(xy),)
            assert _same_partition(got, _pairs_single_linkage(xy, eps))

    def test_chains_at_spacing(self):
        from ebbf.inference.post_process import _single_linkage

        ## Points spaced just under / over epsilon along lines at several angles
        eps = 1.5
        pieces = []
        for k, angle in enumerate(np.linspace(0, np.pi / 2, 7)):
            step = eps * (0.999 if k % 2 == 0 else 1.001)
            t = np.arange(30)[:, None] * step
            pieces.append(np.array([0.0, 10.0 * k]) + t * [np.cos(angle), np.sin(angle)])
        xy = np.concatenate(pieces)
        got = _single_linkage(xy, eps)
        assert _same_partition(got, _pairs_single_linkage(xy, eps))

    def test_small_inputs(self):
        from ebbf.inference.post_process import _single_linkage

        assert _single_linkage(np.zeros((0, 2)), 1.5).shape == (0,)
        assert _single_linkage(np.array([[3.0, 4.0]]), 1.5).tolist() == [0]
        xy = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0]])
        got = _single_linkage(xy, 1.5)
        assert got[0] == got[1] != got[2]


def _old_grid_connected_components(input_path: str) -> pl.DataFrame:
    """Reference: step 4 as it was (polars join on transcript_id + scipy components)."""
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    part = pl.read_parquet(input_path).with_columns(ck_encode())
    v0 = part.filter(pl.col("grid_version") == 0).select("transcript_id", ck0="_ck")
    v1 = part.filter(pl.col("grid_version") == 1).select("transcript_id", ck1="_ck")
    edges = v0.join(v1, on="transcript_id").select("ck0", "ck1").unique()
    u0, i0 = np.unique(edges["ck0"].to_numpy(), return_inverse=True)
    u1, i1 = np.unique(edges["ck1"].to_numpy(), return_inverse=True)
    n = len(u0) + len(u1)
    graph = coo_array((np.ones(len(edges)), (i0, i1 + len(u0))), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    mapping = dict(zip(np.concatenate([u0, u1]).tolist(), labels.tolist()))
    return part.filter(pl.col("grid_version") == 0).with_columns(
        pl.col("_ck").replace_strict(mapping).alias("ef_cluster_id")
    )


def _write_step3_file(root, grid_version, file_group, tx, sgl, cid):
    d = os.path.join(root, f"grid_version={grid_version}", f"file_group={file_group}")
    os.makedirs(d, exist_ok=True)
    pl.DataFrame(
        {
            "transcript_id": pl.Series(tx, dtype=pl.Int64),
            "x": pl.Series(np.zeros(len(tx)), dtype=pl.Float32),
            "super_grid_label": pl.Series(sgl, dtype=pl.Int64),
            "file_group": pl.Series([file_group] * len(tx), dtype=pl.Int32),
            "grid_version": pl.Series([grid_version] * len(tx), dtype=pl.Int32),
            "cluster_id": pl.Series(cid, dtype=pl.Int64),
        }
    ).write_parquet(os.path.join(d, "data.parquet"))


class TestGridConnectedComponents:
    @pytest.mark.parametrize("rows_per_bucket", [50_000_000, 7_000])
    def test_matches_join_on_pipeline_output(self, tmp_path, monkeypatch, rows_per_bucket):
        """Steps 2-3 on clumpy synthetic data with sparse transcript ids, then step 4
        against the previous join-based version."""
        import ebbf.inference.post_process as pp
        from ebbf.inference.post_process import grid_connected_components, grid_level_cluster

        monkeypatch.setattr(pp, "CC_ROWS_PER_BUCKET", rows_per_bucket)
        rng = np.random.default_rng(0)
        centers = rng.uniform(0, 400, size=(300, 2))
        xy = np.concatenate(
            [
                centers[rng.integers(0, 300, 30_000)] + rng.normal(0, 2.0, (30_000, 2)),
                rng.uniform(0, 400, size=(10_000, 2)),
            ]
        )
        tx = rng.choice(10**14, size=len(xy), replace=False)
        step1 = str(tmp_path / "step1.parquet")
        pl.DataFrame(
            {
                "transcript_id": tx,
                "x": xy[:, 0].astype(np.float32),
                "y": xy[:, 1].astype(np.float32),
                "feature_name": rng.choice(["A", "B"], len(xy)),
            }
        ).write_parquet(step1)
        step2, step3 = str(tmp_path / "step2"), str(tmp_path / "step3")
        double_grid_and_group(step1, step2, cluster_distance=1.5, min_size=2_000, n_file_groups=7)
        grid_level_cluster(step2, step3, epsilon=1.5, n_workers=1)

        out = str(tmp_path / "step4.parquet")
        grid_connected_components(step3, out, n_threads=3)
        got = pl.read_parquet(out)
        ref = _old_grid_connected_components(step3)

        assert got.height == ref.height == len(xy)
        assert set(got.columns) == set(ref.columns)
        j = got.select("transcript_id", "_ck", a="ef_cluster_id").join(
            ref.select("transcript_id", "_ck", b="ef_cluster_id"), on="transcript_id"
        )
        assert j.height == len(xy)
        assert (j["_ck"] == j["_ck_right"]).all()
        n_a, n_b = j["a"].n_unique(), j["b"].n_unique()
        assert n_a == n_b == j.select("a", "b").n_unique()
        assert 1 < n_a < len(xy)

    @pytest.mark.parametrize("rows_per_bucket", [50_000_000, 2])
    def test_links_and_missing_transcripts(self, tmp_path, monkeypatch, rows_per_bucket):
        """Grid-0 clusters linked through grid 1 (also across files); transcripts that
        are missing from grid 1 keep their own grid-0 cluster."""
        import ebbf.inference.post_process as pp
        from ebbf.inference.post_process import grid_connected_components

        monkeypatch.setattr(pp, "CC_ROWS_PER_BUCKET", rows_per_bucket)
        root = str(tmp_path / "step3")
        ## grid 0: file 0 has clusters A={1,2} B={3}; file 1 has C={4,5} D={6} E={7}
        _write_step3_file(root, 0, 0, [1, 2, 3], [0, 0, 0], [0, 0, 1])
        _write_step3_file(root, 0, 1, [4, 5, 6, 7], [1, 1, 1, 1], [0, 0, 1, 2])
        ## grid 1: {2,4} links A-C, {3} alone, {5,6} links C-D; 7 is missing from grid 1
        _write_step3_file(root, 1, 3, [2, 4, 1], [3, 3, 3], [0, 0, 0])
        _write_step3_file(root, 1, 4, [3, 5, 6], [4, 4, 4], [5, 7, 7])

        out = str(tmp_path / "step4.parquet")
        grid_connected_components(root, out, n_threads=2)
        got = dict(pl.read_parquet(out).select("transcript_id", "ef_cluster_id").iter_rows())
        assert len(got) == 7
        assert got[1] == got[2] == got[4] == got[5] == got[6]
        assert len({got[1], got[3], got[7]}) == 3
