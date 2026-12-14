"""Tests for building EBBF cell boundary polygons."""

import geopandas as gpd
import numpy as np
import polars as pl
import pytest
import shapely

import ebbf.inference.visualization as vis


def _write_inputs(tmp_path, seed=0, frac_missing=0.0, with_initial=False):
    """Synthetic ef-tx and original-tx parquet files.

    Gaussian-blob clusters of 1-2 (failed), 3-9 (convex hull) and 10-400
    transcripts, plus one elongated cluster, at sparse 64-bit cluster ids;
    noise rows with a null cluster id; rows in shuffled order. A fraction
    `frac_missing` of transcripts is left out of the original transcripts.
    With `with_initial`, the ef-tx table also carries x_initial/y_initial,
    as post-processing writes it.

    Returns (ef path, original path, {cluster id: points with a position}).
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sizes = np.concatenate([[1, 2, 3, 5, 9, 10, 49, 50, 199, 200], rng.integers(1, 400, size=150)])
    cluster_ids = rng.choice(10**15, size=len(sizes), replace=False).astype(np.int64)
    centers = rng.uniform(0, 5000, size=(len(sizes), 2))
    pts = []
    for i, n in enumerate(sizes):
        scale = [20, 2] if i == len(sizes) - 1 else rng.uniform(2, 8)
        pts.append(centers[i] + rng.normal(scale=scale, size=(n, 2)))
    n_noise = 300
    xy = np.concatenate(pts + [rng.uniform(0, 5000, (n_noise, 2))])
    cid = np.concatenate(
        [np.full(n, c) for c, n in zip(cluster_ids, sizes, strict=True)]
        + [np.zeros(n_noise, np.int64)]
    )
    is_noise = np.r_[np.zeros(len(xy) - n_noise, bool), np.ones(n_noise, bool)]
    tx_id = rng.choice(10**14, size=len(xy), replace=False).astype(np.uint64)
    keep = rng.random(len(xy)) >= frac_missing
    order = rng.permutation(len(xy))

    ef = pl.DataFrame({"transcript_id": tx_id[order], "ef_cluster_id": cid[order]}).with_columns(
        pl.when(pl.Series(is_noise[order]))
        .then(None)
        .otherwise(pl.col("ef_cluster_id"))
        .alias("ef_cluster_id")
    )
    if with_initial:
        ef = ef.with_columns(
            x_initial=np.where(keep, xy[:, 0], np.nan)[order],
            y_initial=np.where(keep, xy[:, 1], np.nan)[order],
        ).with_columns(pl.col("x_initial", "y_initial").fill_nan(None))
    orig = pl.DataFrame({"transcript_id": tx_id[keep], "x": xy[keep, 0], "y": xy[keep, 1]})
    ef_path, orig_path = tmp_path / "ef.parquet", tmp_path / "orig.parquet"
    ef.write_parquet(ef_path)
    orig.write_parquet(orig_path)
    clusters = {int(c): xy[(cid == c) & keep & ~is_noise] for c in cluster_ids}
    return ef_path, orig_path, clusters


def _build(tmp_path, ef_path, orig_path, name="out.parquet", **kw):
    out = tmp_path / "out" / name
    n = vis.build_ebbf_boundaries_to_parquet(str(ef_path), str(orig_path), out, **kw)
    got = gpd.read_parquet(out)
    assert n == len(got)
    assert not list((tmp_path / "out").glob("ebbf_boundaries_parts_*"))
    return got.set_index("ef_cluster_id").sort_index()


def _check_polygons(got, clusters):
    assert set(got.index) == {str(c) for c, p in clusters.items() if len(p) >= 3}
    assert got.index.is_unique
    assert (got["segmentation"] == "EBBF").all()
    assert set(got.columns) == {"geometry", "boundary_method", "segmentation"}
    coverage = []
    for c, p in clusters.items():
        if len(p) < 3:
            continue
        row = got.loc[str(c)]
        geom = row.geometry
        assert geom.geom_type == "Polygon" and geom.is_valid and geom.area > 0
        inside = shapely.contains_xy(geom.buffer(1.0), p[:, 0], p[:, 1]).mean()
        if len(p) < 10:
            assert row.boundary_method == "convex_hull"
            assert inside == 1.0
        else:
            assert row.boundary_method == "raster_density"
            coverage.append(inside)
    # The outline is the 15%-of-peak density contour: it covers the bulk of a
    # cluster's points (to within a grid bin), leaving out sparse outliers.
    assert min(coverage) >= 0.6
    assert np.median(coverage) >= 0.85


def test_build_boundaries_polygons(tmp_path):
    ef_path, orig_path, clusters = _write_inputs(tmp_path)
    _check_polygons(_build(tmp_path, ef_path, orig_path, n_workers=1), clusters)


@pytest.mark.parametrize(
    ("rows_per_bucket", "n_workers", "chunk_size"),
    [(5_000, 1, 1000), (5_000, 3, 7), (250_000_000, 2, 4)],
)
def test_build_boundaries_independent_of_buckets_and_workers(
    tmp_path, monkeypatch, rows_per_bucket, n_workers, chunk_size
):
    ef_path, orig_path, _ = _write_inputs(tmp_path)
    ref = _build(tmp_path, ef_path, orig_path, "ref.parquet", n_workers=1)
    monkeypatch.setattr(vis, "BOUNDARY_ROWS_PER_BUCKET", rows_per_bucket)
    got = _build(tmp_path, ef_path, orig_path, n_workers=n_workers, chunk_size=chunk_size)
    assert got.index.equals(ref.index)
    assert (got["boundary_method"] == ref["boundary_method"]).all()
    assert shapely.equals_exact(got.geometry.values, ref.geometry.values, tolerance=1e-9).all()


@pytest.mark.parametrize("frac_missing", [0.0, 0.05])
def test_build_boundaries_initial_positions_match_join(tmp_path, frac_missing):
    """x_initial/y_initial in the ef-tx table give the same polygons as joining
    the original transcripts; transcripts without a position are skipped."""
    ef_a, orig_a, clusters = _write_inputs(
        tmp_path / "a", frac_missing=frac_missing, with_initial=True
    )
    ef_b, orig_b, _ = _write_inputs(tmp_path / "b", frac_missing=frac_missing)
    got = _build(tmp_path, ef_a, orig_a, "initial.parquet", n_workers=2)
    joined = _build(tmp_path, ef_b, orig_b, "joined.parquet", n_workers=2)
    _check_polygons(got, clusters)
    assert got.index.equals(joined.index)
    assert shapely.equals_exact(got.geometry.values, joined.geometry.values, tolerance=1e-9).all()


def test_build_ebbf_boundaries_in_memory_matches_parquet(tmp_path):
    ef_path, orig_path, _ = _write_inputs(tmp_path)
    ref = _build(tmp_path, ef_path, orig_path)
    got = vis.build_ebbf_boundaries(str(ef_path), str(orig_path))
    got = got.set_index("ef_cluster_id").sort_index()
    assert got.index.equals(ref.index)
    assert shapely.equals_exact(got.geometry.values, ref.geometry.values, tolerance=1e-9).all()


def test_raster_density_region_degenerate_inputs():
    assert vis.raster_density_region(np.zeros((2, 2))) is None
    assert vis.raster_density_region(np.zeros((5, 3))) is None
    # All points on one spot: still a small valid polygon around it.
    poly = vis.raster_density_region(np.full((20, 2), 7.0))
    assert poly is not None and poly.is_valid and poly.contains(shapely.Point(7, 7))
