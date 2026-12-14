"""
Cell boundary polygons for EBBF cells.

Outlines each EBBF transcript cluster with a smooth density contour (falling back
to a convex hull) and writes them to GeoParquet.
"""

import gc
import logging
import os
import shutil
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from shapely.geometry import MultiPoint, Polygon
from skimage.measure import find_contours
from tqdm import tqdm

logger = logging.getLogger(__name__)


def raster_density_region(
    points: np.ndarray,
    resolution: float = 1.0,
    sigma: float = 1.0,
    threshold_rel: float = 0.15,
    max_bins: int = 2048,
) -> Polygon | None:
    """
    Outline a cluster's points: bin them on a grid of fixed size `resolution`
    (data units, um for Xenium), blur with a Gaussian of `sigma` bins, and
    take the largest contour at `threshold_rel` of the peak density.

    The grid is fixed in data units rather than stretched to each cluster's
    bounding box, so sparse and elongated clusters get the same smoothing as
    dense round ones. A cluster wider than `max_bins` bins gets a coarser grid.

    Args:
        points: 2D array of shape (n, 2) containing x, y coordinates
        resolution: Grid bin size in data units
        sigma: Smallest Gaussian blur, in bins; sparse clusters are blurred
            more, about their typical spacing between points
        threshold_rel: Contour level relative to the peak of the blurred density
        max_bins: Largest number of bins along either axis

    Returns:
        A shapely Polygon or None on failure
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return None
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    res = max(resolution, float((hi - lo).max()) / max_bins)
    # Blur at least about the typical spacing between points, so a sparse
    # cluster gives one connected region rather than a blob per point.
    sd = pts.std(axis=0)
    spacing = 2.0 * float(np.sqrt(sd[0] * sd[1])) / np.sqrt(len(pts))
    sigma = max(sigma, spacing / res)
    pad = (3 * sigma + 2) * res
    lo = lo - pad
    nb = np.ceil((hi + pad - lo) / res).astype(int)
    Z, _, _ = np.histogram2d(
        pts[:, 1],
        pts[:, 0],
        bins=[nb[1], nb[0]],
        range=[[lo[1], lo[1] + nb[1] * res], [lo[0], lo[0] + nb[0] * res]],
    )
    Z = gaussian_filter(Z, sigma, mode="constant")
    contours = find_contours(Z, level=threshold_rel * Z.max())
    if not contours:
        return None
    contour = max(contours, key=len)
    if len(contour) < 4:
        return None
    # contour is (row, col) in bin index space; bin i is centred at lo + (i + 0.5) * res
    poly = Polygon(
        np.column_stack([lo[0] + (contour[:, 1] + 0.5) * res, lo[1] + (contour[:, 0] + 0.5) * res])
    )
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    poly = poly.simplify(0.1 * res)
    if poly.geom_type != "Polygon" or poly.is_empty or poly.area <= 0:
        return None
    return poly


def _polygon_for_cluster(points: np.ndarray) -> tuple[Polygon | None, str]:
    """Build a polygon for a single cluster's transcript points.

    Returns (polygon, method) where method is one of "raster_density",
    "convex_hull", or "failed" (with polygon=None).
    """
    n_pts = len(points)
    if n_pts < 3:
        return None, "failed"

    if n_pts >= 10:
        poly = raster_density_region(points)
        if poly is not None:
            return poly, "raster_density"

    poly = MultiPoint(points).convex_hull
    if poly.geom_type == "Polygon":
        return poly, "convex_hull"
    return None, "failed"


def _resolve_orig_lf(original_tx_fname: str):
    """Build a lazy frame of (transcript_id, x_location, y_location) from original tx."""
    import polars as pl

    orig_cols = pl.scan_parquet(original_tx_fname).collect_schema().names()
    if "x" in orig_cols and "y" in orig_cols:
        return pl.scan_parquet(original_tx_fname).select(
            [
                pl.col("transcript_id"),
                pl.col("x").alias("x_location"),
                pl.col("y").alias("y_location"),
            ]
        )
    if "x_location" in orig_cols and "y_location" in orig_cols:
        return pl.scan_parquet(original_tx_fname).select(
            ["transcript_id", "x_location", "y_location"]
        )
    raise ValueError(
        f"Could not find coordinate columns in {original_tx_fname}. "
        "Expected 'x', 'y' or 'x_location', 'y_location'."
    )


# Transcripts read into memory at once: one bucket of clusters (cluster-id hash), ~24 bytes a row.
BOUNDARY_ROWS_PER_BUCKET = 150_000_000


def _polygons_for_slice(
    pts: np.ndarray, starts: np.ndarray, k0: int
) -> list[tuple[int, Polygon | None, str]]:
    """Build polygons for clusters k0, k0+1, ...; cluster k0+j is pts[starts[j]:starts[j+1]]."""
    out = []
    for j in range(len(starts) - 1):
        poly, method = _polygon_for_cluster(pts[starts[j] : starts[j + 1]])
        out.append((k0 + j, poly, method))
    return out


def _polygons_for_task(
    task: tuple[str, int, int, np.ndarray],
) -> list[tuple[int, Polygon | None, str]]:
    """Pool task: attach to the bucket's points in shared memory and build a range of clusters.

    Attaches per task (one mmap) rather than caching the handle, so no worker
    keeps a finished bucket's block mapped after the parent unlinks it.
    """
    from multiprocessing import shared_memory

    shm_name, n_pts, k0, starts = task
    shm = shared_memory.SharedMemory(name=shm_name)
    pts = None
    try:
        pts = np.ndarray((n_pts, 2), dtype=np.float64, buffer=shm.buf)
        return _polygons_for_slice(pts, starts, k0)
    finally:
        # Drop the view before closing, or close() fails on the exported buffer.
        pts = None
        shm.close()


def _n_available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def build_ebbf_boundaries_to_parquet(
    ef_tx_fname: str,
    original_tx_fname: str,
    output_path: str | Path,
    chunk_size: int = 1000,
    n_workers: int | None = None,
) -> int:
    """
    Build one EBBF boundary polygon per ef_cluster_id and write them to parquet.

    Positions are the original transcript positions: `x_initial`/`y_initial`
    in the ef-tx table if present, otherwise joined from `original_tx_fname`.
    Transcripts without a position are left out. The transcripts are read
    once, in buckets of
    clusters by cluster-id hash, so at most ~BOUNDARY_ROWS_PER_BUCKET rows are
    in memory. Each bucket is sorted by cluster id, and its clusters are split
    into tasks of `chunk_size` clusters, built in parallel by `n_workers`
    spawned processes (default: all CPUs available to this process). The
    bucket's positions are written into one shared-memory block that the
    workers read without copying. Each bucket is written to a part file; the
    parts are concatenated into `output_path` at the end.

    Workers are started with `spawn`, not `fork`: forking after Polars has
    run can copy locks held by its threads and hang the workers.

    Returns the number of polygons written.
    """
    import multiprocessing
    from multiprocessing import shared_memory

    import polars as pl

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if n_workers is None:
        n_workers = _n_available_cpus()
    n_workers = max(1, n_workers)

    n_rows = pl.scan_parquet(ef_tx_fname).select(pl.len()).collect().item()
    n_buckets = max(1, -(-n_rows // BOUNDARY_ROWS_PER_BUCKET))
    logger.info(
        "%d transcripts; %d bucket(s); %d worker(s), %d clusters per task",
        n_rows,
        n_buckets,
        n_workers,
        chunk_size,
    )

    ef_cols = pl.scan_parquet(ef_tx_fname).collect_schema().names()
    tx_lf = pl.scan_parquet(ef_tx_fname).filter(pl.col("ef_cluster_id").is_not_null())
    if "x_initial" in ef_cols and "y_initial" in ef_cols:
        # Post-processing already copied the original positions into the ef-tx table.
        tx_lf = tx_lf.select(
            "ef_cluster_id",
            pl.col("x_initial").alias("x_location"),
            pl.col("y_initial").alias("y_location"),
        )
    else:
        tx_lf = tx_lf.select(["transcript_id", "ef_cluster_id"]).join(
            _resolve_orig_lf(original_tx_fname), on="transcript_id", how="inner"
        )
    tx_lf = tx_lf.select(["ef_cluster_id", "x_location", "y_location"]).drop_nulls(
        ["x_location", "y_location"]
    )

    parts_dir = Path(tempfile.mkdtemp(prefix="ebbf_boundaries_parts_", dir=output_path.parent))
    logger.info("Writing intermediate part files to %s", parts_dir)

    counts = {"raster_density": 0, "convex_hull": 0, "failed": 0}
    part_paths: list[Path] = []
    pool = None
    pool_ok = False

    try:
        for bucket in range(n_buckets):
            lf = tx_lf
            if n_buckets > 1:
                lf = lf.filter(pl.col("ef_cluster_id").hash(seed=0) % n_buckets == bucket)
            df = lf.collect(engine="streaming").sort("ef_cluster_id", maintain_order=True)
            n_pts = len(df)
            if n_pts == 0:
                continue
            cid = df.get_column("ef_cluster_id").to_numpy()
            first = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
            cluster_ids = cid[first]
            starts = np.append(first, n_pts)
            del cid
            n_cl = len(cluster_ids)
            logger.info(
                "Bucket %d/%d: %d transcripts, %d clusters",
                bucket + 1,
                n_buckets,
                n_pts,
                n_cl,
            )
            ranges = [(i, min(i + chunk_size, n_cl)) for i in range(0, n_cl, chunk_size)]

            shm = None
            if n_workers > 1 and len(ranges) > 1:
                shm = shared_memory.SharedMemory(create=True, size=n_pts * 2 * 8)
                pts = np.ndarray((n_pts, 2), dtype=np.float64, buffer=shm.buf)
            else:
                pts = np.empty((n_pts, 2), dtype=np.float64)
            try:
                pts[:, 0] = df.get_column("x_location").to_numpy()
                pts[:, 1] = df.get_column("y_location").to_numpy()
                del df

                if shm is None:
                    results = (_polygons_for_slice(pts, starts[i : j + 1], i) for i, j in ranges)
                else:
                    if pool is None:
                        ctx = multiprocessing.get_context("spawn")
                        pool = ctx.Pool(min(n_workers, len(ranges)))
                    tasks = [(shm.name, n_pts, i, starts[i : j + 1]) for i, j in ranges]
                    results = pool.imap(_polygons_for_task, tasks)

                ids_out, geoms, methods = [], [], []
                with tqdm(
                    total=n_cl,
                    desc=f"Building boundaries ({bucket + 1}/{n_buckets})",
                    unit="cluster",
                    mininterval=30,
                ) as pbar:
                    for res in results:
                        for k, poly, method in res:
                            if poly is None:
                                counts["failed"] += 1
                            else:
                                counts[method] += 1
                                ids_out.append(cluster_ids[k])
                                geoms.append(poly)
                                methods.append(method)
                        pbar.update(len(res))
            finally:
                # Drop the view before closing, or close() fails on the exported buffer.
                del pts
                if shm is not None:
                    shm.close()
                    shm.unlink()

            if geoms:
                gdf_part = gpd.GeoDataFrame(
                    {
                        "ef_cluster_id": np.asarray(ids_out),
                        "geometry": geoms,
                        "boundary_method": methods,
                    },
                    geometry="geometry",
                )
                gdf_part["segmentation"] = "EBBF"
                gdf_part["ef_cluster_id"] = gdf_part["ef_cluster_id"].astype(str)
                part_path = parts_dir / f"part-{bucket:05d}.parquet"
                gdf_part.to_parquet(part_path)
                part_paths.append(part_path)
                del gdf_part
            del ids_out, geoms, methods
            gc.collect()

        if pool is not None:
            pool.close()
            pool.join()
            pool_ok = True

        n_total = counts["raster_density"] + counts["convex_hull"]
        logger.info(
            "Polygon stats: raster_density=%d, convex_hull=%d, failed=%d, total=%d",
            counts["raster_density"],
            counts["convex_hull"],
            counts["failed"],
            n_total,
        )

        if not part_paths:
            raise RuntimeError("No part files were written; nothing to concatenate")

        logger.info("Concatenating %d part files into %s...", len(part_paths), output_path)
        gdf_full = pd.concat((gpd.read_parquet(p) for p in part_paths), ignore_index=True)
        gdf_full = gpd.GeoDataFrame(gdf_full, geometry="geometry")
        gdf_full.to_parquet(output_path)
        logger.info("Wrote %s (%d polygons)", output_path, len(gdf_full))
        return len(gdf_full)
    finally:
        if pool is not None and not pool_ok:
            pool.terminate()
            pool.join()
        shutil.rmtree(parts_dir, ignore_errors=True)
