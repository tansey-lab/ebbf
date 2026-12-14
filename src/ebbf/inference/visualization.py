"""
Visualization module for comparing cell boundaries from different segmentation methods.

Creates smooth density boundaries from EBBF transcript assignments and compares
them with default Xenium cell boundaries.
"""

import gc
import logging
import os
import shutil
import tempfile
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from shapely.geometry import MultiPoint, Polygon
from skimage.measure import find_contours
from tqdm import tqdm

from ebbf.data.formats import (
    InputFormat,
    detect_input_format,
    has_cell_boundaries,
    load_cell_boundaries,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def build_ebbf_boundaries(
    ef_tx_fname: str,
    original_tx_fname: str,
) -> gpd.GeoDataFrame:
    """
    Build one boundary polygon per ef_cluster_id, in memory.

    Same polygons as build_ebbf_boundaries_to_parquet (which this calls,
    via a temporary file).

    Args:
        ef_tx_fname: Path to the EBBF transcript assignment parquet file
        original_tx_fname: Path to original transcripts parquet file with x, y coordinates

    Returns:
        GeoDataFrame with EBBF cell polygons
    """
    with tempfile.TemporaryDirectory(prefix="ebbf_boundaries_") as tmp:
        out = Path(tmp) / "cell_boundaries_ebbf.parquet"
        build_ebbf_boundaries_to_parquet(ef_tx_fname, original_tx_fname, out)
        gdf_ebbf = gpd.read_parquet(out)
    logger.info("  EBBF: %d cell polygons", len(gdf_ebbf))
    return gdf_ebbf


def load_default_boundaries(xenium_dir: str) -> gpd.GeoDataFrame:
    """
    Load default Xenium cell boundaries.

    Supports both Xenium Ranger output directories and SpatialData zarr directories.

    Args:
        xenium_dir: Path to Xenium output directory or SpatialData zarr directory

    Returns:
        GeoDataFrame with default cell polygons
    """
    input_format = detect_input_format(xenium_dir)

    if input_format == InputFormat.UNKNOWN:
        logger.warning(
            "Could not detect input format for %s. "
            "Expected either Xenium Ranger output or SpatialData zarr directory.",
            xenium_dir,
        )
        return gpd.GeoDataFrame()

    if not has_cell_boundaries(xenium_dir, input_format):
        logger.warning("No cell boundaries found in %s", xenium_dir)
        return gpd.GeoDataFrame()

    logger.info(
        "Loading default Xenium boundaries (%s format)...",
        input_format.value,
    )
    gdf_default = load_cell_boundaries(xenium_dir, input_format)
    gdf_default = gdf_default.reset_index(names="cell_id")
    gdf_default["segmentation"] = "Default"
    gdf_default["boundary_method"] = "xenium_default"
    logger.info("  Default: %d cell polygons", len(gdf_default))

    return gdf_default


def _render_patch(
    gdf_default: gpd.GeoDataFrame,
    gdf_ebbf: gpd.GeoDataFrame,
    patch_bounds: tuple,
    output_prefix: str,
    patch_idx: int,
    dpi: int = 150,
):
    """
    Render a single patch comparing default and EBBF boundaries.

    Args:
        gdf_default: GeoDataFrame with default cell polygons
        gdf_ebbf: GeoDataFrame with EBBF cell polygons
        patch_bounds: Tuple of (xmin, ymin, xmax, ymax)
        output_prefix: Output file prefix
        patch_idx: Patch index for filename
        dpi: Output DPI
    """
    xmin, ymin, xmax, ymax = patch_bounds

    # Filter to geometries intersecting this patch
    patch_box = Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])

    gdf_default_patch = gdf_default[gdf_default.intersects(patch_box)]
    gdf_ebbf_patch = gdf_ebbf[gdf_ebbf.intersects(patch_box)]

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    for ax in axes:
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.invert_yaxis()
        ax.set_aspect("equal")

    # Default boundaries
    if len(gdf_default_patch) > 0:
        gdf_default_patch.plot(
            ax=axes[0], edgecolor="#1f77b4", facecolor="none", linewidth=0.3, alpha=0.8
        )
    axes[0].set_title(f"Default Segmentation (n={len(gdf_default_patch):,})")

    # EBBF boundaries
    if len(gdf_ebbf_patch) > 0:
        gdf_ebbf_patch.plot(
            ax=axes[1], edgecolor="#ff7f0e", facecolor="none", linewidth=0.3, alpha=0.8
        )
    axes[1].set_title(f"EBBF Boundaries (n={len(gdf_ebbf_patch):,})")

    # Overlay
    if len(gdf_default_patch) > 0:
        gdf_default_patch.plot(
            ax=axes[2], edgecolor="#1f77b4", facecolor="none", linewidth=0.3, alpha=0.6
        )
    if len(gdf_ebbf_patch) > 0:
        gdf_ebbf_patch.plot(
            ax=axes[2], edgecolor="#ff7f0e", facecolor="none", linewidth=0.3, alpha=0.6
        )
    axes[2].set_title("Overlay")
    axes[2].legend(["Default", "EBBF"], loc="upper right", fontsize=8)

    plt.tight_layout()
    output_path = f"{output_prefix}_patch_{patch_idx:03d}.pdf"
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved %s", output_path)


MAX_PATCHES = 10


def combine_with_default(
    gdf_ebbf: gpd.GeoDataFrame,
    xenium_dir: str | None,
) -> gpd.GeoDataFrame:
    """
    Combine prebuilt EBBF boundaries with default Xenium boundaries loaded from `xenium_dir`.

    The `segmentation` column distinguishes rows ("EBBF" vs "Default").
    """
    if xenium_dir is not None:
        logger.info("Loading default Xenium boundaries from %s...", xenium_dir)
        gdf_default = load_default_boundaries(xenium_dir)
        logger.info("Default boundaries loaded: %d polygons", len(gdf_default))
    else:
        gdf_default = gpd.GeoDataFrame()

    if len(gdf_default) > 0 and len(gdf_ebbf) > 0:
        logger.info("Combining EBBF + default boundaries...")
        gdf_combined = pd.concat([gdf_default, gdf_ebbf], ignore_index=True)
    elif len(gdf_ebbf) > 0:
        gdf_combined = gdf_ebbf
    elif len(gdf_default) > 0:
        gdf_combined = gdf_default
    else:
        return gpd.GeoDataFrame()
    return gpd.GeoDataFrame(gdf_combined, geometry="geometry")


def visualize_boundaries(
    output_dir: str,
    ef_tx_fname: str | None = None,
    original_tx_fname: str | None = None,
    xenium_dir: str | None = None,
    ebbf_boundaries: gpd.GeoDataFrame | str | None = None,
    patch_size: float = 500.0,
    dpi: int = 150,
):
    """
    Create boundary comparison visualizations.

    Generates separate PDF files for:
    - Full tissue overview: up to MAX_PATCHES randomly-sampled populated tiles
    - Zoomed regions at the center

    Either pass a pre-built `ebbf_boundaries` (GeoDataFrame or path to a
    cell_boundaries_ebbf.parquet), or pass the raw inputs to build one. Default
    Xenium boundaries are loaded here from `xenium_dir` (if provided) and
    combined in-memory just for visualization.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_prefix = os.path.join(output_dir, "boundaries")

    if ebbf_boundaries is None:
        if ef_tx_fname is None or original_tx_fname is None:
            raise ValueError(
                "visualize_boundaries needs either ebbf_boundaries or "
                "(ef_tx_fname, original_tx_fname)"
            )
        logger.info("Building EBBF boundaries from transcripts for visualization...")
        gdf_ebbf_only = build_ebbf_boundaries(ef_tx_fname, original_tx_fname)
    elif isinstance(ebbf_boundaries, str):
        logger.info("Loading prebuilt EBBF boundaries from %s...", ebbf_boundaries)
        gdf_ebbf_only = gpd.read_parquet(ebbf_boundaries)
    else:
        gdf_ebbf_only = ebbf_boundaries

    gdf_combined = combine_with_default(gdf_ebbf_only, xenium_dir)

    if len(gdf_combined) == 0:
        logger.warning("No boundaries to visualize")
        return

    if "segmentation" in gdf_combined.columns:
        gdf_default = gdf_combined[gdf_combined["segmentation"] == "Default"]
        gdf_ebbf = gdf_combined[gdf_combined["segmentation"] == "EBBF"]
    else:
        gdf_default = gpd.GeoDataFrame()
        gdf_ebbf = gdf_combined

    xmin, ymin, xmax, ymax = gdf_combined.total_bounds
    logger.info("Rendering boundary comparison visualizations...")
    logger.info("  Total bounds: (%.1f, %.1f) to (%.1f, %.1f)", xmin, ymin, xmax, ymax)

    # Render up to MAX_PATCHES randomly-sampled populated patches across the tissue
    logger.info("Rendering up to %d sampled tissue patches...", MAX_PATCHES)
    n_patches_x = int(np.ceil((xmax - xmin) / patch_size))
    n_patches_y = int(np.ceil((ymax - ymin) / patch_size))

    grid = [(i, j) for i in range(n_patches_x) for j in range(n_patches_y)]
    rng = np.random.default_rng(0)
    rng.shuffle(grid)

    sindex_ebbf = gdf_ebbf.sindex if len(gdf_ebbf) > 0 else None
    sindex_default = gdf_default.sindex if len(gdf_default) > 0 else None

    rendered = 0
    for i, j in grid:
        if rendered >= MAX_PATCHES:
            break
        px_min = xmin + i * patch_size
        py_min = ymin + j * patch_size
        px_max = min(px_min + patch_size, xmax)
        py_max = min(py_min + patch_size, ymax)
        bbox = (px_min, py_min, px_max, py_max)

        has_content = (
            sindex_ebbf is not None and len(list(sindex_ebbf.intersection(bbox))) > 0
        ) or (sindex_default is not None and len(list(sindex_default.intersection(bbox))) > 0)
        if not has_content:
            continue

        _render_patch(gdf_default, gdf_ebbf, bbox, output_prefix, rendered, dpi=dpi)
        rendered += 1

    # Render zoomed center regions
    logger.info("Rendering zoomed center regions...")
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    zoom_size = 200.0  # 200 micron zoom windows

    zoom_regions = [
        ("center", cx - zoom_size / 2, cy - zoom_size / 2, cx + zoom_size / 2, cy + zoom_size / 2),
        (
            "center_left",
            cx - zoom_size * 1.5,
            cy - zoom_size / 2,
            cx - zoom_size / 2,
            cy + zoom_size / 2,
        ),
        (
            "center_right",
            cx + zoom_size / 2,
            cy - zoom_size / 2,
            cx + zoom_size * 1.5,
            cy + zoom_size / 2,
        ),
        (
            "center_top",
            cx - zoom_size / 2,
            cy - zoom_size * 1.5,
            cx + zoom_size / 2,
            cy - zoom_size / 2,
        ),
        (
            "center_bottom",
            cx - zoom_size / 2,
            cy + zoom_size / 2,
            cx + zoom_size / 2,
            cy + zoom_size * 1.5,
        ),
    ]

    for name, rx0, ry0, rx1, ry1 in zoom_regions:
        fig, axes = plt.subplots(1, 3, figsize=(24, 8))
        for ax in axes:
            ax.set_xlim(rx0, rx1)
            ax.set_ylim(ry0, ry1)
            ax.invert_yaxis()
            ax.set_aspect("equal")

        # Filter to geometries in this region
        region_box = Polygon([(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)])
        gdf_default_region = gdf_default[gdf_default.intersects(region_box)]
        gdf_ebbf_region = gdf_ebbf[gdf_ebbf.intersects(region_box)]

        if len(gdf_default_region) > 0:
            gdf_default_region.plot(
                ax=axes[0], edgecolor="#1f77b4", facecolor="none", linewidth=0.5, alpha=0.8
            )
        axes[0].set_title(f"Default - {name}")

        if len(gdf_ebbf_region) > 0:
            gdf_ebbf_region.plot(
                ax=axes[1], edgecolor="#ff7f0e", facecolor="none", linewidth=0.5, alpha=0.8
            )
        axes[1].set_title(f"EBBF - {name}")

        if len(gdf_default_region) > 0:
            gdf_default_region.plot(
                ax=axes[2], edgecolor="#1f77b4", facecolor="none", linewidth=0.5, alpha=0.6
            )
        if len(gdf_ebbf_region) > 0:
            gdf_ebbf_region.plot(
                ax=axes[2], edgecolor="#ff7f0e", facecolor="none", linewidth=0.5, alpha=0.6
            )
        axes[2].set_title(f"Overlay - {name}")
        axes[2].legend(["Default", "EBBF"], loc="upper right", fontsize=8)

        plt.tight_layout()
        output_path = f"{output_prefix}_zoom_{name}.pdf"
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved %s", output_path)

    logger.info("Visualization complete!")
