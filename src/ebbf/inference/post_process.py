import concurrent.futures as cf
import logging
import multiprocessing as mp
import os
import shutil
import time
import uuid

import anndata
import numba
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree
from tqdm import tqdm

from ebbf.compat import get_num_cpus
from ebbf.data.st_dataset import STDataset
from ebbf.inference.infer import DEDUP_SORT_COLS

logger = logging.getLogger(__name__)

NOISE_COLS = ["is_noise", "tx_noise_prob_0", "tx_noise_prob_1"]


def _path_nbytes(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return total


def _path_nrows(path: str) -> int | None:
    try:
        return ds.dataset(path, format="parquet").count_rows()
    except Exception:
        return None


def _log_step(step_name: str, started_at: float, output_path: str, timings: dict | None = None):
    elapsed = time.perf_counter() - started_at
    if timings is not None:
        timings[step_name] = elapsed
    nbytes = _path_nbytes(output_path)
    nrows = _path_nrows(output_path)
    logger.info(
        "%s complete in %.2fs | rows=%s | size=%.2f GB | path=%s",
        step_name,
        elapsed,
        (str(nrows) if nrows is not None else "NA"),
        nbytes / (1024**3),
        output_path,
    )


def remove(path):
    """param <path> could either be relative or absolute."""
    if os.path.isfile(path) or os.path.islink(path):
        os.remove(path)  # remove the file
    elif os.path.isdir(path):
        shutil.rmtree(path)  # remove dir and all contains
    else:
        raise ValueError(f"file {path} is not a file or dir.")


_CLUSTER_EPSILON = None
_CLUSTER_OUTPUT_PATH = None
_CLUSTER_INPUT_PATH = None


def _init_cluster_worker(epsilon: float, output_path: str, input_path: str):
    global _CLUSTER_EPSILON, _CLUSTER_OUTPUT_PATH, _CLUSTER_INPUT_PATH
    _CLUSTER_EPSILON = epsilon
    _CLUSTER_OUTPUT_PATH = output_path
    _CLUSTER_INPUT_PATH = input_path


@numba.njit(cache=False, nogil=True)
def _find_root(parent: np.ndarray, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@numba.njit(cache=False, nogil=True)
def _link_cells(
    x: np.ndarray, y: np.ndarray, start: np.ndarray, nbr: np.ndarray, eps2: float
) -> np.ndarray:
    """Union-find over grid cells. Points are sorted by cell; cell ``a`` holds points
    ``start[a]:start[a + 1]`` and ``nbr[a]`` lists its occupied neighbor cells (-1 if empty).
    Two cells are joined if any cross pair is within ``sqrt(eps2)``. Cell pairs already in
    one component are skipped, and the pair scan stops at the first hit."""
    n_cells = start.shape[0] - 1
    parent = np.arange(n_cells)
    for a in range(n_cells):
        for k in range(nbr.shape[1]):
            b = nbr[a, k]
            if b < 0:
                continue
            ra = _find_root(parent, a)
            rb = _find_root(parent, b)
            if ra == rb:
                continue
            hit = False
            for i in range(start[a], start[a + 1]):
                xi = x[i]
                yi = y[i]
                for j in range(start[b], start[b + 1]):
                    dx = xi - x[j]
                    dy = yi - y[j]
                    if dx * dx + dy * dy <= eps2:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                parent[ra] = rb
    for a in range(n_cells):
        parent[a] = _find_root(parent, a)
    return parent


## Half of the 5x5 cell neighborhood (each unordered cell pair is checked once)
_NEIGHBOR_OFFSETS = np.array(
    [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if (dx, dy) > (0, 0)], dtype=np.int64
)


def _single_linkage(xy: np.ndarray, epsilon: float) -> np.ndarray:
    """Connected components of the epsilon-neighborhood graph (single-linkage clusters).

    Points are put in square cells of side ``epsilon / sqrt(2)``, so all points in a cell
    are within ``epsilon`` of each other and each cell is connected. Neighboring cells (up
    to 2 cells away) are joined when any cross pair is within ``epsilon``. This gives the
    same clusters as listing every pair within ``epsilon`` (KDTree.query_pairs), but its
    cost grows with the number of points, not pairs: after the flow, transcripts pile up
    at cell centers and a WTA slide has ~1,500 pairs per transcript.
    """
    n = xy.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    side = epsilon / np.sqrt(2.0) * (1 - 1e-6)  # margin for rounding in the cell index
    lo = xy.min(axis=0)
    cx = np.floor((xy[:, 0] - lo[0]) / side).astype(np.int64) + 2
    cy = np.floor((xy[:, 1] - lo[1]) / side).astype(np.int64) + 2
    width = int(cy.max()) + 3
    key = cx * width + cy

    order = np.argsort(key, kind="stable")
    cell_keys, start = np.unique(key[order], return_index=True)
    start = np.append(start, n).astype(np.int64)

    nbr_keys = cell_keys[:, None] + (_NEIGHBOR_OFFSETS[:, 0] * width + _NEIGHBOR_OFFSETS[:, 1])
    pos = np.minimum(np.searchsorted(cell_keys, nbr_keys), cell_keys.shape[0] - 1)
    nbr = np.where(cell_keys[pos] == nbr_keys, pos, -1).astype(np.int64)

    root = _link_cells(
        np.ascontiguousarray(xy[order, 0], dtype=np.float64),
        np.ascontiguousarray(xy[order, 1], dtype=np.float64),
        start,
        nbr,
        float(epsilon) ** 2,
    )
    _, cell_label = np.unique(root, return_inverse=True)
    cluster_id = np.empty(n, dtype=np.int64)
    cluster_id[order] = np.repeat(cell_label, np.diff(start))
    return cluster_id


def _cluster_fragment(fragment_path: str) -> str:
    # Each file may contain multiple super_grid_labels -- cluster each label separately
    df = pl.read_parquet(fragment_path)
    results = []
    for group_df in df.partition_by("super_grid_label", maintain_order=False):
        xy = group_df.select(["x", "y"]).to_numpy().astype(np.float64)
        cluster_ids = _single_linkage(xy, _CLUSTER_EPSILON)
        results.append(group_df.with_columns(pl.Series("cluster_id", cluster_ids, dtype=pl.Int64)))

    out_fname = os.path.join(
        _CLUSTER_OUTPUT_PATH, os.path.relpath(fragment_path, _CLUSTER_INPUT_PATH)
    )
    os.makedirs(os.path.dirname(out_fname), exist_ok=True)
    pl.concat(results).write_parquet(out_fname)
    return out_fname


###############
### STEP 1 ###
##############

## Inference shards hold every copy of a transcript (one per overlapping patch / subset).
## Deduplicating means sorting them, which polars cannot stream, so the whole table is
## materialized (3-4x its size with the sort permutation and gathered columns). Copies of a
## transcript share a tx_idx, so large inputs are first split into buckets by tx_idx and each
## bucket is deduplicated on its own; the kept rows are identical, peak memory is ~1/n.
DEDUP_ROWS_PER_BUCKET = 50_000_000
DEDUP_MAX_BUCKETS = 256  # bucket files are open for writing at the same time


def _dedup_transcripts(ldf: pl.LazyFrame) -> pl.LazyFrame:
    """Keep the copy of each transcript from the patch whose center it is closest to,
    with the same tie-breaking as inference."""
    return ldf.sort(DEDUP_SORT_COLS).unique(subset="tx_idx", keep="first").drop(DEDUP_SORT_COLS[1:])


def _remap_tx_columns(ldf: pl.LazyFrame, idx2genes: dict) -> pl.LazyFrame:
    ## Rename to be consistent with everything else
    ldf = ldf.rename({"tx_idx": "transcript_id", "tx_x": "x", "tx_y": "y"})

    ## Gene names: shards from newer inference carry them directly, which does not
    ## depend on any panel's numbering. Older shards only have indices into this
    ## slide's gene panel.
    if "feature_name" in ldf.collect_schema().names():
        ldf = ldf.with_columns(pl.col("feature_name").cast(pl.String))
    else:
        ldf = ldf.with_columns(
            pl.col("tx_gene_idx").replace_strict(idx2genes, default="None").alias("feature_name")
        )

    ## Noise call from the noise head at t=1
    return ldf.with_columns((pl.col("tx_noise_prob_1") > 0.5).alias("is_noise"))


def _split_by_tx_idx(
    dataset: ds.Dataset, columns: list[str], n_buckets: int, bucket_dir: str
) -> list[str]:
    """Stream the shards once, writing each row to bucket ``tx_idx % n_buckets``."""
    paths = [os.path.join(bucket_dir, f"bucket-{b:05d}.parquet") for b in range(n_buckets)]
    writers: dict[int, pq.ParquetWriter] = {}
    try:
        for batch in dataset.to_batches(columns=columns, batch_size=1 << 20):
            if batch.num_rows == 0:
                continue
            bucket = np.mod(batch.column("tx_idx").to_numpy(zero_copy_only=False), n_buckets)
            order = np.argsort(bucket, kind="stable")
            bounds = np.concatenate(([0], np.cumsum(np.bincount(bucket, minlength=n_buckets))))
            batch = batch.take(order)
            for b in np.flatnonzero(np.diff(bounds)):
                part = batch.slice(bounds[b], bounds[b + 1] - bounds[b])
                if b not in writers:
                    writers[b] = pq.ParquetWriter(paths[b], batch.schema)
                writers[b].write_batch(part)
    finally:
        for w in writers.values():
            w.close()
    return [paths[b] for b in sorted(writers)]


def filter_unique_and_remap_tx(
    input_path: str | list[str],
    output_path: str,
    idx2genes: dict,
    rows_per_bucket: int = DEDUP_ROWS_PER_BUCKET,
):
    logger.info("filter_unique_and_remap_tx: deduplicating transcripts and remapping gene indices")

    dataset = ds.dataset(input_path, format="parquet")
    ## Initial positions are not needed downstream; never read them
    columns = [c for c in dataset.schema.names if c not in ("tx_initial_x", "tx_initial_y")]
    n_rows = dataset.count_rows()
    n_buckets = min(DEDUP_MAX_BUCKETS, max(1, -(-n_rows // max(1, rows_per_bucket))))

    if n_buckets == 1:
        ldf = pl.scan_parquet(input_path).select(columns)
        _remap_tx_columns(_dedup_transcripts(ldf), idx2genes).sink_parquet(output_path)
        logger.info("filter_unique_and_remap_tx: done → %s", output_path)
        return "Success!"

    logger.info(
        "filter_unique_and_remap_tx: %d rows, deduplicating in %d tx_idx buckets",
        n_rows,
        n_buckets,
    )
    bucket_dir = os.path.join(
        os.path.dirname(os.path.abspath(output_path)), "dedup-buckets-" + uuid.uuid4().hex
    )
    os.makedirs(bucket_dir)
    writer = None
    try:
        bucket_paths = _split_by_tx_idx(dataset, columns, n_buckets, bucket_dir)
        for path in tqdm(bucket_paths, desc="dedup buckets"):
            table = (
                _remap_tx_columns(_dedup_transcripts(pl.scan_parquet(path)), idx2genes)
                .collect()
                .to_arrow()
            )
            os.remove(path)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema, compression="zstd")
            writer.write_table(table)
            del table
    finally:
        if writer is not None:
            writer.close()
        shutil.rmtree(bucket_dir, ignore_errors=True)

    logger.info("filter_unique_and_remap_tx: done → %s", output_path)
    return "Success!"


###############
###############


###############
### STEP 2 ###
##############
def group_labels_min_size(x, s):
    """
    Assign group labels so each group of x accumulates at least s total
    before starting the next group. Order is preserved.

    Returns an array of shape (n,) of integer group labels.
    """
    n = len(x)
    labels = np.empty(n, dtype=int)

    g = 0  # current group label
    running = 0  # running group sum

    for i, v in enumerate(x):
        labels[i] = g
        running += v
        if running >= s:
            g += 1
            running = 0

    return labels


def _add_grid_columns(df: pl.DataFrame, box_width: float, offset: float) -> pl.DataFrame:
    """Add grid_x, grid_y, and grid_name columns to a DataFrame."""
    return df.with_columns(
        ((pl.col("x") / box_width) + offset).floor().cast(pl.Int32).alias("grid_x"),
        ((pl.col("y") / box_width) + offset).floor().cast(pl.Int32).alias("grid_y"),
    ).with_columns(
        (pl.col("grid_x").cast(pl.String) + "_" + pl.col("grid_y").cast(pl.String)).alias(
            "grid_name"
        )
    )


def double_grid_and_group(
    input_path: str,
    output_path: str,
    cluster_distance: float,
    box_width: float | None = 50.0,
    min_size: int | None = 25_000,
    batch_size: int = 50_000_000,
    n_file_groups: int = 10_000,
):
    """Stream ``input_path`` in large batches and write hive-partitioned output.

    Instead of one file per ``super_grid_label`` partition (~14k files), partitions
    are packed into ``n_file_groups`` files per grid version (200 files total).
    Step 3 (``grid_level_cluster``) splits each file by ``super_grid_label`` in
    memory before running DBSCAN, so correctness is unchanged.

    ``batch_size`` controls peak memory per batch and, critically, the total number
    of write calls: larger batches → fewer write calls → faster on HPC shared
    filesystems where per-write metadata overhead dominates.  The default of 50 M
    rows uses ~4–6 GB RAM per batch and reduces write calls ~10× versus 5 M rows.
    Each batch is converted to Arrow once, then partitioned via zero-copy slicing
    rather than 100 separate Polars ``to_arrow()`` calls.
    """
    ## Ensure box_width is large enough
    box_width = max(box_width, 2 * cluster_distance)
    os.makedirs(output_path, exist_ok=True)

    for grid_version, offset in tqdm([(0, 0.0), (1, 0.5)], desc="double_grid_and_group"):
        ## Phase 1: compute grid_name -> super_grid_label mapping (small aggregation)
        logger.info(
            "double_grid_and_group: grid_version=%d phase 1 – computing partition sizes",
            grid_version,
        )
        ldf = pl.scan_parquet(input_path)

        counts = (
            _add_grid_columns(ldf, box_width, offset)
            .group_by("grid_name")
            .len()
            .collect(engine="streaming")
            .sort(by="len")
        )
        logger.info(
            "double_grid_and_group: grid_version=%d phase 1 – computing partition super groups",
            grid_version,
        )
        labels = group_labels_min_size(counts["len"].to_numpy(), min_size)
        mapping_df = pl.DataFrame(
            {
                "grid_name": counts["grid_name"].to_list(),
                "super_grid_label": labels,
            }
        )
        n_partitions = int(mapping_df["super_grid_label"].max()) + 1
        n_groups = min(n_file_groups, n_partitions)
        mapping_df = mapping_df.with_columns(
            (pl.col("super_grid_label") % n_groups).cast(pl.Int32).alias("file_group")
        )
        logger.info(
            "double_grid_and_group: grid_version=%d – %d partitions packed into %d files",
            grid_version,
            n_partitions,
            n_groups,
        )

        ## Phase 2: stream in large batches; one Arrow conversion + zero-copy slices
        ## per batch so write calls = n_batches × n_groups instead of the
        ## n_batches × n_groups × (to_arrow overhead) of the naive approach.
        logger.info(
            "double_grid_and_group: grid_version=%d phase 2 – streaming with batch_size=%d",
            grid_version,
            batch_size,
        )
        writers: dict[int, pq.ParquetWriter] = {}
        parquet_file = pq.ParquetFile(input_path)
        try:
            for record_batch in parquet_file.iter_batches(batch_size=batch_size):
                batch = (
                    pl.from_arrow(record_batch)
                    .pipe(lambda df: _add_grid_columns(df, box_width, offset))
                    .join(mapping_df, on="grid_name", how="left")
                    .with_columns(pl.lit(grid_version).cast(pl.Int32).alias("grid_version"))
                    .sort("file_group")  # contiguous runs → O(1) Arrow slices below
                )
                table = batch.to_arrow()  # one conversion for the whole batch
                fg_col = batch["file_group"].to_numpy()

                # Identify contiguous runs of each file_group value
                boundaries = np.where(np.diff(fg_col))[0] + 1
                starts = np.concatenate([[0], boundaries])
                ends = np.concatenate([boundaries, [len(batch)]])

                for start, end in zip(starts, ends):
                    fg = int(fg_col[start])
                    final_part_dir = os.path.join(
                        output_path, f"grid_version={grid_version}", f"file_group={fg}"
                    )
                    os.makedirs(final_part_dir, exist_ok=True)
                    final_path = os.path.join(final_part_dir, "data.parquet")
                    slice_table = table.slice(start, end - start)  # zero-copy
                    writer = writers.get(fg)
                    if writer is None:
                        writer = pq.ParquetWriter(final_path, slice_table.schema)
                        writers[fg] = writer
                    writer.write_table(slice_table)
        finally:
            for writer in writers.values():
                writer.close()

        logger.info("double_grid_and_group: grid_version=%d done", grid_version)

    return "Success!"


###############
###############


###############
### STEP 3 ###
##############


def grid_level_cluster(input_path: str, output_path: str, epsilon: float, n_workers: int):
    """Single-linkage clustering (grid cells + union-find) per super_grid_label."""
    source_dataset = ds.dataset(input_path, format="parquet")
    fragment_paths = [f.path for f in source_dataset.get_fragments()]

    ## spawn avoids fork-after-polars/KDTree deadlocks
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_cluster_worker,
        initargs=(epsilon, output_path, input_path),
    ) as executor:
        futures = [executor.submit(_cluster_fragment, p) for p in fragment_paths]
        with tqdm(total=len(futures)) as pbar:
            for fut in cf.as_completed(futures):
                fut.result()  # re-raises worker exceptions in the main process
                pbar.update(1)

    return "Success!"


###############
###############


###############
### STEP 4 ###
##############

# Cluster key packing: encode (super_grid_label, grid_version, cluster_id) into one Int64.
#
# Bit layout (63 bits, fits in signed Int64):
#   bits [62:32]  super_grid_label  31 bits  max 2,147,483,647
#   bit  [31]     grid_version       1 bit   0 or 1
#   bits [30: 0]  cluster_id        31 bits  max 2,147,483,647
_CK_SGL_SHIFT = 32  # super_grid_label occupies bits 62..32
_CK_GV_SHIFT = 31  # grid_version occupies bit 31
_CK_MASK_31 = (1 << 31) - 1  # low-31-bit mask for cluster_id


def ck_encode() -> pl.Expr:
    """Encode columns (super_grid_label, grid_version, cluster_id) → packed Int64 '_ck'."""
    return (
        (pl.col("super_grid_label").cast(pl.Int64) * (1 << _CK_SGL_SHIFT))
        | (pl.col("grid_version").cast(pl.Int64) * (1 << _CK_GV_SHIFT))
        | pl.col("cluster_id").cast(pl.Int64)
    ).alias("_ck")


def ck_decode_super_grid_label(expr: pl.Expr = pl.col("_ck")) -> pl.Expr:
    """Recover super_grid_label from a packed cluster-key expression."""
    return (expr // (1 << _CK_SGL_SHIFT)).alias("super_grid_label")


def ck_decode_grid_version(expr: pl.Expr = pl.col("_ck")) -> pl.Expr:
    """Recover grid_version (0 or 1) from a packed cluster-key expression."""
    return ((expr // (1 << _CK_GV_SHIFT)) & 1).alias("grid_version")


def ck_decode_cluster_id(expr: pl.Expr = pl.col("_ck")) -> pl.Expr:
    """Recover cluster_id from a packed cluster-key expression."""
    return (expr & _CK_MASK_31).alias("cluster_id")


def _ordered_map(fn, items: list, n_threads: int):
    """``map(fn, items)`` on a thread pool, in order, with at most ``2 * n_threads`` results
    pending at once (``Executor.map`` submits everything up front and holds every result)."""
    window = 2 * n_threads
    with cf.ThreadPoolExecutor(max_workers=n_threads) as executor:
        pending = [executor.submit(fn, x) for x in items[:window]]
        for i in range(len(items)):
            result = pending[i].result()
            pending[i] = None
            if i + window < len(items):
                pending.append(executor.submit(fn, items[i + window]))
            yield result


def _local_cluster_index(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Number the (super_grid_label, grid_version, cluster_id) clusters of one step 3 file
    0..k-1. Returns each row's number and the k cluster keys (``_ck``)."""
    keys, local = np.unique(df.select(ck_encode())["_ck"].to_numpy(), return_inverse=True)
    return local.astype(np.int64, copy=False), keys


def _split_by_bucket(tx: np.ndarray, n_buckets: int) -> tuple[np.ndarray, np.ndarray]:
    """Row order grouping ``tx`` by ``tx % n_buckets``, and each bucket's start in it."""
    bucket = tx % n_buckets
    order = np.argsort(bucket, kind="stable")
    starts = np.searchsorted(bucket[order], np.arange(n_buckets + 1))
    return order, starts


@numba.njit(cache=False, nogil=True)
def _find_all_roots(parent: np.ndarray) -> np.ndarray:
    for a in range(parent.shape[0]):
        parent[a] = _find_root(parent, a)
    return parent


@numba.njit(cache=False, nogil=True)
def _union_within_groups(parent: np.ndarray, group: np.ndarray, node: np.ndarray):
    """Union every ``node`` that shares a ``group`` (rows sorted by group)."""
    for i in range(1, group.shape[0]):
        if group[i] == group[i - 1]:
            ra = _find_root(parent, node[i - 1])
            rb = _find_root(parent, node[i])
            if ra != rb:
                parent[ra] = rb


def _grid_files(input_path: str, grid_version: int) -> list[str]:
    root = os.path.join(input_path, f"grid_version={grid_version}")
    return sorted(
        os.path.join(dirpath, f)
        for dirpath, _, files in os.walk(root)
        for f in files
        if f.endswith(".parquet")
    )


CC_COLS = ["transcript_id", "super_grid_label", "grid_version", "cluster_id"]
CC_ROWS_PER_BUCKET = 50_000_000


def grid_connected_components(input_path: str, output_path: str, n_threads: int = 8):
    """Join the step 3 clusters of the two grid versions into ``ef_cluster_id``.

    Every transcript is in one cluster of each grid version. Grid-0 clusters that share
    a grid-1 cluster are joined (union-find), and ``ef_cluster_id`` numbers the resulting
    components. Output: the grid-0 rows with ``_ck`` and ``ef_cluster_id``.

    Memory is about 12 bytes per grid-0 transcript, for each transcript's grid-0 cluster.
    These are kept in ``transcript_id % n_buckets`` buckets, each sorted by transcript id,
    so sorting never copies the whole table. Grid 1 is then streamed file by file: a
    grid-1 cluster lies in one file, so the grid-0 clusters it touches are joined as soon
    as its file is read.
    """
    paths0 = _grid_files(input_path, 0)
    paths1 = _grid_files(input_path, 1)
    n_rows0 = ds.dataset(paths0, format="parquet").count_rows() if paths0 else 0
    n_buckets = max(1, -(-n_rows0 // CC_ROWS_PER_BUCKET))
    logger.info(
        "grid_connected_components: %d + %d files, %d grid-0 transcripts in %d buckets",
        len(paths0),
        len(paths1),
        n_rows0,
        n_buckets,
    )

    ## Grid 0: each transcript's cluster number, numbered across files in path order
    def read0(path):
        df = pl.read_parquet(path, columns=CC_COLS)
        local, keys = _local_cluster_index(df)
        tx = df["transcript_id"].to_numpy()
        order, starts = _split_by_bucket(tx, n_buckets)
        return tx[order], local[order], starts, keys

    parts_tx = [[] for _ in range(n_buckets)]
    parts_cl = [[] for _ in range(n_buckets)]
    cluster_keys, n0 = [], 0
    for tx, local, starts, keys in _ordered_map(read0, paths0, n_threads):
        for b in range(n_buckets):
            parts_tx[b].append(tx[starts[b] : starts[b + 1]])
            parts_cl[b].append((local[starts[b] : starts[b + 1]] + n0).astype(np.int32))
        cluster_keys.append(keys)
        n0 += keys.shape[0]
    cluster_keys = np.concatenate(cluster_keys) if cluster_keys else np.zeros(0, np.int64)

    bucket_tx, bucket_cl = [], []
    for b in range(n_buckets):
        tx = np.concatenate(parts_tx[b]) if parts_tx[b] else np.zeros(0, np.int64)
        cl = np.concatenate(parts_cl[b]) if parts_cl[b] else np.zeros(0, np.int32)
        parts_tx[b] = parts_cl[b] = None
        order = np.argsort(tx)
        tx, cl = tx[order], cl[order]
        if tx.size and np.any(tx[1:] == tx[:-1]):
            raise ValueError("grid_connected_components: a transcript_id appears twice in grid 0")
        bucket_tx.append(tx)
        bucket_cl.append(cl)
    logger.info("grid_connected_components: %d grid-0 clusters", n0)

    ## Grid 1: join the grid-0 clusters of each grid-1 cluster
    def read1(path):
        df = pl.read_parquet(path, columns=CC_COLS)
        local, keys = _local_cluster_index(df)
        tx = df["transcript_id"].to_numpy()
        order, starts = _split_by_bucket(tx, n_buckets)
        tx, local = tx[order], local[order]
        cl0 = np.full(tx.shape[0], -1, dtype=np.int64)
        for b in range(n_buckets):
            q = tx[starts[b] : starts[b + 1]]
            if q.size == 0 or bucket_tx[b].size == 0:
                continue
            pos = np.minimum(np.searchsorted(bucket_tx[b], q), bucket_tx[b].size - 1)
            hit = bucket_tx[b][pos] == q
            cl0[starts[b] : starts[b + 1]][hit] = bucket_cl[b][pos[hit]]
        found = cl0 >= 0
        ## unique (grid-1 cluster, grid-0 cluster) pairs, sorted by grid-1 cluster
        pairs = np.unique(local[found] * max(n0, 1) + cl0[found])
        return pairs // max(n0, 1), pairs % max(n0, 1), keys.shape[0], int(found.sum())

    parent = np.arange(n0)
    n1 = n_matched = n_pairs = 0
    for group, node, k, matched in _ordered_map(read1, paths1, n_threads):
        _union_within_groups(parent, group, node)
        n1 += k
        n_matched += matched
        n_pairs += group.shape[0]
    bucket_tx.clear()
    bucket_cl.clear()
    root = _find_all_roots(parent)
    _, ef_cluster_id = np.unique(root, return_inverse=True)
    logger.info(
        "grid_connected_components: %d grid-1 clusters, %d transcripts in both grids, "
        "%d cluster pairs -> %d connected components",
        n1,
        n_matched,
        n_pairs,
        int(ef_cluster_id.max()) + 1 if n0 else 0,
    )

    ## Output: grid-0 rows with their component
    logger.info("grid_connected_components: writing output → %s", output_path)
    mapping = pl.DataFrame(
        {
            "_ck": pl.Series(cluster_keys, dtype=pl.Int64),
            "ef_cluster_id": pl.Series(ef_cluster_id, dtype=pl.Int64),
        }
    )
    (
        pl.scan_parquet(paths0)
        .with_columns(ck_encode())
        .join(mapping.lazy(), on="_ck", how="left")
        .sink_parquet(output_path)
    )
    logger.info("grid_connected_components: done")
    return "Success!"


###############
###############


###############
### STEP 4 ###
##############


def compute_cluster_to_cell_mapping(
    cluster_id: np.ndarray,
    cluster_xy: np.ndarray,
    nuc_centroid: np.ndarray,
    nuc_ellipse_mat: np.ndarray,
    nuc_cell_id: np.ndarray,
) -> pl.DataFrame:
    """Assign each cluster to its nearest nucleus and compute distances.

    For each cluster center, finds the nearest nucleus centroid (Euclidean)
    and computes the Mahalanobis distance to that nucleus' ellipse. The
    ellipse is parameterized by ``nuc_ellipse_mat`` ``M``: ``M`` maps the
    unit circle to the ellipse, so the Mahalanobis metric uses
    ``Q = inv(M @ M.T)``.

    Returns a DataFrame with columns
    ``ef_cluster_id, cell_id, centroid_distance, mahalanobis_distance``.
    """
    tree = KDTree(nuc_centroid)
    centroid_distance, centroid_idx = tree.query(cluster_xy)
    centroid_cell_id = nuc_cell_id[centroid_idx]

    diff = cluster_xy - nuc_centroid[centroid_idx]
    Q = np.linalg.inv(np.matmul(nuc_ellipse_mat, np.swapaxes(nuc_ellipse_mat, -1, -2)))
    mahalanobis_distance = np.sqrt(np.einsum("...i,...ij,...j->...", diff, Q[centroid_idx], diff))

    return pl.DataFrame(
        {
            "ef_cluster_id": cluster_id,
            "cell_id": centroid_cell_id,
            "centroid_distance": centroid_distance,
            "mahalanobis_distance": mahalanobis_distance,
        }
    )


def map_clusters_to_cells(
    input_path: str,
    nuc_centroid: np.ndarray,
    nuc_ellipse_mat: np.ndarray,
    nuc_cell_id: np.ndarray,
    worker_id: int | None = None,
    worker_n: int | None = None,
) -> pl.LazyFrame:
    """Map clustered transcripts to nucleus cell IDs.

    Returns a LazyFrame keyed by transcript with cell assignments and
    distance columns. The caller chooses how to materialize the result
    (e.g. ``.sink_parquet(path)`` or ``.collect()``).
    """
    df = pl.scan_parquet(input_path)

    cluster_df = (
        df.group_by(["ef_cluster_id"])
        .agg(pl.col("x").mean(), pl.col("y").mean())
        .collect(engine="streaming")
    )
    cluster_id = cluster_df["ef_cluster_id"].to_numpy()
    cluster_xy = cluster_df.select(["x", "y"]).to_numpy()

    mapping_df = compute_cluster_to_cell_mapping(
        cluster_id=cluster_id,
        cluster_xy=cluster_xy,
        nuc_centroid=nuc_centroid,
        nuc_ellipse_mat=nuc_ellipse_mat,
        nuc_cell_id=nuc_cell_id,
    )

    if (worker_id is not None) and (worker_n is not None):
        mapping_df = mapping_df.filter((pl.col("ef_cluster_id") % worker_n) == worker_id)

    return df.join(mapping_df.lazy(), on="ef_cluster_id", how="inner").select(
        [
            "transcript_id",
            "feature_name",
            "cell_id",
            "x",
            "y",
            "centroid_distance",
            "mahalanobis_distance",
            "ef_cluster_id",
        ]
    )


def post_process_prepare(
    input_files: list[str],
    dataset: STDataset,
    cluster_distance: float,
    output_fname: str,
    noise_meta_fname: str | None = None,
    work_dir: str = ".",
    n_workers: int | None = None,
):
    """Run steps 1–4: dedup, grid, clustering, connected components.

    If ``noise_meta_fname`` is provided, noise transcripts are separated before
    clustering and their metadata (positions, is_noise, tx_noise_prob_*) is
    written there for ``post_process_merge`` to re-attach.
    """
    if n_workers is None:
        n_workers = get_num_cpus()
    os.makedirs(work_dir, exist_ok=True)
    idx2genes = {i: x for i, x in enumerate(dataset.genes)}
    timings: dict[str, float] = {}

    temp_path1 = os.path.join(work_dir, "temp1-" + uuid.uuid4().hex + ".parquet")
    temp_path2 = os.path.join(work_dir, "temp2-" + uuid.uuid4().hex)
    temp_path3 = os.path.join(work_dir, "temp3-" + uuid.uuid4().hex)

    logger.info("Step 1: deduplicating and remapping transcripts")
    step_start = time.perf_counter()
    filter_unique_and_remap_tx(input_path=input_files, output_path=temp_path1, idx2genes=idx2genes)
    _log_step("Step 1", step_start, temp_path1, timings)

    ## Save noise metadata and filter to non-noise before clustering.
    if noise_meta_fname is not None:
        _step1_df = pl.scan_parquet(temp_path1)
        _step1_df.select(["transcript_id", "feature_name", "x", "y", *NOISE_COLS]).sink_parquet(
            noise_meta_fname
        )
        logger.info("Noise metadata written → %s", noise_meta_fname)

        temp_path1b = os.path.join(work_dir, "temp1b-" + uuid.uuid4().hex + ".parquet")
        _step1_df.filter(~pl.col("is_noise")).drop(NOISE_COLS).sink_parquet(temp_path1b)
        remove(temp_path1)
        temp_path1 = temp_path1b

    logger.info("Step 2: building double grid (n_workers=%d)", n_workers)
    step_start = time.perf_counter()
    double_grid_and_group(
        input_path=temp_path1, output_path=temp_path2, cluster_distance=cluster_distance
    )
    _log_step("Step 2", step_start, temp_path2, timings)
    remove(temp_path1)

    logger.info("Step 3: clustering within grid sections (n_workers=%d)", n_workers)
    step_start = time.perf_counter()
    grid_level_cluster(
        input_path=temp_path2, output_path=temp_path3, epsilon=cluster_distance, n_workers=n_workers
    )
    _log_step("Step 3", step_start, temp_path3, timings)
    remove(temp_path2)

    logger.info("Step 4: linking clusters across grid versions")
    step_start = time.perf_counter()
    grid_connected_components(
        input_path=temp_path3, output_path=output_fname, n_threads=max(1, n_workers)
    )
    _log_step("Step 4", step_start, output_fname, timings)
    remove(temp_path3)

    logger.info("post_process_prepare complete. Step timing summary (seconds): %s", timings)
    return "Success!"


def post_process_merge(
    mapped_files: list[str],
    dataset: STDataset,
    original_tx_fname: str,
    output_fname: str = "ef.parquet",
    anndata_fname: str | None = "ef.h5ad",
    noise_meta_fname: str | None = None,
    work_dir: str = ".",
    cd_cutoff: float = 2.0,
    denovo_min_tx_pctile: float = 0.0,
    min_tx_count: int = 50,
):
    """Steps 6–7: attach original positions, classify clusters, write ef.h5ad and ef.parquet.

    ``ef.parquet`` gets an ``ef_cell_id`` column (the cell each transcript is assigned
    to; ``UNASSIGNED`` for noise transcripts). If ``noise_meta_fname`` is given, noise
    probabilities are joined back on and the noise transcripts are appended.
    """
    os.makedirs(work_dir, exist_ok=True)
    temp_path = os.path.join(work_dir, "temp-merge-" + uuid.uuid4().hex + ".parquet")
    calculate_tx_distances(pl.scan_parquet(mapped_files), original_tx_fname).sink_parquet(temp_path)

    cluster_info, tx_threshold = classify_clusters(
        ef_tx_fname=temp_path,
        nuc_cell_counts=dataset.nuc_cell_counts,
        cd_cutoff=cd_cutoff,
        denovo_min_tx_pctile=denovo_min_tx_pctile,
        min_tx_count=min_tx_count,
    )
    logger.info(
        "Cell categories: %s (de novo threshold: %.1f transcripts)",
        dict(cluster_info["cell_category"].value_counts().iter_rows()),
        tx_threshold,
    )

    if anndata_fname is not None:
        create_anndata(
            ef_tx_fname=temp_path,
            output_fname=anndata_fname,
            dataset=dataset,
            cluster_info=cluster_info,
            tx_threshold=tx_threshold,
            cd_cutoff=cd_cutoff,
            denovo_min_tx_pctile=denovo_min_tx_pctile,
            min_tx_count=min_tx_count,
        )

    ef_ldf = pl.scan_parquet(temp_path)
    if noise_meta_fname is not None:
        noise_meta = pl.scan_parquet(noise_meta_fname).with_columns(
            pl.col("transcript_id").cast(pl.UInt64)
        )
        ef_ldf = ef_ldf.join(
            noise_meta.select(["transcript_id", *NOISE_COLS]), on="transcript_id", how="left"
        )
        noise_rows = calculate_tx_distances(
            noise_meta.filter(pl.col("is_noise")), original_tx_fname
        )
        ef_ldf = pl.concat([ef_ldf, noise_rows], how="diagonal")

    cluster_to_cell = cluster_info.select(
        "ef_cluster_id", pl.col("unified_cell_id").alias("ef_cell_id")
    ).lazy()
    ef_ldf = ef_ldf.join(cluster_to_cell, on="ef_cluster_id", how="left").with_columns(
        pl.col("ef_cell_id").fill_null(pl.lit("UNASSIGNED"))
    )
    ef_ldf.sink_parquet(output_fname)
    remove(temp_path)
    return "Success!"


###############
###############


###############
### STEP 6 ###
##############


def calculate_tx_distances(ldf: pl.LazyFrame, original_tx_fname: str) -> pl.LazyFrame:
    """Attach original positions (x_initial, y_initial), overlaps_nucleus and the
    distance between flowed and original positions."""
    tx_df = (
        pl.scan_parquet(original_tx_fname)
        .select(["transcript_id", "x", "y", "overlaps_nucleus"])
        .rename({"x": "x_initial", "y": "y_initial"})
    )

    return (
        ldf.with_columns(pl.col("transcript_id").cast(pl.UInt64))
        .join(tx_df, on="transcript_id", how="inner")
        .with_columns(
            distance=(
                (pl.col("x") - pl.col("x_initial")).pow(2)
                + (pl.col("y") - pl.col("y_initial")).pow(2)
            ).sqrt()
        )
    )


###############
###############


###############
### STEP 7 ###
##############


def _create_anndata_from_lazyframe(
    ldf: pl.LazyFrame,
    cell_id2idx: dict,
    cell_id_col: str = "cell_id",
    gene_col: str = "feature_name",
):
    """Build an AnnData count matrix from a transcript LazyFrame.

    Args:
        ldf: LazyFrame with transcript-level data
        cell_id2idx: Mapping from cell identifiers to row indices
        cell_id_col: Column name for cell identifiers
        gene_col: Column name for gene/feature names
    """
    cell_ids = list(cell_id2idx.keys())
    sub_ldf = ldf.filter(pl.col(cell_id_col).is_in(cell_ids))

    X = sub_ldf.group_by([cell_id_col, gene_col]).len(name="count").collect().to_pandas()

    row_idx = X[cell_id_col].map(cell_id2idx).values
    row_mask = ~np.isnan(row_idx)

    genes = X[gene_col].unique()
    gene2idx = {x: i for i, x in enumerate(genes)}
    col_idx = X[gene_col].map(gene2idx).values
    col_mask = ~np.isnan(col_idx)

    ## Filter out the nans
    mask = row_mask & col_mask
    row_idx = row_idx[mask].astype(int)
    col_idx = col_idx[mask].astype(int)

    counts = X["count"].values[mask]
    n_genes = max(gene2idx.values()) + 1
    n_cells = max(cell_id2idx.values()) + 1

    mat = csr_matrix((counts, (row_idx, col_idx)), shape=(n_cells, n_genes))

    ## Genes
    idx2gene = {v: k for k, v in gene2idx.items()}
    var = pd.DataFrame(index=np.arange(n_genes))
    var["feature_name"] = var.index.map(idx2gene)
    var = var.set_index("feature_name")

    ## Cell ids
    idx2cell_id = {v: k for k, v in cell_id2idx.items()}
    obs = pd.DataFrame(index=np.arange(n_cells))
    obs["cell_id"] = obs.index.map(idx2cell_id)
    obs = obs.set_index("cell_id")

    ## Create anndata object
    adata = anndata.AnnData(X=mat, var=var, obs=obs)
    return adata


def classify_clusters(
    ef_tx_fname: str,
    nuc_cell_counts: np.ndarray,
    cd_cutoff: float = 2.0,
    denovo_min_tx_pctile: float = 0.0,
    min_tx_count: int = 50,
) -> tuple[pl.DataFrame, float]:
    """Classify each ef_cluster_id and give it a cell identifier.

    1. nucleus_anchored: mahalanobis_distance <= 1 and centroid_distance <= cd_cutoff.
       All such clusters of a nucleus merge into one cell named by the nucleus' cell_id.
    2. Every other cluster is its own cell, split by size against
       ``max(denovo_min_tx_pctile-th percentile of input-segmentation cell counts, min_tx_count)``:
       ``denovo_{ef_cluster_id}`` if n_tx >= threshold, else ``fragment_{ef_cluster_id}``.

    Returns per-cluster aggregates (n_tx and coordinate / displacement sums) and the threshold.
    """
    input_tx_nz = np.asarray(nuc_cell_counts)
    input_tx_nz = input_tx_nz[input_tx_nz > 0]
    pctile_value = (
        float(np.percentile(input_tx_nz, denovo_min_tx_pctile))
        if denovo_min_tx_pctile > 0 and input_tx_nz.size > 0
        else 0.0
    )
    tx_threshold = max(pctile_value, float(min_tx_count))

    anchored = (pl.col("mahalanobis_distance") <= 1) & (pl.col("centroid_distance") <= cd_cutoff)
    cluster_info = (
        pl.scan_parquet(ef_tx_fname)
        .group_by("ef_cluster_id")
        .agg(
            pl.col("cell_id").first(),
            pl.col("centroid_distance").first(),
            pl.col("mahalanobis_distance").first(),
            pl.len().alias("n_tx"),
            pl.col("x").sum().alias("x_sum"),
            pl.col("y").sum().alias("y_sum"),
            pl.col("x_initial").sum().alias("x_initial_sum"),
            pl.col("y_initial").sum().alias("y_initial_sum"),
            pl.col("distance").sum().alias("distance_sum"),
        )
        .with_columns(
            pl.when(anchored)
            .then(pl.lit("nucleus_anchored"))
            .when(pl.col("n_tx") >= tx_threshold)
            .then(pl.lit("denovo"))
            .otherwise(pl.lit("fragment"))
            .alias("cell_category")
        )
        .with_columns(
            pl.when(pl.col("cell_category") == "nucleus_anchored")
            .then(pl.col("cell_id").cast(pl.Utf8))
            .otherwise(pl.col("cell_category") + "_" + pl.col("ef_cluster_id").cast(pl.Utf8))
            .alias("unified_cell_id")
        )
        .collect(engine="streaming")
    )
    return cluster_info, tx_threshold


def create_anndata(
    ef_tx_fname: str,
    output_fname: str,
    dataset: STDataset,
    cluster_info: pl.DataFrame,
    tx_threshold: float,
    cd_cutoff: float = 2.0,
    denovo_min_tx_pctile: float = 0.0,
    min_tx_count: int = 50,
):
    """Create the cell x gene AnnData from the transcript assignment table.

    Cells are the ``unified_cell_id`` of ``classify_clusters``; every nucleus in the
    dataset gets a row (empty ones as nucleus_anchored with zero counts). Nothing is
    filtered: select on ``obs["cell_category"]`` after loading.

    obs: cell_category; parent_cell_id (the nucleus for nucleus_anchored cells);
    x_centroid / y_centroid (nucleus centroid for nucleus_anchored cells, mean flowed
    position otherwise); n_tx; mean_displacement; n_clusters; and, from the cell's
    largest cluster, ef_cluster_id, nearest_centroid_cell_id / _x / _y,
    centroid_distance and mahalanobis_distance.
    obsm: spatial (= x/y_centroid), prediffusion_centroid (mean original position).
    """
    nuc_id2xy = dict(zip(map(str, dataset.nuc_cell_id), np.asarray(dataset.nuc_xy)))

    ## Per-cell aggregates; debug fields come from each cell's largest cluster
    cells = (
        cluster_info.sort(["n_tx", "ef_cluster_id"], descending=[True, False])
        .group_by("unified_cell_id", maintain_order=True)
        .agg(
            pl.col("cell_category").first(),
            pl.col("ef_cluster_id").first(),
            pl.col("cell_id").first().cast(pl.Utf8).alias("nearest_centroid_cell_id"),
            pl.col("centroid_distance").first(),
            pl.col("mahalanobis_distance").first(),
            pl.len().alias("n_clusters"),
            pl.col("n_tx").sum().alias("_n_tx"),
            pl.col("x_sum").sum(),
            pl.col("y_sum").sum(),
            pl.col("x_initial_sum").sum(),
            pl.col("y_initial_sum").sum(),
            pl.col("distance_sum").sum(),
        )
        .with_columns(
            (pl.col(c + "_sum") / pl.col("_n_tx")).alias(c)
            for c in ["x", "y", "x_initial", "y_initial", "distance"]
        )
        .to_pandas()
        .set_index("unified_cell_id")
    )

    ## Every nucleus gets a row, including those that received no transcripts
    all_cell_ids = sorted(set(cells.index) | set(nuc_id2xy))
    cell_id2idx = {cid: i for i, cid in enumerate(all_cell_ids)}

    ## Build the count matrix
    annotated_ldf = pl.scan_parquet(ef_tx_fname).join(
        cluster_info.select(["ef_cluster_id", "unified_cell_id"]).lazy(),
        on="ef_cluster_id",
        how="inner",
    )
    adata = _create_anndata_from_lazyframe(
        annotated_ldf,
        cell_id2idx=cell_id2idx,
        cell_id_col="unified_cell_id",
        gene_col="feature_name",
    )

    obs = cells.reindex(adata.obs.index)
    is_empty_nucleus = obs["cell_category"].isna()
    obs.loc[is_empty_nucleus, "cell_category"] = "nucleus_anchored"
    is_anchored = (obs["cell_category"] == "nucleus_anchored").to_numpy()

    nuc_xy = np.array([nuc_id2xy.get(cid, (np.nan, np.nan)) for cid in obs.index], dtype=float)
    x_centroid = np.where(is_anchored, nuc_xy[:, 0], obs["x"].to_numpy(dtype=float))
    y_centroid = np.where(is_anchored, nuc_xy[:, 1], obs["y"].to_numpy(dtype=float))
    nearest_xy = np.array(
        [nuc_id2xy.get(cid, (np.nan, np.nan)) for cid in obs["nearest_centroid_cell_id"]],
        dtype=float,
    )

    adata.obs["cell_category"] = obs["cell_category"].to_numpy()
    adata.obs["parent_cell_id"] = np.where(is_anchored, obs.index.to_numpy(), None)
    adata.obs["x_centroid"] = x_centroid
    adata.obs["y_centroid"] = y_centroid
    adata.obs["n_tx"] = np.asarray(adata.X.sum(axis=1)).flatten().astype(int)
    adata.obs["mean_displacement"] = obs["distance"].to_numpy(dtype=float)
    adata.obs["n_clusters"] = obs["n_clusters"].fillna(0).to_numpy(dtype=int)
    adata.obs["ef_cluster_id"] = obs["ef_cluster_id"].to_numpy(dtype=float)
    adata.obs["nearest_centroid_cell_id"] = obs["nearest_centroid_cell_id"].to_numpy()
    adata.obs["nearest_centroid_x"] = nearest_xy[:, 0]
    adata.obs["nearest_centroid_y"] = nearest_xy[:, 1]
    adata.obs["centroid_distance"] = obs["centroid_distance"].to_numpy(dtype=float)
    adata.obs["mahalanobis_distance"] = obs["mahalanobis_distance"].to_numpy(dtype=float)

    adata.obsm["spatial"] = np.column_stack([x_centroid, y_centroid])
    adata.obsm["prediffusion_centroid"] = np.column_stack(
        [obs["x_initial"].to_numpy(dtype=float), obs["y_initial"].to_numpy(dtype=float)]
    )

    adata.uns["denovo_tx_threshold"] = float(tx_threshold)
    adata.uns["denovo_tx_pctile"] = float(denovo_min_tx_pctile)
    adata.uns["min_tx_count"] = int(min_tx_count)
    adata.uns["cd_cutoff"] = float(cd_cutoff)

    adata.write(output_fname, compression="lzf")
    logger.info("AnnData → %s (%d cells)", output_fname, adata.n_obs)
    return adata


###############
###############


def post_process(
    input_files: list[str],
    dataset: STDataset,
    cluster_distance: float,
    original_tx_fname: str,
    output_fname: str = "ef.parquet",
    anndata_fname: str | None = "ef.h5ad",
    work_dir: str = ".",
    n_workers: int | None = None,
    cd_cutoff: float = 2.0,
    denovo_min_tx_pctile: float = 0.0,
    min_tx_count: int = 50,
):
    """Full single-node pipeline: prepare (steps 1–4), map (step 5), merge (steps 6–7)."""
    os.makedirs(work_dir, exist_ok=True)
    tag = uuid.uuid4().hex
    step4_path = os.path.join(work_dir, f"temp4-{tag}.parquet")
    noise_meta_path = os.path.join(work_dir, f"temp_noise_meta-{tag}.parquet")
    mapped_path = os.path.join(work_dir, f"temp5-{tag}.parquet")

    post_process_prepare(
        input_files=input_files,
        dataset=dataset,
        cluster_distance=cluster_distance,
        output_fname=step4_path,
        noise_meta_fname=noise_meta_path,
        work_dir=work_dir,
        n_workers=n_workers,
    )

    logger.info("Step 5: mapping clusters to cells...")
    map_clusters_to_cells(
        input_path=step4_path,
        nuc_centroid=dataset.nuc_xy,
        nuc_ellipse_mat=dataset.nuc_ellipse_mat,
        nuc_cell_id=dataset.nuc_cell_id,
    ).sink_parquet(mapped_path)
    remove(step4_path)

    post_process_merge(
        mapped_files=[mapped_path],
        dataset=dataset,
        original_tx_fname=original_tx_fname,
        output_fname=output_fname,
        anndata_fname=anndata_fname,
        noise_meta_fname=noise_meta_path,
        work_dir=work_dir,
        cd_cutoff=cd_cutoff,
        denovo_min_tx_pctile=denovo_min_tx_pctile,
        min_tx_count=min_tx_count,
    )
    remove(mapped_path)
    remove(noise_meta_path)

    logger.info("DONE!")
    return "Success!"
