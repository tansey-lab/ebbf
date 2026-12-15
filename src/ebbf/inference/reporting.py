"""
Reporting: static plots comparing EBBF with the platform (default) segmentation.

Each plot is written as its own PDF (or PNG) into ``output_dir/plots`` and also
collected, in the order drawn, into ``output_dir/report.pdf``. Inputs:

* the EBBF AnnData (only its cell metadata is read),
* the EBBF transcript table (``ebbf.parquet``: each transcript's EBBF cell and how
  far it flowed),
* the platform's raw transcripts (each transcript's default-segmentation cell),
* optionally the training checkpoint, for the loss curves.

The two transcript tables are joined once into a temporary parquet; every plot
then reads it with streaming polars aggregations, so memory grows with the number
of cells and genes rather than transcripts. The clustering plots work on a random
subsample of nuclear-anchored cells.

Default and EBBF nuclear-anchored cells share ids (the nucleus' ``cell_id``), so a
transcript is "added" to a nuclear-anchored cell when EBBF puts it there but the
default segmentation did not, and "subtracted" when the default segmentation put it
in that cell but EBBF did not.
"""

import logging
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import polars as pl
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.stats import gaussian_kde

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm

logger = logging.getLogger(__name__)

NUCLEAR = "nucleus_anchored"
DENOVO = "denovo"
FRAGMENT = "fragment"
NO_CELL = "unassigned"
CELL_CATEGORIES = [NUCLEAR, DENOVO, FRAGMENT]
LABELS = {
    NUCLEAR: "Nuclear-anchored",
    DENOVO: "De novo",
    FRAGMENT: "Fragment",
    NO_CELL: "No cell",
    "default": "Default segmentation",
    "ebbf": "EBBF",
}
COLORS = {
    NUCLEAR: "#4C72B0",
    DENOVO: "#DD8452",
    FRAGMENT: "#55A868",
    NO_CELL: "#8C8C8C",
    "default": "#555555",
    "ebbf": "#C44E52",
}

## Platform cell ids that mean "in no cell" (Xenium: UNASSIGNED; older integer ids: -1).
_UNASSIGNED_IDS = ["UNASSIGNED", "-1", ""]
## Upper bound on values handed to a KDE; beyond this the curve no longer changes.
_KDE_MAX_POINTS = 100_000
TOP_N_GENES = 50


###############
### Output ###
###############


PLOT_FORMATS = ("pdf", "png")


class _Report:
    """Writes each figure as ``plots/<name>.<fmt>`` and appends it to ``report.pdf``.

    Spatial maps are images, so in a PDF they are embedded as rasters at ``dpi``;
    everything else stays vector."""

    def __init__(self, output_dir: str, fmt: str = "pdf", dpi: int = 150):
        if fmt not in PLOT_FORMATS:
            raise ValueError(f"plot format must be one of {PLOT_FORMATS}, got {fmt!r}")
        self.dir = Path(output_dir)
        self.plot_dir = self.dir / "plots"
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.fmt = fmt
        self.dpi = dpi
        self.pdf = PdfPages(self.dir / "report.pdf")

    def save(self, fig, name: str):
        path = self.plot_dir / f"{name}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        self.pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        logger.info("Wrote %s", path)

    def close(self):
        self.pdf.close()


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


###############
### Inputs ###
###############


def load_loss_history(checkpoint_fname: str) -> pd.DataFrame | None:
    """Per-epoch losses from an ebbf-train checkpoint (or its loss_history.csv).

    Returns None for checkpoints written before training recorded its losses.
    """
    if str(checkpoint_fname).endswith(".csv"):
        df = pd.read_csv(checkpoint_fname)
    else:
        import torch

        ckpt = torch.load(checkpoint_fname, map_location="cpu", weights_only=True)
        history = ckpt.get("loss_history") if isinstance(ckpt, dict) else None
        if not history:
            return None
        df = pd.DataFrame(history)
    if df.empty:
        return None
    return df.sort_values("epoch").reset_index(drop=True)


def _load_obs(anndata_fname: str) -> tuple[pd.DataFrame, dict]:
    """Cell metadata and uns of the EBBF AnnData, without reading the count matrix."""
    import anndata

    adata = anndata.read_h5ad(anndata_fname, backed="r")
    obs = adata.obs.copy()
    uns = dict(adata.uns)
    adata.file.close()
    obs.index = obs.index.astype(str)
    obs["cell_category"] = obs["cell_category"].astype(str)
    return obs, uns


def _default_assignments(xenium_dir: str) -> pl.LazyFrame:
    """(transcript_id, default_cell) from the platform transcripts; null = in no cell."""
    from ebbf.data.formats import get_transcripts_path

    path = get_transcripts_path(xenium_dir)
    if os.path.isdir(path):
        path = os.path.join(path, "**", "*.parquet")
    default_cell = pl.col("cell_id").cast(pl.Utf8)
    return pl.scan_parquet(path).select(
        pl.col("transcript_id").cast(pl.UInt64),
        pl.when(default_cell.is_in(_UNASSIGNED_IDS))
        .then(None)
        .otherwise(default_cell)
        .alias("default_cell"),
    )


def build_transcript_table(
    ebbf_tx_fname: str, xenium_dir: str, obs: pd.DataFrame, output_fname: str
) -> None:
    """Join each EBBF transcript to its default-segmentation cell and write to parquet.

    Columns: transcript_id, feature_name, distance (flowed distance, um), ebbf_cell
    and default_cell (null = in no cell), category (EBBF cell category, or
    ``unassigned``), default_is_nucleus (the default cell is a nucleus, i.e. has a
    nuclear-anchored EBBF counterpart) and same_cell (both put it in the same cell).
    """
    names = pl.scan_parquet(ebbf_tx_fname).collect_schema().names()
    if "ef_cell_id" not in names:
        raise ValueError(
            f"{ebbf_tx_fname} has no ef_cell_id column; it was written by an older "
            "ebbf-postprocess. Re-run post-processing to produce it."
        )

    cell_category = pl.DataFrame(
        {"ebbf_cell": obs.index.to_numpy(dtype=str), "category": obs["cell_category"].to_numpy()}
    ).lazy()
    nuclei = (
        pl.DataFrame({"default_cell": obs.index[obs["cell_category"] == NUCLEAR].to_numpy(str)})
        .with_columns(pl.lit(True).alias("default_is_nucleus"))
        .lazy()
    )

    ebbf_cell = pl.col("ef_cell_id").cast(pl.Utf8)
    tx = (
        pl.scan_parquet(ebbf_tx_fname)
        .select(
            pl.col("transcript_id").cast(pl.UInt64),
            pl.col("feature_name").cast(pl.Utf8),
            pl.col("distance").cast(pl.Float32),
            pl.when(ebbf_cell == "UNASSIGNED").then(None).otherwise(ebbf_cell).alias("ebbf_cell"),
        )
        .join(cell_category, on="ebbf_cell", how="left")
        .join(_default_assignments(xenium_dir), on="transcript_id", how="left")
        .join(nuclei, on="default_cell", how="left")
        .with_columns(
            pl.col("category").fill_null(NO_CELL),
            pl.col("default_is_nucleus").fill_null(False),
            (pl.col("ebbf_cell") == pl.col("default_cell")).fill_null(False).alias("same_cell"),
        )
    )
    tx.sink_parquet(output_fname)


###############
### Aggregates ###
###############


def _added() -> pl.Expr:
    return (pl.col("category") == NUCLEAR) & ~pl.col("same_cell")


def _subtracted() -> pl.Expr:
    return pl.col("default_is_nucleus") & ~pl.col("same_cell")


def gene_stats(tx_fname: str) -> pd.DataFrame:
    """Per gene: n_tx, n_<category> (incl. unassigned), n_added, n_subtracted."""
    df = (
        pl.scan_parquet(tx_fname)
        .group_by("feature_name")
        .agg(
            pl.len().alias("n_tx"),
            *[(pl.col("category") == c).sum().alias(f"n_{c}") for c in [*CELL_CATEGORIES, NO_CELL]],
            _added().sum().alias("n_added"),
            _subtracted().sum().alias("n_subtracted"),
        )
        .collect(engine="streaming")
        .to_pandas()
        .set_index("feature_name")
        .sort_index()
    )
    return df


def anchored_cell_stats(tx_fname: str) -> pd.DataFrame:
    """Per nucleus: transcripts in its EBBF cell (n_ebbf) and default cell (n_default),
    the overlap (n_shared), n_added, n_subtracted and the Jaccard index of the two
    transcript sets. Only nuclei with a transcript in either cell are listed."""
    lf = pl.scan_parquet(tx_fname)
    ebbf = (
        lf.filter(pl.col("category") == NUCLEAR)
        .group_by("ebbf_cell")
        .agg(pl.len().alias("n_ebbf"), pl.col("same_cell").sum().alias("n_shared"))
        .rename({"ebbf_cell": "cell_id"})
    )
    default = (
        lf.filter(pl.col("default_is_nucleus"))
        .group_by("default_cell")
        .agg(pl.len().alias("n_default"))
        .rename({"default_cell": "cell_id"})
    )
    df = (
        ebbf.join(default, on="cell_id", how="full", coalesce=True)
        .with_columns(pl.col("n_ebbf", "n_shared", "n_default").fill_null(0))
        .collect(engine="streaming")
        .to_pandas()
        .set_index("cell_id")
    )
    df["n_added"] = df["n_ebbf"] - df["n_shared"]
    df["n_subtracted"] = df["n_default"] - df["n_shared"]
    df["jaccard"] = df["n_shared"] / (df["n_ebbf"] + df["n_default"] - df["n_shared"])
    return df


def default_cell_counts(tx_fname: str) -> np.ndarray:
    """Transcripts per default-segmentation cell."""
    return (
        pl.scan_parquet(tx_fname)
        .filter(pl.col("default_cell").is_not_null())
        .group_by("default_cell")
        .len()
        .collect(engine="streaming")["len"]
        .to_numpy()
    )


def sample_distances(tx_fname: str, max_tx: int = 2_000_000, seed: int = 0) -> pd.DataFrame:
    """Flowed distance and category of a hash-sampled subset of transcripts."""
    lf = pl.scan_parquet(tx_fname)
    n = lf.select(pl.len()).collect().item()
    modulus = 1_000_003
    keep = int(np.ceil(min(1.0, max_tx / max(n, 1)) * modulus))
    return (
        lf.filter(pl.col("transcript_id").hash(seed=seed) % modulus < keep)
        .select("distance", "category")
        .collect(engine="streaming")
        .to_pandas()
    )


def count_matrices(
    tx_fname: str, cell_ids: np.ndarray, genes: list[str]
) -> tuple[csr_matrix, csr_matrix]:
    """Cell x gene counts of ``cell_ids`` under the default and the EBBF segmentation."""
    cell2idx = {c: i for i, c in enumerate(cell_ids)}
    gene2idx = {g: i for i, g in enumerate(genes)}
    ids = pl.DataFrame({"cell": np.asarray(cell_ids, dtype=str)}).lazy()
    lf = pl.scan_parquet(tx_fname)

    def counts(col: str) -> csr_matrix:
        df = (
            lf.select(pl.col(col).alias("cell"), "feature_name")
            .join(ids, on="cell", how="semi")
            .group_by("cell", "feature_name")
            .len()
            .collect(engine="streaming")
        )
        rows = np.fromiter((cell2idx[c] for c in df["cell"]), dtype=np.int64, count=len(df))
        cols = np.fromiter((gene2idx[g] for g in df["feature_name"]), dtype=np.int64, count=len(df))
        return csr_matrix(
            (df["len"].to_numpy().astype(np.float32), (rows, cols)),
            shape=(len(cell_ids), len(genes)),
        )

    return counts("default_cell"), counts("ebbf_cell")


###############
### Clustering ###
###############


def leiden_clusters(counts: csr_matrix, resolution: float = 1.0, seed: int = 0):
    """Normalize, log1p, PCA, kNN graph and Leiden. Returns (labels, log-normalized X)."""
    import scanpy as sc
    from anndata import AnnData

    ad = AnnData(X=counts.copy())
    sc.pp.normalize_total(ad)
    sc.pp.log1p(ad)
    n_comps = max(2, min(30, ad.n_obs - 1, ad.n_vars - 1))
    sc.pp.pca(ad, n_comps=n_comps, random_state=seed)
    sc.pp.neighbors(ad, n_neighbors=min(15, ad.n_obs - 1), random_state=seed)
    sc.tl.leiden(
        ad,
        resolution=resolution,
        flavor="igraph",
        n_iterations=2,
        random_state=seed,
        directed=False,
    )
    return ad.obs["leiden"].astype(str).to_numpy(), ad.X


def match_clusters(labels_default: np.ndarray, labels_ebbf: np.ndarray):
    """Match the two clusterings of the same cells with the Hungarian algorithm,
    maximizing the number of cells in matched pairs.

    Matched pairs are renamed C1, C2, ... by decreasing size in the default
    segmentation; unmatched clusters become D<k> (default) or E<k> (EBBF).
    Returns (renamed default labels, renamed EBBF labels, matched names).
    """
    ct = pd.crosstab(labels_default, labels_ebbf)
    rows, cols = linear_sum_assignment(-ct.to_numpy())
    pairs = sorted(zip(rows, cols), key=lambda rc: -ct.iloc[rc[0]].sum())
    map_d, map_e = {}, {}
    for k, (r, c) in enumerate(pairs, start=1):
        map_d[ct.index[r]] = map_e[ct.columns[c]] = f"C{k}"
    for k, lab in enumerate([x for x in ct.index if x not in map_d], start=1):
        map_d[lab] = f"D{k}"
    for k, lab in enumerate([x for x in ct.columns if x not in map_e], start=1):
        map_e[lab] = f"E{k}"
    matched = [f"C{k}" for k in range(1, len(pairs) + 1)]
    return (
        np.array([map_d[x] for x in labels_default]),
        np.array([map_e[x] for x in labels_ebbf]),
        matched,
    )


def marker_genes(
    X_log, labels: np.ndarray, clusters: list[str], genes: list[str], n_markers: int
) -> dict[str, list[int]]:
    """Top ``n_markers`` marker genes (column indices) of each cluster, each gene used
    by at most one cluster: the one where its t-test score is highest."""
    import scanpy as sc
    from anndata import AnnData

    obs = pd.DataFrame({"cluster": labels}, index=np.arange(len(labels)).astype(str))
    ad = AnnData(X=X_log, obs=obs, var=pd.DataFrame(index=genes))
    ad.obs["cluster"] = ad.obs["cluster"].astype("category")
    ad.uns["log1p"] = {"base": None}
    sc.tl.rank_genes_groups(ad, "cluster", groups=clusters, method="t-test", reference="rest")
    scores = pd.DataFrame(
        {
            c: sc.get.rank_genes_groups_df(ad, c).set_index("names")["scores"].reindex(genes)
            for c in clusters
        }
    ).fillna(-np.inf)
    best = scores.idxmax(axis=1)
    gene2idx = {g: i for i, g in enumerate(genes)}
    out = {}
    for c in clusters:
        own = scores.loc[(best == c) & (scores[c] > 0), c].sort_values(ascending=False)
        out[c] = [gene2idx[g] for g in own.index[:n_markers]]
    return out


def _group_sums(X, labels: np.ndarray, groups: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Column sums of the rows of X within each group (groups x columns), and group sizes.
    Rows whose label is not in ``groups`` are ignored."""
    idx = {g: i for i, g in enumerate(groups)}
    rows = np.array([idx.get(x, -1) for x in labels])
    keep = rows >= 0
    G = csr_matrix(
        (np.ones(keep.sum(), dtype=np.float32), (rows[keep], np.flatnonzero(keep))),
        shape=(len(groups), len(labels)),
    )
    sums = G @ X
    sums = sums.toarray() if hasattr(sums, "toarray") else np.asarray(sums)
    return sums, np.bincount(rows[keep], minlength=len(groups))


def _group_means(X, labels: np.ndarray, groups: list[str]) -> np.ndarray:
    sums, n = _group_sums(X, labels, groups)
    return sums / np.maximum(n, 1)[:, None]


def marker_contamination(
    counts: csr_matrix,
    labels: np.ndarray,
    markers: dict[str, list[int]],
    clusters: list[str],
):
    """Marker transcripts of each cell, split by the cluster whose markers they are.

    Returns (per-cell marker counts in its own cluster's markers, in other clusters'
    markers) and the cluster x marker-set matrix: of all marker transcripts in cells
    of cluster A, the share that are markers of cluster B (pooled over cells, so
    rows sum to 1 and the off-diagonal is contamination). Cells outside ``clusters``
    get NaN.
    """
    A = np.zeros((counts.shape[1], len(clusters)), dtype=np.float32)
    for j, c in enumerate(clusters):
        A[markers[c], j] = 1.0
    S = np.asarray(counts @ A)  ## cells x marker sets
    idx = {c: i for i, c in enumerate(clusters)}
    own = np.array([idx.get(x, -1) for x in labels])
    total = S.sum(axis=1)
    own_n = np.where(own >= 0, S[np.arange(len(own)), np.maximum(own, 0)], np.nan)
    foreign_n = np.where(own >= 0, total - own_n, np.nan)
    sums, _ = _group_sums(S, labels, clusters)
    matrix = sums / np.maximum(sums.sum(axis=1, keepdims=True), 1e-12)
    return own_n, foreign_n, matrix


###############
### Plot helpers ###
###############


def _kde(values: np.ndarray, grid: np.ndarray, bounds=None, seed: int = 0):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or np.ptp(values) == 0:
        return None
    if len(values) > _KDE_MAX_POINTS:
        values = np.random.default_rng(seed).choice(values, _KDE_MAX_POINTS, replace=False)
    kde = gaussian_kde(values)
    dens = kde(grid)
    if bounds is not None:  ## reflect at the bounds so the curve doesn't leak past them
        lo, hi = bounds
        dens = dens + kde(2 * lo - grid) + kde(2 * hi - grid)
    return dens


def _log_density_plot(ax, groups: dict, styles: dict):
    """Density curves of positive values on a log x axis (density per log10 unit)."""
    logs = {k: np.log10(v[v > 0]) for k, v in groups.items() if np.any(v > 0)}
    if not logs:
        return
    ## Range from each group's own tails, so a large group can't truncate a small one.
    lo = min(np.percentile(v, 0.1) for v in logs.values())
    hi = max(np.percentile(v, 99.9) for v in logs.values())
    pad = 0.05 * max(hi - lo, 1e-6)
    grid = np.linspace(lo - pad, hi + pad, 512)
    for key, lv in logs.items():
        dens = _kde(lv, grid)
        if dens is None:
            continue
        label, color, ls = styles[key]
        med = 10 ** np.median(lv)
        ax.plot(
            10**grid,
            dens,
            color=color,
            ls=ls,
            lw=1.8,
            label=f"{label} (n={len(lv):,}, median={med:.3g})",
        )
        if ls == "-":
            ax.fill_between(10**grid, dens, color=color, alpha=0.12)
    ax.set_xscale("log")
    ax.set_ylabel("Density (per log10 unit)")
    ax.set_ylim(bottom=0)
    ## Legend outside the axes, top right, so it never covers the curves
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _style(ax)


def _barh(ax, labels, values, color, xlabel, title):
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11)
    ax.margins(y=0.01)
    _style(ax)


def _bar_count_labels(ax, ends, counts, totals, percent_axis: bool):
    """Write "count / total" to the right of each horizontal bar (bars at y = 0..n-1),
    widening the x axis to fit. A percent axis keeps its 0-100 ticks."""
    ends = np.asarray(ends, dtype=float)
    if not len(ends):
        return
    right = ends.max() * 1.4
    if percent_axis:
        right = max(100.0, right)
        ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlim(0, right)
    pad = 0.01 * right
    for y, (end, n, total) in enumerate(zip(ends, counts, totals)):
        ax.text(
            end + pad,
            y,
            f"{int(n):,} / {int(total):,}",
            va="center",
            ha="left",
            fontsize=6,
            color="#444444",
        )


class _Grid:
    """Square-binned raster over the slide for smoothed spatial maps (y down)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, n_bins: int = 400):
        ok = np.isfinite(x) & np.isfinite(y)
        self.x0, x1 = float(x[ok].min()), float(x[ok].max())
        self.y0, y1 = float(y[ok].min()), float(y[ok].max())
        self.bin = max(x1 - self.x0, y1 - self.y0, 1.0) / n_bins
        self.nx = int(np.ceil((x1 - self.x0) / self.bin)) + 1
        self.ny = int(np.ceil((y1 - self.y0) / self.bin)) + 1

    @property
    def extent(self):
        return (
            self.x0,
            self.x0 + self.nx * self.bin,
            self.y0 + self.ny * self.bin,
            self.y0,
        )

    def smooth(self, x, y, sigma_um: float, weights=None) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y)
        w = None
        if weights is not None:
            w = np.asarray(weights, float)
            ok &= np.isfinite(w)
            w = w[ok]
        H, _, _ = np.histogram2d(
            y[ok],
            x[ok],
            bins=[self.ny, self.nx],
            range=[
                [self.y0, self.y0 + self.ny * self.bin],
                [self.x0, self.x0 + self.nx * self.bin],
            ],
            weights=w,
        )
        return gaussian_filter(H, sigma_um / self.bin, mode="constant")

    @property
    def span(self) -> float:
        return max(self.nx, self.ny) * self.bin

    def sigma_for(self, n_points: int, area_um2: float) -> float:
        """Smoothing scale: ~2x the typical spacing of the points, at least 2 bins and at
        most 1/25 of the slide (so a sparse population still shows where it is)."""
        spacing = np.sqrt(area_um2 / max(n_points, 1))
        return float(np.clip(2 * spacing, 2 * self.bin, max(2 * self.bin, self.span / 25)))


class _Slide:
    """Grid plus tissue mask, both from the centroids of all EBBF cells."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.grid = _Grid(x, y)
        ok = np.isfinite(x) & np.isfinite(y)
        self.n_cells = int(ok.sum())
        ## Tissue = where cells are, smoothed over a few typical cell spacings so gaps
        ## between neighbouring cells don't punch holes in the mask.
        bbox_area = self.grid.nx * self.grid.ny * self.grid.bin**2
        spacing = np.sqrt(bbox_area / max(self.n_cells, 1))
        dens = self.grid.smooth(x[ok], y[ok], sigma_um=max(2 * self.grid.bin, 1.5 * spacing))
        self.mask = dens >= 0.15 * np.percentile(dens[dens > 0], 90)
        self.area_um2 = float(self.mask.sum()) * self.grid.bin**2

    def density(self, x, y) -> tuple[np.ndarray, float]:
        """Points per (100 um)^2, smoothed."""
        sigma = self.grid.sigma_for(len(x), self.area_um2)
        return self.grid.smooth(x, y, sigma) / self.grid.bin**2 * 1e4, sigma

    def ratio(
        self, x, y, num, den=None, sigma: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Smoothed sum(num) / sum(den) (den = 1 per point: a local mean) and its mask.

        sigma defaults to the smoothing scale for len(x) points."""
        if sigma is None:
            sigma = self.grid.sigma_for(len(x), self.area_um2)
        n = self.grid.smooth(x, y, sigma, weights=num)
        d = self.grid.smooth(x, y, sigma, weights=None if den is None else den)
        mask = self.mask & (d > 0.05 * np.median(d[self.mask & (d > 0)]))
        with np.errstate(invalid="ignore", divide="ignore"):
            return n / d, mask, sigma

    def plot(
        self,
        ax,
        values,
        mask,
        title,
        cbar_label,
        cmap="viridis",
        vmin=None,
        vmax=None,
    ):
        img = np.where(mask, values, np.nan)
        cm = plt.get_cmap(cmap).with_extremes(bad="#f0f0f0")
        if vmax is None:
            vmax = np.nanpercentile(img, 99.5) if np.isfinite(img).any() else 1.0
        if vmin is None:
            vmin = 0.0
        im = ax.imshow(
            img,
            extent=self.grid.extent,
            origin="upper",
            cmap=cm,
            vmin=vmin,
            vmax=vmax,
            interpolation="bilinear",
        )
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        ax.set_title(title, fontsize=11)
        plt.colorbar(im, ax=ax, shrink=0.75, label=cbar_label)

    def figsize(self, n_panels: int = 1):
        aspect = (self.grid.ny / self.grid.nx) if self.grid.nx else 1.0
        w = 7.5
        return (w * n_panels, max(3.5, min(w * aspect, 12)))


###############
### Plots ###
###############


def plot_training_loss(history: pd.DataFrame, report: _Report):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    series = [
        ("loss", "Total", "#222222"),
        ("velocity_loss", "Velocity", COLORS[NUCLEAR]),
        ("noise_loss", "Noise (BCE)", COLORS[DENOVO]),
    ]
    plotted = []
    for col, label, color in series:
        if col in history and history[col].notna().any():
            ax.plot(history["epoch"], history[col], label=label, color=color, lw=1.6)
            plotted.append(history[col].dropna().to_numpy())
    if plotted and all((v > 0).all() for v in plotted):
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean training loss")
    ax.set_title(f"Training loss ({len(history)} epochs)")
    ax.legend(frameon=False)
    _style(ax)
    report.save(fig, "training_loss")


def plot_tx_per_cell(obs: pd.DataFrame, default_counts: np.ndarray, uns: dict, report: _Report):
    groups, styles = {}, {}
    for c in CELL_CATEGORIES:
        v = obs.loc[obs["cell_category"] == c, "n_tx"].to_numpy(dtype=float)
        if len(v):
            groups[c] = v
            n_empty = int((v == 0).sum())
            suffix = f", {n_empty:,} empty" if n_empty else ""
            styles[c] = (f"{LABELS[c]}{suffix}", COLORS[c], "-")
    groups["default"] = np.asarray(default_counts, dtype=float)
    styles["default"] = (LABELS["default"], COLORS["default"], "--")

    fig, ax = plt.subplots(figsize=(7, 4.8))
    _log_density_plot(ax, groups, styles)
    threshold = uns.get("denovo_tx_threshold")
    if threshold is not None and float(threshold) > 0:
        ax.axvline(float(threshold), color="red", lw=1, ls=":")
        ax.text(
            float(threshold),
            ax.get_ylim()[1] * 0.97,
            f" de novo cutoff = {float(threshold):.0f}",
            color="red",
            fontsize=8,
            va="top",
        )
    ax.set_xlabel("Transcripts per cell")
    ax.set_title("Transcripts per cell (empty cells not shown)")
    report.save(fig, "tx_per_cell_density")


def plot_distance(distances: pd.DataFrame, report: _Report):
    groups = {
        c: distances.loc[distances["category"] == c, "distance"].to_numpy(dtype=float)
        for c in CELL_CATEGORIES
    }
    groups = {c: v for c, v in groups.items() if len(v)}
    styles = {c: (LABELS[c], COLORS[c], "-") for c in groups}
    fig, ax = plt.subplots(figsize=(7, 4.8))
    _log_density_plot(ax, groups, styles)
    ax.set_xlabel("Distance from original position to final cluster position (µm)")
    ax.set_title(f"Transcript diffusion distance (sample of {len(distances):,} transcripts)")
    report.save(fig, "tx_diffusion_distance_density")


def plot_jaccard(cells: pd.DataFrame, report: _Report, n_cells: int, seed: int):
    j = cells["jaccard"].dropna().to_numpy()
    n_total = len(j)
    if n_total > n_cells:
        j = np.random.default_rng(seed).choice(j, n_cells, replace=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    grid = np.linspace(0, 1, 401)
    dens = _kde(j, grid, bounds=(0, 1), seed=seed)
    if dens is not None:
        ax.plot(grid, dens, color=COLORS[NUCLEAR], lw=1.8)
        ax.fill_between(grid, dens, color=COLORS[NUCLEAR], alpha=0.15)
    if len(j):
        med = float(np.median(j))
        ax.axvline(med, color="black", lw=1, ls="--", label=f"median = {med:.2f}")
        ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Jaccard index of transcript sets (EBBF vs default)")
    ax.set_ylabel("Density")
    ax.set_title(
        "Nuclear-anchored cells vs default segmentation\n"
        f"({len(j):,} of {n_total:,} cells sampled)",
        fontsize=11,
    )
    _style(ax)
    report.save(fig, "jaccard_density")


def plot_genes_added_subtracted(genes: pd.DataFrame, report: _Report):
    top_add = genes["n_added"].nlargest(TOP_N_GENES)
    top_sub = genes["n_subtracted"].nlargest(TOP_N_GENES)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.17 * TOP_N_GENES + 1.6))
    for ax, top, color, title in [
        (axes[0], top_add, COLORS["ebbf"], "Most often added to nuclear-anchored cells"),
        (axes[1], top_sub, COLORS["default"], "Most often subtracted from nuclear-anchored cells"),
    ]:
        _barh(ax, top.index, top.to_numpy(), color, "Transcripts", title)
        _bar_count_labels(
            ax, top.to_numpy(), top.to_numpy(), genes.loc[top.index, "n_tx"], percent_axis=False
        )
    fig.suptitle(
        f"Top {TOP_N_GENES} genes added / subtracted vs default segmentation "
        f"(total added {int(genes['n_added'].sum()):,}, "
        f"subtracted {int(genes['n_subtracted'].sum()):,}; labels: transcripts / gene total)",
        fontsize=11,
    )
    fig.tight_layout()
    report.save(fig, "genes_added_subtracted")


def plot_genes_pct_in_cells(genes: pd.DataFrame, report: _Report, min_gene_tx: int):
    g = genes[genes["n_tx"] >= min_gene_tx]
    pct = {c: 100 * g[f"n_{c}"] / g["n_tx"] for c in CELL_CATEGORIES}
    in_cell = sum(pct.values())
    top = in_cell.nlargest(TOP_N_GENES).index
    fig, ax = plt.subplots(figsize=(8, 0.17 * len(top) + 1.6))
    y = np.arange(len(top))
    left = np.zeros(len(top))
    for c in CELL_CATEGORIES:
        v = pct[c].loc[top].to_numpy()
        ax.barh(y, v, left=left, color=COLORS[c], height=0.8, label=LABELS[c])
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels(top, fontsize=7)
    ax.invert_yaxis()
    n_in_cell = sum(g.loc[top, f"n_{c}"] for c in CELL_CATEGORIES)
    _bar_count_labels(ax, left, n_in_cell, g.loc[top, "n_tx"], percent_axis=True)
    ax.set_xlabel("% of the gene's transcripts in a cell")
    ax.set_title(
        f"Top {len(top)} genes by % of transcripts in any cell\n"
        f"(genes with ≥{min_gene_tx} transcripts; labels: in a cell / total)",
        fontsize=11,
        pad=24,
    )
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.margins(y=0.01)
    _style(ax)
    report.save(fig, "genes_pct_in_cells")


def plot_genes_pct_no_cell(genes: pd.DataFrame, report: _Report, min_gene_tx: int):
    g = genes[genes["n_tx"] >= min_gene_tx]
    pct = (100 * g[f"n_{NO_CELL}"] / g["n_tx"]).nlargest(TOP_N_GENES)
    fig, ax = plt.subplots(figsize=(8, 0.17 * len(pct) + 1.6))
    _barh(
        ax,
        pct.index,
        pct.to_numpy(),
        COLORS[NO_CELL],
        "% of the gene's transcripts in no cell",
        f"Top {len(pct)} genes by % of transcripts in no cell\n"
        f"(genes with ≥{min_gene_tx} transcripts; labels: in no cell / total)",
    )
    _bar_count_labels(
        ax,
        pct.to_numpy(),
        g.loc[pct.index, f"n_{NO_CELL}"],
        g.loc[pct.index, "n_tx"],
        percent_axis=True,
    )
    report.save(fig, "genes_pct_no_cell")


def plot_cell_scatter(
    slide: _Slide, obs: pd.DataFrame, report: _Report, max_points: int = 1_000_000, seed=0
):
    """Cell centroids in slide space: all categories overlaid, then each category on
    its own over the other cells in grey. Points are rasterized so a PDF of millions
    of cells stays small; categories above ``max_points`` cells are downsampled."""
    rng = np.random.default_rng(seed)
    xy, n_total = {}, {}
    for c in CELL_CATEGORIES:
        sub = obs.loc[obs["cell_category"] == c, ["x_centroid", "y_centroid"]].to_numpy(float)
        n_total[c] = len(sub)
        if len(sub) > max_points:
            sub = sub[rng.choice(len(sub), max_points, replace=False)]
        xy[c] = sub
    everything = np.vstack(list(xy.values()))

    w, h = slide.figsize()
    panel_area_pt2 = (w * 72) * (h * 72)

    def size(n):  ## marker area in pt^2: smaller as the panel fills up
        return float(np.clip(0.15 * panel_area_pt2 / max(n, 1), 0.05, 12.0))

    x0, x1, y1, y0 = slide.grid.extent
    fig, axes = plt.subplots(2, 2, figsize=(2 * w, 2 * h))
    axes = axes.ravel()
    for c in CELL_CATEGORIES:  ## overlay; sparse categories drawn last, on top
        axes[0].scatter(
            xy[c][:, 0],
            xy[c][:, 1],
            s=size(len(xy[c])),
            c=COLORS[c],
            lw=0,
            label=f"{LABELS[c]} ({n_total[c]:,})",
            rasterized=True,
        )
    ## Legend in one row between the title and the axes, so it never covers cells;
    ## fixed-size handles because the plotted markers can be tiny.
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [], [], ls="", marker="o", ms=7, color=COLORS[c], label=f"{LABELS[c]} ({n_total[c]:,})"
        )
        for c in CELL_CATEGORIES
    ]
    axes[0].set_title("All EBBF cells", fontsize=11, pad=22)
    axes[0].legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(handles),
        frameon=False,
        fontsize=8,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    for ax, c in zip(axes[1:], CELL_CATEGORIES):
        others = np.vstack([xy[o] for o in CELL_CATEGORIES if o != c])
        ax.scatter(
            others[:, 0],
            others[:, 1],
            s=size(len(everything)),
            c="#d9d9d9",
            lw=0,
            rasterized=True,
        )
        ax.scatter(xy[c][:, 0], xy[c][:, 1], s=size(len(xy[c])), c=COLORS[c], lw=0, rasterized=True)
        shown = "" if len(xy[c]) == n_total[c] else f", {len(xy[c]):,} shown"
        ax.set_title(f"{LABELS[c]} cells ({n_total[c]:,}{shown})", fontsize=11)
    for ax in axes:
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)  ## y down, like the smoothed maps
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
    fig.tight_layout()
    report.save(fig, "spatial_cell_scatter")


def plot_cell_share_map(slide: _Slide, obs: pd.DataFrame, category: str, name: str, report):
    """Local share of EBBF cells that are of one category.

    Raw counts per area mostly follow how crowded the tissue is (see
    plot_cell_density_maps); the share shows where a category is over-represented.
    Smoothed at the category's own scale, as for its density map."""
    sel = obs["cell_category"] == category
    if not sel.any():
        logger.info("No %s cells; skipping %s", category, name)
        return
    o = obs[obs["cell_category"].isin(CELL_CATEGORIES)]
    sigma = slide.grid.sigma_for(int(sel.sum()), slide.area_um2)
    v, m, sigma = slide.ratio(
        o["x_centroid"].to_numpy(float),
        o["y_centroid"].to_numpy(float),
        100.0 * (o["cell_category"] == category).to_numpy(float),
        sigma=sigma,
    )
    fig, ax = plt.subplots(figsize=slide.figsize())
    slide.plot(
        ax,
        v,
        m,
        f"{LABELS[category]} cells as a share of all EBBF cells "
        f"({int(sel.sum()):,} of {len(o):,}; σ = {sigma:.0f} µm)",
        f"% of EBBF cells that are {LABELS[category].lower()}",
        cmap="magma",
    )
    report.save(fig, name)


def plot_cell_density_maps(slide: _Slide, obs: pd.DataFrame, name: str, report):
    """Raw cell density per (100 um)^2: all EBBF cells, then de novo and fragment cells."""
    panels = [("all", "All EBBF", obs["cell_category"].isin(CELL_CATEGORIES))]
    panels += [(c, LABELS[c], obs["cell_category"] == c) for c in [DENOVO, FRAGMENT]]
    panels = [p for p in panels if p[2].any()]
    if not panels:
        logger.info("No cells; skipping %s", name)
        return
    fig, axes = plt.subplots(1, len(panels), figsize=slide.figsize(len(panels)))
    for ax, (_, label, sel) in zip(np.atleast_1d(axes), panels):
        dens, sigma = slide.density(obs.loc[sel, "x_centroid"], obs.loc[sel, "y_centroid"])
        slide.plot(
            ax,
            dens,
            slide.mask,
            f"{label} cells ({int(sel.sum()):,}; σ = {sigma:.0f} µm)",
            "Cells per (100 µm)²",
            cmap="magma",
        )
    fig.tight_layout()
    report.save(fig, name)


def plot_added_subtracted_map(slide: _Slide, obs: pd.DataFrame, cells: pd.DataFrame, report):
    xy = obs.loc[obs["cell_category"] == NUCLEAR, ["x_centroid", "y_centroid"]]
    c = cells.reindex(xy.index).fillna(0)
    maps = {}
    for col in ["n_added", "n_subtracted"]:
        maps[col] = slide.ratio(xy["x_centroid"], xy["y_centroid"], c[col].to_numpy())
    vmax = max(np.nanpercentile(np.where(m, v, np.nan), 99.5) for v, m, _ in maps.values())
    fig, axes = plt.subplots(1, 2, figsize=slide.figsize(2))
    for ax, (col, title) in zip(
        axes, [("n_added", "added to"), ("n_subtracted", "subtracted from")]
    ):
        v, m, sigma = maps[col]
        slide.plot(
            ax,
            v,
            m,
            f"Transcripts {title} nuclear-anchored cells\n(vs default; σ = {sigma:.0f} µm)",
            "Mean transcripts per cell",
            cmap="viridis",
            vmax=vmax,
        )
    fig.tight_layout()
    report.save(fig, "spatial_nuclear_added_subtracted")


def plot_tx_per_cell_map(slide: _Slide, obs: pd.DataFrame, report):
    sel = obs["cell_category"].isin(CELL_CATEGORIES)
    o = obs.loc[sel]
    v, m, sigma = slide.ratio(o["x_centroid"], o["y_centroid"], o["n_tx"].to_numpy(dtype=float))
    fig, ax = plt.subplots(figsize=slide.figsize())
    slide.plot(
        ax,
        v,
        m,
        f"Transcripts per cell, all EBBF cells ({len(o):,}; σ = {sigma:.0f} µm)",
        "Mean transcripts per cell",
        cmap="viridis",
    )
    report.save(fig, "spatial_tx_per_cell")


def plot_marker_dotplot(
    X_default,
    X_ebbf,
    lab_default,
    lab_ebbf,
    clusters,
    markers,
    genes,
    agreement,
    n_unmatched,
    report,
):
    gene_idx = [g for c in clusters for g in markers[c][:3]]
    if not gene_idx:
        logger.info("No marker genes found; skipping dotplot")
        return
    rows = []  ## (cluster, segmentation, mean expression, fraction expressing)
    stats = {}
    for seg, X, lab in [("default", X_default, lab_default), ("ebbf", X_ebbf, lab_ebbf)]:
        Xm = X[:, gene_idx]
        stats[seg] = (
            _group_means(Xm, lab, clusters),
            _group_means((Xm > 0).astype(np.float32), lab, clusters),
            pd.Series(lab).value_counts(),
        )
    for c_i, c in enumerate(clusters):
        for seg in ["default", "ebbf"]:
            mean, frac, sizes = stats[seg]
            rows.append((c, seg, mean[c_i], frac[c_i], int(sizes.get(c, 0))))
    mean_all = np.array([r[2] for r in rows])
    scaled = mean_all / np.maximum(mean_all.max(axis=0, keepdims=True), 1e-12)
    frac_all = np.array([r[3] for r in rows])

    n_rows, n_genes = len(rows), len(gene_idx)
    fig, ax = plt.subplots(figsize=(2.5 + 0.26 * n_genes, 1.8 + 0.26 * n_rows))
    for i in range(0, n_rows, 4):
        ax.axhspan(i - 0.5, i + 1.5, color="#f3f3f3", zorder=0)
    xx, yy = np.meshgrid(np.arange(n_genes), np.arange(n_rows))
    sc_ = ax.scatter(
        xx.ravel(),
        yy.ravel(),
        s=(frac_all.ravel() * 120) + 0.5,
        c=scaled.ravel(),
        cmap="Reds",
        vmin=0,
        vmax=1,
        edgecolors="#999999",
        linewidths=0.3,
        zorder=2,
    )
    ax.set_xticks(np.arange(n_genes))
    ax.set_xticklabels([genes[g] for g in gene_idx], rotation=90, fontsize=7)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([f"{c} {LABELS[s]} (n={n:,})" for c, s, _, _, n in rows], fontsize=7)
    ax.set_xlim(-0.6, n_genes - 0.4)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_title(
        "Marker genes of Leiden clusters, default vs EBBF segmentation\n"
        f"(clusters matched by Hungarian algorithm; {agreement:.0%} of cells in the same "
        f"matched cluster under both; {n_unmatched} unmatched clusters not shown)",
        fontsize=10,
    )
    plt.colorbar(sc_, ax=ax, shrink=0.4, label="Mean expression (scaled per gene)", pad=0.01)
    for frac in [0.25, 0.5, 1.0]:
        ax.scatter([], [], s=frac * 120 + 0.5, c="#888888", label=f"{frac:.0%}")
    ax.legend(
        title="Fraction expressing",
        frameon=False,
        fontsize=7,
        title_fontsize=7,
        loc="upper left",
        bbox_to_anchor=(1.12, 1.0),
    )
    report.save(fig, "leiden_marker_dotplot")


def plot_contamination(contam: dict, clusters: list[str], report: _Report):
    """contam[seg] = (own_n, foreign_n, labels, matrix)."""
    fig = plt.figure(figsize=(6 + 0.5 * len(clusters) * 2, 0.35 * len(clusters) + 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])
    ax = fig.add_subplot(gs[0])
    width = 0.4
    x = np.arange(len(clusters))
    for k, seg in enumerate(["default", "ebbf"]):
        own_n, foreign_n, lab, _ = contam[seg]
        df = pd.DataFrame({"lab": lab, "own": own_n, "foreign": foreign_n}).dropna()
        g = df.groupby("lab")[["own", "foreign"]].sum().reindex(clusters).fillna(0)
        pct = 100 * g["foreign"] / (g["own"] + g["foreign"]).replace(0, np.nan)
        overall = 100 * df["foreign"].sum() / max((df["own"] + df["foreign"]).sum(), 1e-12)
        ax.bar(
            x + (k - 0.5) * width,
            pct.to_numpy(),
            width,
            color=COLORS[seg],
            label=f"{LABELS[seg]} (overall {overall:.1f}%)",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(clusters, rotation=90, fontsize=8)
    ax.set_ylabel("% of marker transcripts from other clusters")
    ax.set_title("Marker contamination per cluster", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)

    norm = PowerNorm(0.4, vmin=0, vmax=1)
    for k, seg in enumerate(["default", "ebbf"]):
        axm = fig.add_subplot(gs[k + 1])
        im = axm.imshow(contam[seg][3], cmap="Blues", norm=norm)
        axm.set_xticks(x)
        axm.set_xticklabels(clusters, rotation=90, fontsize=7)
        axm.set_yticks(x)
        axm.set_yticklabels(clusters, fontsize=7)
        axm.set_xlabel("Marker genes of cluster B")
        axm.set_ylabel("Cells of cluster A")
        axm.set_title(f"{LABELS[seg]}: share of marker tx", fontsize=11)
    fig.colorbar(im, ax=fig.axes[1:], shrink=0.6, label="Share of the cells' marker transcripts")
    fig.suptitle(
        "Marker gene contamination: cells of cluster A containing marker transcripts of cluster B",
        fontsize=11,
    )
    report.save(fig, "marker_contamination")


def plot_contamination_maps(slide: _Slide, xy: pd.DataFrame, contam: dict, report: _Report):
    maps = {}
    for seg in ["default", "ebbf"]:
        own_n, foreign_n, _, _ = contam[seg]
        ok = np.isfinite(own_n)
        maps[seg] = slide.ratio(
            xy["x_centroid"].to_numpy()[ok],
            xy["y_centroid"].to_numpy()[ok],
            100 * foreign_n[ok],
            own_n[ok] + foreign_n[ok],
        )
    vmax = max(np.nanpercentile(np.where(m, v, np.nan), 99.5) for v, m, _ in maps.values())
    for seg, name in [
        ("default", "spatial_contamination_default"),
        ("ebbf", "spatial_contamination_ebbf"),
    ]:
        v, m, sigma = maps[seg]
        fig, ax = plt.subplots(figsize=slide.figsize())
        slide.plot(
            ax,
            v,
            m,
            f"Marker contamination, {LABELS[seg]} ({len(xy):,} sampled cells; σ = {sigma:.0f} µm)",
            "% of marker transcripts from other clusters",
            cmap="inferno",
            vmax=vmax,
        )
        report.save(fig, name)


###############
### Driver ###
###############


def run_cluster_comparison(
    tx_fname: str,
    obs: pd.DataFrame,
    cells: pd.DataFrame,
    genes: list[str],
    slide: _Slide,
    report: _Report,
    n_cells: int,
    resolution: float,
    n_markers: int,
    min_cell_tx: int,
    seed: int,
):
    """Leiden on a subsample of nuclear-anchored cells under both segmentations,
    Hungarian-matched; marker dotplot, contamination, contamination maps."""
    eligible = cells.index[(cells["n_ebbf"] >= min_cell_tx) & (cells["n_default"] >= min_cell_tx)]
    if len(eligible) < 100:
        logger.warning(
            "Only %d nuclear-anchored cells with >= %d transcripts in both segmentations; "
            "skipping the clustering plots",
            len(eligible),
            min_cell_tx,
        )
        return
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(eligible.to_numpy(str), min(n_cells, len(eligible)), replace=False))
    logger.info("Clustering %d nuclear-anchored cells under both segmentations", len(sample))

    counts_d, counts_e = count_matrices(tx_fname, sample, genes)
    lab_d, X_d = leiden_clusters(counts_d, resolution, seed)
    lab_e, X_e = leiden_clusters(counts_e, resolution, seed)
    lab_d, lab_e, clusters = match_clusters(lab_d, lab_e)
    agreement = float(np.mean(lab_d == lab_e))  ## both labels "C<k>": in a matched pair
    n_unmatched = len(set(lab_d) | set(lab_e)) - len(clusters)
    logger.info(
        "%d matched cluster pairs, %d unmatched; %.1f%% of cells in the same matched cluster",
        len(clusters),
        n_unmatched,
        100 * agreement,
    )

    markers = marker_genes(X_d, lab_d, clusters, genes, n_markers)
    plot_marker_dotplot(
        X_d, X_e, lab_d, lab_e, clusters, markers, genes, agreement, n_unmatched, report
    )

    clusters_with_markers = [c for c in clusters if markers[c]]
    if len(clusters_with_markers) < 2:
        logger.warning("Fewer than 2 clusters with marker genes; skipping contamination plots")
        return
    contam = {}
    for seg, counts, lab in [("default", counts_d, lab_d), ("ebbf", counts_e, lab_e)]:
        own_n, foreign_n, matrix = marker_contamination(counts, lab, markers, clusters_with_markers)
        contam[seg] = (own_n, foreign_n, lab, matrix)
    plot_contamination(contam, clusters_with_markers, report)
    plot_contamination_maps(slide, obs.loc[sample, ["x_centroid", "y_centroid"]], contam, report)


def reporting(
    anndata_fname: str,
    ebbf_tx_fname: str,
    xenium_dir: str,
    output_dir: str = ".",
    checkpoint_fname: str | None = None,
    n_jaccard_cells: int = 20_000,
    n_cluster_cells: int = 30_000,
    leiden_resolution: float = 1.0,
    n_markers: int = 5,
    min_gene_tx: int = 100,
    min_cell_tx: int = 10,
    max_distance_tx: int = 2_000_000,
    seed: int = 0,
    plot_format: str = "pdf",
):
    """Write every report plot to ``output_dir`` (one file per plot plus report.pdf).

    Args:
        anndata_fname: EBBF AnnData from post-processing (ebbf.h5ad)
        ebbf_tx_fname: EBBF transcript table from post-processing (ebbf.parquet)
        xenium_dir: platform output (Xenium dir or SpatialData zarr); its transcripts
            give each transcript's default-segmentation cell
        output_dir: where to write the plots
        checkpoint_fname: training checkpoint (or loss_history.csv) for the loss
            curves; skipped when None or when the checkpoint has no loss history
        n_jaccard_cells: nuclear-anchored cells sampled for the Jaccard density
        n_cluster_cells: nuclear-anchored cells sampled for Leiden clustering
        leiden_resolution: Leiden resolution, used for both segmentations
        n_markers: marker genes per cluster used for contamination (3 are plotted)
        min_gene_tx: genes with fewer transcripts are left out of the per-gene % plots
        min_cell_tx: cells clustered need this many transcripts in both segmentations
        max_distance_tx: transcripts sampled for the diffusion-distance density
        seed: random seed for all subsampling and clustering
        plot_format: file format of each plot, "pdf" or "png" (report.pdf is always written)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = _Report(output_dir, fmt=plot_format)
    tmp = tempfile.mkdtemp(prefix=".ebbf_report_", dir=output_dir)
    try:
        if checkpoint_fname:
            history = load_loss_history(checkpoint_fname)
            if history is None:
                logger.info("Checkpoint has no loss history; skipping loss curves")
            else:
                plot_training_loss(history, report)
        else:
            logger.info("No checkpoint given; skipping loss curves")

        logger.info("Loading EBBF cell metadata...")
        obs, uns = _load_obs(anndata_fname)
        logger.info("Cells: %s", obs["cell_category"].value_counts().to_dict())

        logger.info("Joining EBBF and default transcript assignments...")
        tx_fname = os.path.join(tmp, "transcripts.parquet")
        build_transcript_table(ebbf_tx_fname, xenium_dir, obs, tx_fname)

        logger.info("Aggregating per gene and per cell...")
        genes = gene_stats(tx_fname)
        cells = anchored_cell_stats(tx_fname)
        default_counts = default_cell_counts(tx_fname)
        distances = sample_distances(tx_fname, max_tx=max_distance_tx, seed=seed)

        plot_tx_per_cell(obs, default_counts, uns, report)
        plot_distance(distances, report)
        plot_jaccard(cells, report, n_jaccard_cells, seed)
        plot_genes_added_subtracted(genes, report)
        plot_genes_pct_in_cells(genes, report, min_gene_tx)
        plot_genes_pct_no_cell(genes, report, min_gene_tx)

        slide = _Slide(obs["x_centroid"].to_numpy(float), obs["y_centroid"].to_numpy(float))
        plot_cell_scatter(slide, obs, report, seed=seed)
        plot_cell_share_map(slide, obs, DENOVO, "spatial_denovo_share", report)
        plot_cell_share_map(slide, obs, FRAGMENT, "spatial_fragment_share", report)
        plot_cell_density_maps(slide, obs, "spatial_cell_density", report)
        plot_added_subtracted_map(slide, obs, cells, report)
        plot_tx_per_cell_map(slide, obs, report)

        run_cluster_comparison(
            tx_fname,
            obs,
            cells,
            list(genes.index),
            slide,
            report,
            n_cells=n_cluster_cells,
            resolution=leiden_resolution,
            n_markers=n_markers,
            min_cell_tx=min_cell_tx,
            seed=seed,
        )
    finally:
        report.close()
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info("DONE! Plots written to %s", out)
