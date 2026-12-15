# EBB&Flow pipeline: output

Every path below is relative to `--outdir`.

```
results/
├── <sample>/
│   ├── preprocess/
│   ├── train/
│   ├── ebbf/
│   └── reporting/
├── checkpoints/<sample>/
└── pipeline_info/
```

## Assignments: `<sample>/ebbf/`

- `ebbf.parquet`. One row per transcript, with its assigned cell in `ef_cell_id` (`UNASSIGNED` for noise), its measured position in `x_initial` and `y_initial`, and its final position after the flow in `x` and `y`.
- `ebbf.h5ad`. A cell-by-gene AnnData object with one row per cell. Every nucleus has a row, including any that received no transcripts. `obs["cell_category"]` is `nucleus_anchored`, `denovo` or `fragment`.
- `cell_boundaries_ebbf.parquet`. GeoParquet with a polygon around each cluster of transcripts, drawn at their measured positions.

These match `ef.parquet` and `ef.h5ad` from `ebbf-postprocess`. The [repository README](../../README.md#outputs) describes their columns and how cells are classified. Nothing is filtered out of either file, so select cells by category after loading.

## Preprocessing: `<sample>/preprocess/`

- `stdata.npz`. Nucleus centroids, fitted nuclear ellipses, per-nucleus gene counts, the gene panel and the tiling boxes.
- `transcripts.parquet`. Each gene transcript's ID, position and `overlaps_nucleus`, under standard column names.
- `plots/`. `nuclear_ellipses.pdf` and `.parquet` with the fitted ellipses, `tissue_mask.pdf` with the tissue mask over the nucleus centroids, `tissue_mask.parquet` when the mask came from DBSCAN, and `report.html` with summary statistics.

Pass this folder as `preprocess_dir` to skip preprocessing in a later run.

## Training: `<sample>/train/`

- `model_output/chkpoint.pt`. The trained weights. Pass it as `model_weights` to reuse the model.
- `model_output/config.yaml`. The full configuration the model was trained with.
- `model_output/loss_history.csv`. Mean total, velocity and noise loss for each epoch. The same history is stored in `chkpoint.pt`, so it survives resumed training.

`checkpoints/<sample>/` holds the latest checkpoint while training runs, so a retried training task can continue from it.

## Reporting: `<sample>/reporting/`

Written unless `--reporting false`. Each plot is its own PDF in `plots/`, and `report.pdf` holds them all, in the order of the table below. For PNGs instead, pass `--plot_format png` to `ebbf-reporting` as a module argument. "Default" means the platform's own segmentation. EBB&Flow nuclear-anchored cells and default cells share the nucleus' `cell_id`, so a transcript is _added_ to a nuclear-anchored cell when EBB&Flow puts it there and the default segmentation did not, and _subtracted_ in the reverse case.

| File                                         | Plot                                                                                                                                                                                                                      |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `plots/training_loss.pdf`                    | Training loss per epoch. Skipped when the sample reused inference results or its checkpoint predates loss recording.                                                                                                      |
| `plots/tx_per_cell_density.pdf`              | Transcripts per cell for nuclear-anchored, de novo and fragment cells, with the default segmentation for reference.                                                                                                       |
| `plots/tx_diffusion_distance_density.pdf`    | Distance each transcript flowed to its final cluster position, by cell category (a sample of transcripts).                                                                                                                |
| `plots/jaccard_density.pdf`                  | Jaccard index between the transcripts of each nuclear-anchored cell and its default cell (a sample of cells).                                                                                                             |
| `plots/genes_added_subtracted.pdf`           | Top 50 genes added to and subtracted from nuclear-anchored cells.                                                                                                                                                         |
| `plots/genes_pct_in_cells.pdf`               | Top 50 genes by percent of their transcripts in any cell, split by cell category.                                                                                                                                         |
| `plots/genes_pct_no_cell.pdf`                | Top 50 genes by percent of their transcripts in no cell.                                                                                                                                                                  |
| `plots/genes_pct_denovo.pdf`                 | Top 50 genes by percent of their transcripts in a de novo cell.                                                                                                                                                           |
| `plots/genes_pct_fragment.pdf`               | Top 50 genes by percent of their transcripts in a fragment.                                                                                                                                                               |
| `plots/genes_nuclear_vs_denovo.pdf`          | Per gene, the fraction of its transcripts that overlap a nucleus against the fraction that end up in a de novo cell; the 3 genes furthest above and below y = x are labelled. Needs `overlaps_nucleus` in `ebbf.parquet`. |
| `plots/spatial_cell_scatter.pdf`             | Cell centroids in slide space: all categories overlaid, then nuclear-anchored, de novo and fragment cells each on their own. Categories with more than 1,000,000 cells are downsampled.                                   |
| `plots/spatial_denovo_share.pdf`             | Smoothed map of de novo cells as a percent of all EBB&Flow cells, i.e. where they are over-represented once tissue density is divided out.                                                                                |
| `plots/spatial_fragment_share.pdf`           | Smoothed map of fragments as a percent of all EBB&Flow cells.                                                                                                                                                             |
| `plots/spatial_cell_density.pdf`             | Raw cell density per (100 µm)² for all EBB&Flow cells, de novo cells and fragments; these mostly follow how crowded the tissue is.                                                                                        |
| `plots/spatial_nuclear_added_subtracted.pdf` | Smoothed maps of transcripts added to and subtracted from nuclear-anchored cells, per cell.                                                                                                                               |
| `plots/spatial_tx_per_cell.pdf`              | Smoothed map of transcripts per cell over all EBB&Flow cells.                                                                                                                                                             |
| `plots/leiden_marker_dotplot.pdf`            | Leiden clusters of a sample of nuclear-anchored cells under both segmentations, matched by the Hungarian algorithm, with their marker genes.                                                                              |

The marker dot plot is clustered on 30,000 sampled nuclear-anchored cells. Marker genes are picked from the default segmentation's clusters, and each gene is a marker of one cluster only. The sample size, Leiden resolution and other settings are `ebbf-reporting` options, which can be passed as module arguments in a custom config.

## Pipeline information: `pipeline_info/`

Nextflow's execution report, timeline, trace and task graph, named with the run's date and time, and `nf_core_ebbf_software_versions.yml` with the software versions used.
