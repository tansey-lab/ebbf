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

Written unless `--reporting false`. Each plot is its own PDF, and `report.pdf` holds them all in order. For PNGs instead, pass `--plot_format png` to `ebbf-reporting` as a module argument. "Default" means the platform's own segmentation. EBB&Flow nuclear-anchored cells and default cells share the nucleus' `cell_id`, so a transcript is _added_ to a nuclear-anchored cell when EBB&Flow puts it there and the default segmentation did not, and _subtracted_ in the reverse case.

| File                                      | Plot                                                                                                                                                                                    |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_training_loss.pdf`                    | Training loss per epoch. Skipped when the sample reused inference results or its checkpoint predates loss recording.                                                                    |
| `02_tx_per_cell_density.pdf`              | Transcripts per cell for nuclear-anchored, de novo and fragment cells, with the default segmentation for reference.                                                                     |
| `03_tx_diffusion_distance_density.pdf`    | Distance each transcript flowed to its final cluster position, by cell category (a sample of transcripts).                                                                              |
| `04_jaccard_density.pdf`                  | Jaccard index between the transcripts of each nuclear-anchored cell and its default cell (a sample of cells).                                                                           |
| `05_genes_added_subtracted.pdf`           | Top 50 genes added to and subtracted from nuclear-anchored cells.                                                                                                                       |
| `06_genes_pct_in_cells.pdf`               | Top 50 genes by percent of their transcripts in any cell, split by cell category.                                                                                                       |
| `07_genes_pct_no_cell.pdf`                | Top 50 genes by percent of their transcripts in no cell.                                                                                                                                |
| `08_spatial_cell_scatter.pdf`             | Cell centroids in slide space: all categories overlaid, then nuclear-anchored, de novo and fragment cells each on their own. Categories with more than 1,000,000 cells are downsampled. |
| `09_spatial_denovo_density.pdf`           | Smoothed map of where de novo cells were added.                                                                                                                                         |
| `10_spatial_fragment_density.pdf`         | Smoothed map of where fragments were added.                                                                                                                                             |
| `11_spatial_nuclear_added_subtracted.pdf` | Smoothed maps of transcripts added to and subtracted from nuclear-anchored cells, per cell.                                                                                             |
| `12_spatial_tx_per_cell.pdf`              | Smoothed map of transcripts per cell over all EBB&Flow cells.                                                                                                                           |
| `13_leiden_marker_dotplot.pdf`            | Leiden clusters of a sample of nuclear-anchored cells under both segmentations, matched by the Hungarian algorithm, with their marker genes.                                            |
| `14_marker_contamination.pdf`             | Per cluster, the share of marker transcripts that belong to other clusters' markers, for both segmentations.                                                                            |
| `15_spatial_contamination_default.pdf`    | Smoothed map of marker contamination in the default segmentation.                                                                                                                       |
| `16_spatial_contamination_ebbf.pdf`       | Smoothed map of marker contamination in the EBB&Flow segmentation.                                                                                                                      |

Plots 13 to 16 are clustered on 30,000 sampled nuclear-anchored cells. Marker genes are picked from the default segmentation's clusters, and each gene is a marker of one cluster only. The sample size, Leiden resolution and other settings are `ebbf-reporting` options, which can be passed as module arguments in a custom config.

## Pipeline information: `pipeline_info/`

Nextflow's execution report, timeline, trace and task graph, named with the run's date and time, and `nf_core_ebbf_software_versions.yml` with the software versions used.
