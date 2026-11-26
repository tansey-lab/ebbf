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

`checkpoints/<sample>/` holds the latest checkpoint while training runs, so a retried training task can continue from it.

## Reporting: `<sample>/reporting/`

Written unless `--reporting false`.

- `distribution_report.html`. Transcript-count distributions for EBB&Flow and the platform segmentation.
- `diff_analysis.html` and `adata_diff.h5ad`. Clustering of the per-cell changes in transcript counts.
- `choropleth_clusters.html`. Map of those clusters on the cell boundaries.
- `morphology_report.html`. Shape metrics such as area, solidity and circularity for EBB&Flow and platform cell boundaries. Skipped when the input has no cell boundaries.
- `ellipse_clusters.html`. Interactive view of nuclear ellipses and clusters.
- `denovo_cells_choropleth.pdf` and PDF patches of the tissue comparing EBB&Flow and platform boundaries, `--viz_patch_size` microns wide.

## Pipeline information: `pipeline_info/`

Nextflow's execution report, timeline, trace and task graph, named with the run's date and time, and `nf_core_ebbf_software_versions.yml` with the software versions used.
