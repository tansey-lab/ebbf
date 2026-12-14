# EBB&Flow

**Empirical Bayes bootstrapping and flow matching** for transcript-to-cell assignment in imaging-based spatial transcriptomics.

Segmentations of imaging-based spatial transcriptomics merge neighboring cells, miss cells without a detectable nucleus and let transcripts bleed from one cell into the next. EBB&Flow uses the transcripts inside detected nuclei as supervision, with no manual labels, and learns a flow over whole patches of transcripts and their genes. Following that flow moves each transcript toward the cell it came from. Transcripts that converge on a nucleus join that cell, transcripts that converge elsewhere form de novo cells, and transcripts the model marks as noise stay unassigned.

EBB&Flow reads Xenium Ranger output or a SpatialData zarr, so it runs on Xenium, CosMx, MERFISH and other platforms once their data are written as SpatialData with the columns listed under [Input data](#input-data).

<!-- TODO: link the project page and its documentation once the site is public -->

## Installation

```bash
pip install git+https://github.com/tansey-lab/ebbf.git
```

EBB&Flow needs Python 3.12 or later. Training and inference require a GPU in practice. `ebbf-train` uses every visible CUDA device, with distributed data-parallel training when there is more than one. `ebbf-infer` uses CUDA, then Apple MPS, then the CPU, unless `infer.device` in the config names one.

## Quick start

A model is trained on each sample, with the sample's own nuclei as supervision. These four commands take one sample from the platform's output to a cell-by-gene matrix.

```bash
# 1. Fit an ellipse to each nucleus, count its genes and tile the tissue
ebbf-preprocess \
    --zarr_dir sample.zarr \
    --output work/stdata.npz \
    --transcripts_output work/transcripts.parquet

# 2. Train. Every setting has a default except a name for the run
printf 'experiment_name: my_sample\n' > config.yaml
ebbf-train --config config.yaml --dataset work/stdata.npz --output_dir work/model

# 3. Carry every transcript along the learned flow
ebbf-infer \
    --config work/model/config.yaml \
    --weights work/model/chkpoint.pt \
    --dataset work/stdata.npz \
    --zarr_dir sample.zarr \
    --n_workers 1 --worker_id 0 \
    --output_dir work/infer

# 4. Drop noise, cluster final positions and map clusters onto nuclei
ebbf-postprocess full work/infer/part-*.parquet \
    --dataset work/stdata.npz \
    --original_transcripts work/transcripts.parquet \
    --output ef.parquet \
    --anndata_output ef.h5ad
```

Every command prints its options with `--help`.

- **Preprocess.** `--transcripts_output` defaults to `transcripts.parquet` in the current directory. Diagnostic plots and a summary report go to `plots/` beside `--output`. By default the tissue is found by DBSCAN on nucleus centroids. Pass `--shapefile` with a shapefile, GeoJSON or GeoParquet of tissue polygons to use your own.
- **Train.** Writes `chkpoint.pt` every epoch, `loss_history.csv` with the mean losses of each epoch (also kept in the checkpoint) and `config.yaml`, the full configuration with defaults filled in. `--resume_from` continues from a checkpoint. Metrics go to Weights & Biases unless `train.wandb_enabled` is false, and the run is logged offline when `WANDB_API_KEY` is unset.
- **Infer.** Use the `config.yaml` that training wrote, since the model settings must match the weights. The tiling boxes are split into `--n_workers` shards and each run writes `part-<worker_id>.parquet`. Run one process per worker ID to spread a large sample over several GPUs. A run whose output already exists exits unless `--overwrite` is passed.
- **Post-process.** `full` runs on one machine. The `prepare`, `map` and `merge` subcommands split the same work so the mapping can run in parallel, which is how the Nextflow pipeline runs it.

Two optional commands follow. `ebbf-build-boundaries` writes a GeoParquet polygon around each cluster of transcripts, and `ebbf-reporting` writes static plots (one PDF per plot plus a combined `report.pdf`) comparing EBB&Flow with the platform segmentation. `--checkpoint` adds the training loss curves, and `--plot_format png` writes PNGs instead.

```bash
ebbf-build-boundaries --ef_tx ef.parquet --original_transcripts work/transcripts.parquet \
    --output cell_boundaries_ebbf.parquet
ebbf-reporting ef.h5ad --ebbf_tx ef.parquet --xenium_dir sample.zarr \
    --checkpoint model/chkpoint.pt --output_dir reports
```

## Input data

Commands that read platform data take a directory through `--zarr_dir`. The layout is detected automatically, or set with `--input_format xenium` or `--input_format spatialdata`. Coordinates are in microns. The platform's nuclear segmentation is required, and the cell segmentation is optional.

```
xenium_output/                        sample.zarr/
├── transcripts.parquet               ├── points/transcripts/points.parquet
├── nucleus_boundaries.parquet        ├── shapes/nucleus_boundaries/shapes.parquet
└── cell_boundaries.parquet           └── shapes/cell_boundaries/shapes.parquet
```

Xenium boundary files list polygon vertices in `cell_id`, `vertex_x` and `vertex_y`. SpatialData shapes hold a `geometry` column indexed by cell ID. The transcripts need these columns in either layout:

| Column                                                        | Type    | Meaning                                               |
| ------------------------------------------------------------- | ------- | ----------------------------------------------------- |
| `transcript_id`                                               | integer | Unique ID for each transcript                         |
| `x_location`, `y_location` (Xenium) or `x`, `y` (SpatialData) | float   | Position in microns                                   |
| `feature_name`                                                | string  | Gene or control probe                                 |
| `cell_id`                                                     | string  | Platform cell, or `UNASSIGNED`                        |
| `overlaps_nucleus`                                            | integer | 1 if the transcript lies inside a platform nucleus    |
| `is_gene`                                                     | boolean | True for gene transcripts. Control probes are ignored |

### 10x Atera output

Atera onboard-analysis output (`experiment.spatial` with `transcripts.zarr.zip`, `cells.zarr.zip` and `cell_feature_matrix.zarr.zip`, and no parquet files) is converted to a SpatialData zarr first:

```bash
ebbf-convert-atera atera_output/ sample.zarr
```

The Nextflow pipeline does this itself when a samplesheet row points at an Atera directory. The conversion keeps every decoded transcript with its quality score in `qv`, numbers transcripts as `(grid tile << 32) | row`, since Atera stores no transcript IDs, and keeps the largest nucleus of a cell that has several. The platform's cell-by-gene matrix becomes the SpatialData table that reporting compares against.

## Outputs

`ef.parquet` has one row per transcript. Its assigned cell is in `ef_cell_id`, which is `UNASSIGNED` for noise. `x_initial` and `y_initial` are the measured position and `x` and `y` are where the flow carried it. `cell_id` is the nucleus nearest the transcript's cluster, not the platform's assignment.

`ef.h5ad` is a cell-by-gene AnnData object with one row per cell. Every nucleus has a row, including any that received no transcripts. `obs["cell_category"]` sorts the cells into three groups:

| Category           | Rule                                                                                                                                                                                                  | Cell ID                 |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| `nucleus_anchored` | The cluster center is inside the nucleus's fitted ellipse, with Mahalanobis distance at most 1, and within `--cd_cutoff` (2 µm) of its centroid. All such clusters of one nucleus merge into one cell | The nucleus's `cell_id` |
| `denovo`           | Any other cluster with at least `--min_tx_count` (50) transcripts                                                                                                                                     | `denovo_<cluster>`      |
| `fragment`         | Any other cluster                                                                                                                                                                                     | `fragment_<cluster>`    |

Nothing is filtered out of either file. Select cells by category after loading.

```python
import anndata as ad
import polars as pl

adata = ad.read_h5ad("ef.h5ad")
cells = adata[adata.obs["cell_category"] != "fragment"]

tx = pl.scan_parquet("ef.parquet")  # read lazily, it has a row per transcript
assigned = tx.filter(pl.col("ef_cell_id") != "UNASSIGNED")
```

## Nextflow pipeline

The pipeline in [`nextflow/`](nextflow/) runs all four steps for every sample in a samplesheet, fans inference and post-processing out over parallel tasks, builds cell boundaries and writes the reports. It needs Nextflow 25.04 or later and Docker, Singularity, Apptainer, Podman or conda.

```bash
git clone https://github.com/tansey-lab/ebbf.git
printf 'sample,zarr_dir\nmy_sample,/path/to/sample.zarr\n' > samplesheet.csv
nextflow run ebbf/nextflow/main.nf --input samplesheet.csv --outdir results -profile docker
```

Results land in `results/<sample>/ebbf/` as `ebbf.parquet`, `ebbf.h5ad` and `cell_boundaries_ebbf.parquet`, with the same contents as the files above. Optional samplesheet columns `model_weights`, `preprocess_dir` and `inference_results` let a sample skip steps that are already done. [`nextflow/README.md`](nextflow/README.md) covers profiles, resuming and the full output layout.

## Configuration

`ebbf-train` reads a YAML file with sections `data`, `model`, `optim`, `train` and `infer`. Only `experiment_name` is required. [`src/ebbf/config.py`](src/ebbf/config.py) defines every key with its default and meaning, and [`configs/example.yaml`](configs/example.yaml) is a complete example.

```yaml
experiment_name: my_sample
data:
  patch_size: 100 # microns
  max_tx: 32768 # transcripts per patch
train:
  batch_size: 64
  n_epochs: 350
infer:
  device: auto # auto, cuda, mps or cpu
```

## Development

```bash
git clone https://github.com/tansey-lab/ebbf.git
cd ebbf
uv sync --group dev
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

`make dev` also installs Nextflow, nf-test and the pre-commit hooks.

To run the pipeline end to end on the Xenium Prime mouse ileum dataset with the `test` profile, one epoch on a handful of patches, pass the dataset's zarr directory:

```bash
bash scripts/run_mouse_ileum.sh /path/to/Xenium_Prime_Mouse_Ileum.zarr
```

If Nextflow reports `Unable to acquire lock on session`, another Nextflow process still holds the session. Find it with `lsof nextflow/.nextflow/cache/<session-id>/db/LOCK`, stop it and run again.

## Citation

```bibtex
@article{tosh2026ebbflow,
  title   = {Flow matching-based transcript assignment with {EBB\&Flow}},
  author  = {Tosh, Christopher and Quinn, Jeffrey F. and {Data Science TeamLab} and Tansey, Wesley},
  journal = {bioRxiv},
  year    = {2026}
}
```

<!-- TODO: add a LICENSE.txt at the repository root (pyproject.toml already points to it) and a License section here -->
