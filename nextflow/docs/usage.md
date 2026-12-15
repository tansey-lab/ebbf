# EBB&Flow pipeline: usage

## Samplesheet

Pass a CSV file with `--input`, one row per sample.

```csv title="samplesheet.csv"
sample,zarr_dir
lung_1,/data/xenium/lung_1
lung_2,/data/spatialdata/lung_2.zarr
```

| Column              | Required | Meaning                                                                                                                    |
| ------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------- |
| `sample`            | yes      | Sample name, without spaces. Names the sample's output folder                                                              |
| `zarr_dir`          | yes      | Xenium Ranger output directory, SpatialData zarr, or 10x Atera output directory (converted to SpatialData by the pipeline) |
| `model_weights`     | no       | A `.pt` checkpoint. Training is skipped and these weights are used for inference                                           |
| `preprocess_dir`    | no       | A directory holding `stdata.npz` and `transcripts.parquet` from an earlier run. Preprocessing is skipped                   |
| `inference_results` | no       | A directory of `part-*.parquet` inference shards, either directly or under `<sample>/`. Training and inference are skipped |

An empty optional cell falls back to the parameter of the same name, such as `--model_weights`, so one run can mix samples at different stages. See [Reusing finished steps](#reusing-finished-steps).

## Running the pipeline

```bash
nextflow run ebbf/nextflow/main.nf \
    --input samplesheet.csv \
    --outdir results \
    -profile docker
```

Nextflow writes its working files to `work/` and its log to `.nextflow.log` in the directory you run from. To keep a set of parameters, put them in a YAML file and pass it with `-params-file`.

```yaml title="params.yaml"
input: samplesheet.csv
outdir: results
n_epochs: 350
n_infer_workers: 16
```

Give parameters on the command line or with `-params-file`, not in a config file passed with `-c`. Config files are for resources and executors, as described under [Custom resources](#custom-resources).

To run a fixed version, check out a tag or commit in your clone before running.

## Profiles

Choose how software is provided with `-profile`, and combine profiles with commas.

| Profile                                        | Effect                                                                                                                                |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `docker`, `singularity`, `apptainer`, `podman` | Run each step in the `docker.io/jeffquinnmsk/ebbf` image, tagged by the commit in [`version.config`](../../version.config)            |
| `conda`, `mamba`                               | Build an environment from [`environment.yml`](../../environment.yml), or reuse one passed with `--conda_env_path`                     |
| `test`                                         | One epoch on a handful of small patches, with loose solver tolerances, to check the setup end to end. Combine with a software profile |
| `mskcc_iris`                                   | Submit to the MSKCC Iris SLURM cluster                                                                                                |
| `debug`                                        | Keep the work directory and print each task's host                                                                                    |

## Reusing finished steps

Each sample skips the steps its samplesheet row, or the matching parameter, already provides.

- **`preprocess_dir`** reuses `stdata.npz` and `transcripts.parquet`. Point it at a sample's `results/<sample>/preprocess/` folder from an earlier run.
- **`model_weights`** skips training and runs inference with the given checkpoint. With `--resume_training true`, training continues from it instead. Checkpoints store the gene panel they were trained on, so weights can be applied to any sample: genes the model never saw are left unassigned, like control probes. Fine-tuning keeps the checkpoint's panel too, so it fails if the slide has genes the checkpoint lacks; add `--drop_unknown_genes true` to train without them.
- **`inference_results`** skips training and inference. The pipeline looks for `part-*.parquet` shards in `<inference_results>/<sample>/` first, then in `<inference_results>/` itself. Preprocessing still runs unless `preprocess_dir` is also given, because post-processing needs its outputs.

## Joint training

By default each sample trains its own model. With `--joint_training true`, the pipeline trains one model on every sample in the samplesheet and uses it for all of them. Each sample is still preprocessed separately and in parallel. Inference and post-processing also stay per sample.

- Each training patch comes from a randomly chosen sample. `--dataset_weighting` sets the odds: `area` (default) by tissue area, which is the same as sampling uniformly over all the pooled tissue; `nuclei` by nucleus count; `uniform` gives every sample the same share.
- The model learns the union of the samples' gene panels, and each sample's genes are mapped onto it.
- Training starts once every sample is preprocessed. It uses one task named `joint_model`, so its outputs go to `<outdir>/joint_model/train/` and its checkpoint to `<outdir>/checkpoints/joint_model/`. No sample may be called `joint_model`.
- The training set is the whole samplesheet, including samples whose row supplies `model_weights` or `inference_results`. Handing finished work back on a later run therefore never retrains the joint model. Adding or removing a sample does.
- To skip training and reuse a finished joint model, pass its checkpoint as `--model_weights`, e.g. `<outdir>/joint_model/train/model_output/chkpoint.pt`. With `--resume_training true` the joint model continues from it instead. Every gene in the samples must be in that checkpoint's panel.
- `--train_gpus` and the training resources apply to the joint task as they do to per-sample training. Training on several samples needs more memory, roughly the sum of their `stdata.npz` sizes.

## Resuming

Add `-resume` to reuse every task that already finished. The pipeline caches tasks by input file size rather than modification time, so files that were copied or restaged on a shared filesystem still count as unchanged.

Training also copies its checkpoint to `<outdir>/checkpoints/<sample>/` after every attempt. When a training task is interrupted or preempted and retried, it continues from that checkpoint instead of starting over. Training and inference tasks are retried up to 10 times.

## Parallelism

| Parameter                 | Default | Meaning                                                                                     |
| ------------------------- | ------- | ------------------------------------------------------------------------------------------- |
| `--n_infer_workers`       | 16      | Inference tasks per sample. Each takes an equal share of the sample's boxes and needs a GPU |
| `--n_postprocess_workers` | 4       | Tasks per sample that map clusters onto nuclei                                              |
| `--train_gpus`            | 1       | GPUs per training task. Above 1, training uses DistributedDataParallel on one node          |

With `--train_gpus` above 1, `--batch_size` applies to each GPU, so the effective batch is `batch_size × train_gpus × grad_accum_steps`, and each epoch's patches are split across the GPUs. Inference always uses one GPU per task. The GPUs coordinate through a uniquely named file in the task's temp directory (`$TMPDIR`); set `EBBF_DDP_RDZV_DIR` to put it somewhere else.

Each sample moves on to post-processing as soon as its own inference tasks finish, without waiting for other samples.

## Parameters

### Inputs and stages

| Parameter             | Default | Meaning                                                                                                                                                  |
| --------------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--input`             |         | The samplesheet                                                                                                                                          |
| `--outdir`            |         | Results folder                                                                                                                                           |
| `--tissue_boundaries` |         | Shapefile, GeoJSON or GeoParquet of tissue polygons, used for every sample. Without it, each sample's tissue is found by DBSCAN on its nucleus centroids |
| `--model_weights`     |         | Checkpoint for samples without their own                                                                                                                 |
| `--resume_training`   | false   | Continue training from `--model_weights` instead of skipping training                                                                                    |
| `--drop_unknown_genes` | false | With `--resume_training`, train without genes that are not in the checkpoint's gene panel instead of failing |
| `--joint_training`    | false   | Train one model on every sample in the samplesheet instead of one per sample. See [Joint training](#joint-training)                                      |
| `--dataset_weighting` | `area`  | With `--joint_training`, how each training patch's sample is chosen: `area`, `nuclei` or `uniform`                                                       |
| `--preprocess_dir`    |         | Preprocessing outputs for samples without their own                                                                                                      |
| `--inference_results` |         | Inference shards for samples without their own                                                                                                           |
| `--conda_env_path`    |         | Existing conda environment for the `conda` profile                                                                                                       |

### Training and inference

The model and training settings are named after their keys in the EBB&Flow config, defined in [`src/ebbf/config.py`](../../src/ebbf/config.py). The pipeline writes them into the config each training and inference task uses.

| Parameter                                             | Default      | Config key                                                                                  |
| ----------------------------------------------------- | ------------ | ------------------------------------------------------------------------------------------- |
| `--experiment_name`                                   | `ebbf`       | `experiment_name`                                                                           |
| `--patch_size`, `--patch_padding`                     | 100, 10      | `data.patch_size`, `data.patch_padding`                                                     |
| `--max_tx`                                            | 32768        | `data.max_tx`                                                                               |
| `--dataset_size`                                      | 100000       | `data.dataset_size`                                                                         |
| `--min_nucs`                                          | 5            | `data.min_nucs`                                                                             |
| `--min_tx_factor`, `--max_tx_factor`                  | 0.75, 1.25   | `data.min_tx_factor`, `data.max_tx_factor`                                                  |
| `--oversample_tx_factor`                              | 1.5          | `data.oversample_tx_factor`                                                                 |
| `--max_nuc_dropout_prob`                              | 0.2          | `data.max_nuc_dropout_prob`                                                                 |
| `--triangle_dirichlet_scale`                          | 25.0         | `data.triangle_dirichlet_scale`                                                             |
| `--max_cell_expansion_factor`                         | 1.5          | `data.max_cell_expansion_factor`                                                            |
| `--max_noise_prob`, `--max_noise_scale`               | 0.15, 3.0    | `data.max_noise_prob`, `data.max_noise_scale`                                               |
| `--img_resolution`                                    | 128          | `model.img_resolution`                                                                      |
| `--in_channels`, `--model_channels`, `--out_channels` | 64, 128, 192 | `model.in_channels`, `model.model_channels`, `model.out_channels`                           |
| `--num_blocks`                                        | 2            | `model.num_blocks`                                                                          |
| `--attn_resolutions`                                  | `'32,16'`    | `model.attn_resolutions`                                                                    |
| `--channel_mult`                                      | `'1,2,2,4'`  | `model.channel_mult`                                                                        |
| `--channel_mult_emb`, `--channels_per_head`           | 4, 64        | `model.channel_mult_emb`, `model.channels_per_head`                                         |
| `--dropout`                                           | 0.1          | `model.dropout`                                                                             |
| `--nuc_channel_frac`                                  | 0.05         | `model.nuc_channel_frac`                                                                    |
| `--pred_noise`                                        | true         | `model.pred_noise`                                                                          |
| `--amp`                                               | null         | `model.amp` for training only: `bf16` autocasts the UNet backbone                           |
| `--lr`, `--clip_grad`                                 | 0.0001, 10.0 | `optim.lr`, `optim.clip_grad`                                                               |
| `--batch_size`                                        | 64           | `train.batch_size`, also the inference batch size                                           |
| `--n_epochs`                                          | 350          | `train.n_epochs`                                                                            |
| `--grad_accum_steps`                                  | 2            | `train.grad_accum_steps`                                                                    |
| `--time_skew`                                         | 2.0          | `train.time_skew`                                                                           |
| `--noise_scale_factor`                                | 1.0          | `train.noise_scale_factor`                                                                  |
| `--train_num_workers`                                 | 8            | `train.num_workers`, per GPU. Training requests `train_gpus × (train_num_workers + 2)` cpus |
| `--wandb_enabled`                                     | false        | `train.wandb_enabled`. Pass the key with `--wandb_api_key`                                  |
| `--infer_device`                                      | `auto`       | `infer.device`: `auto`, `cuda`, `mps` or `cpu`                                              |
| `--infer_atol`, `--infer_rtol`                        | 1e-5, 1e-5   | `infer.atol`, `infer.rtol`                                                                  |

Lists are written as comma-separated strings, as in `--attn_resolutions '32,16'`. Config keys not listed here keep the package defaults. Inference must use the model settings the weights were trained with, so keep the model parameters unchanged when passing `--model_weights` from another run.

### Post-processing and reporting

| Parameter            | Default | Meaning                                                            |
| -------------------- | ------- | ------------------------------------------------------------------ |
| `--cluster_distance` | 1.5     | Single-linkage distance for clustering final positions, in microns |
| `--reporting`        | true    | Write the comparison plots                                         |

Other post-processing options, such as `--cd_cutoff` and `--min_tx_count`, keep the `ebbf-postprocess` defaults. To change them, pass them as module arguments in a custom config.

```groovy
process {
    withName: 'EBBF_POSTPROCESS_MERGE' {
        ext.args = '--min_tx_count 100'
    }
}
```

## Running on a cluster

Training and inference tasks carry the `process_gpu` label, which requests GPUs whenever the executor is not `local`: `--train_gpus` for training and one for each inference task. On SLURM, that label also sets the MSKCC GPU partitions and node constraint. On another SLURM cluster, override them in a custom config. A `clusterOptions` override replaces the `--gres` request too, so keep `--train_gpus` in step with it.

```groovy
process {
    executor = 'slurm'
    withLabel: 'process_gpu' {
        queue          = 'gpu'
        clusterOptions = '--gres=gpu:1'
    }
}
```

## Custom resources

Pass a config file with `-c` to change resources, executors or module arguments.

```groovy
process {
    withName: 'EBBF_TRAIN|EBBF_TRAIN_JOINT' {
        memory = 64.GB
        time   = 72.h
    }
}
```

See the [Nextflow configuration documentation](https://www.nextflow.io/docs/latest/config.html) for everything a config file can set.
