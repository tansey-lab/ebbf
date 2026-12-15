# EBB&Flow Nextflow pipeline

This pipeline runs [EBB&Flow](../README.md) transcript-to-cell assignment on every sample in a samplesheet. For each sample it runs these steps.

1. **Preprocess** (`ebbf-preprocess`). Fits an ellipse to each nucleus, counts its genes and tiles the tissue with boxes.
2. **Train** (`ebbf-train`). Trains a model on the sample's own nuclei. Skipped when the sample comes with weights.
3. **Infer** (`ebbf-infer`). Carries every transcript along the learned flow, split over `--n_infer_workers` parallel GPU tasks.
4. **Post-process** (`ebbf-postprocess prepare`, `map` and `merge`). Drops noise, clusters final positions, maps clusters onto nuclei and writes the transcript table and the cell-by-gene matrix. The mapping is split over `--n_postprocess_workers` tasks.
5. **Boundaries** (`ebbf-build-boundaries`). Draws a polygon around each cluster of transcripts.
6. **Reporting** (`ebbf-reporting`). Writes static plots (one PDF per plot plus a combined `report.pdf`) comparing EBB&Flow with the platform segmentation. Turn off with `--reporting false`.

## Quick start

The pipeline needs [Nextflow](https://www.nextflow.io/) 25.04 or later and one of Docker, Singularity, Apptainer, Podman or conda. Write a samplesheet with one row per sample. Each `zarr_dir` is a Xenium Ranger output directory or a SpatialData zarr, as described under [Input data](../README.md#input-data).

```csv
sample,zarr_dir
lung_1,/data/xenium/lung_1
lung_2,/data/spatialdata/lung_2.zarr
```

Then run the pipeline from a clone of the repository.

```bash
git clone https://github.com/tansey-lab/ebbf.git
nextflow run ebbf/nextflow/main.nf \
    --input samplesheet.csv \
    --outdir results \
    -profile docker
```

Add `test` to the profile, as in `-profile test,docker`, for a one-epoch run that checks the setup end to end.

## Documentation

- [Usage](docs/usage.md) covers the samplesheet, profiles, reusing finished steps, resuming, parallelism, the training parameters and running on a cluster.
- [Output](docs/output.md) describes every file the pipeline writes.

Run `nextflow run ebbf/nextflow/main.nf --help` for the parameters checked by the pipeline schema.

## Credits

The pipeline was written by Jeffrey F. Quinn and Christopher Tosh in the Tansey Lab at Memorial Sloan Kettering Cancer Center. It was built from the [nf-core](https://nf-co.re/) template.

## Citation

If you use EBB&Flow, please cite the preprint.

> Tosh C, Quinn JF, Data Science TeamLab, Tansey W. Flow matching-based transcript assignment with EBB&Flow. bioRxiv (2026).

[`CITATIONS.md`](CITATIONS.md) lists the tools the pipeline relies on.
