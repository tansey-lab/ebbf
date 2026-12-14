process EBBF_REPORTING {
    tag "$meta.id"
    label 'process_high'

    input:
    // checkpoint is [] for samples that reuse inference shards (no model in this run);
    // the training-loss plot is then skipped.
    tuple val(meta), path(anndata_file), path(ebbf_parquet), path(zarr_dir), path(checkpoint)

    output:
    // one file per plot: PDF by default, PNG with ext.args '--plot_format png'
    tuple val(meta), path("[0-9][0-9]_*.{pdf,png}"), emit: plots
    tuple val(meta), path("report.pdf"), emit: report
    path "versions.yml"                , emit: versions

    script:
    def args = task.ext.args ?: ''
    def checkpoint_arg = checkpoint ? "--checkpoint ${checkpoint}" : ''
    """
    ebbf-reporting \\
        ${anndata_file} \\
        --ebbf_tx ${ebbf_parquet} \\
        --xenium_dir ${zarr_dir} \\
        ${checkpoint_arg} \\
        --output_dir . \\
        ${args}

    cat <<-END_VERSIONS > versions.yml
"${task.process}":
    ebbf: \$(python -c "import ebbf; print(ebbf.__version__)" 2>/dev/null || echo "1.0.0")
END_VERSIONS
    """
}
