// Convert 10x Atera onboard-analysis output (experiment.spatial + *.zarr.zip, no
// parquet files) to a SpatialData zarr, the format every later step reads.
process EBBF_CONVERT_ATERA {
    tag "$meta.id"
    label 'process_high'

    input:
    tuple val(meta), path(atera_dir)

    output:
    tuple val(meta), path("${meta.id}.zarr"), emit: zarr
    path "versions.yml"                     , emit: versions

    script:
    def args = task.ext.args ?: ''
    // python -m rather than the ebbf-convert-atera entry point, so an editable install
    // made before this command existed still runs it
    """
    python -m ebbf.cli.convert_atera \\
        ${atera_dir} \\
        ${meta.id}.zarr \\
        --threads ${task.cpus} \\
        ${args}

    cat <<-END_VERSIONS > versions.yml
"${task.process}":
    ebbf: \$(python -c "import ebbf; print(ebbf.__version__)" 2>/dev/null || echo "1.0.0")
END_VERSIONS
    """
}
