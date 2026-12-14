import argparse

from ebbf.inference.reporting import reporting
from ebbf.logging_config import setup_logging


def main():
    parser = argparse.ArgumentParser(
        description="Write static plots (one PDF per plot + report.pdf) comparing EBBF with the "
        "platform's default segmentation"
    )
    parser.add_argument("anndata", type=str, help="EBBF AnnData from post-processing (ebbf.h5ad)")
    parser.add_argument(
        "--ebbf_tx",
        type=str,
        required=True,
        help="EBBF transcript table from post-processing (ebbf.parquet)",
    )
    parser.add_argument(
        "--xenium_dir",
        type=str,
        required=True,
        help="Platform output (Xenium directory or SpatialData zarr); its transcripts give "
        "the default-segmentation cell of each transcript",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Training checkpoint (chkpoint.pt) or loss_history.csv, for the loss curves",
    )
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory (default: .)")
    parser.add_argument(
        "--n_jaccard_cells",
        type=int,
        default=20_000,
        help="Nuclear-anchored cells sampled for the Jaccard density (default: 20000)",
    )
    parser.add_argument(
        "--n_cluster_cells",
        type=int,
        default=30_000,
        help="Nuclear-anchored cells sampled for Leiden clustering (default: 30000)",
    )
    parser.add_argument(
        "--leiden_resolution", type=float, default=1.0, help="Leiden resolution (default: 1.0)"
    )
    parser.add_argument(
        "--n_markers",
        type=int,
        default=5,
        help="Marker genes per cluster used for contamination (default: 5)",
    )
    parser.add_argument(
        "--min_gene_tx",
        type=int,
        default=100,
        help="Genes with fewer transcripts are left out of the per-gene %% plots (default: 100)",
    )
    parser.add_argument(
        "--min_cell_tx",
        type=int,
        default=10,
        help="Clustered cells need this many transcripts in both segmentations (default: 10)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument(
        "--plot_format",
        choices=["pdf", "png"],
        default="pdf",
        help="File format of each plot; report.pdf is always written (default: pdf)",
    )
    args = parser.parse_args()

    setup_logging()
    reporting(
        anndata_fname=args.anndata,
        ebbf_tx_fname=args.ebbf_tx,
        xenium_dir=args.xenium_dir,
        output_dir=args.output_dir,
        checkpoint_fname=args.checkpoint,
        n_jaccard_cells=args.n_jaccard_cells,
        n_cluster_cells=args.n_cluster_cells,
        leiden_resolution=args.leiden_resolution,
        n_markers=args.n_markers,
        min_gene_tx=args.min_gene_tx,
        min_cell_tx=args.min_cell_tx,
        seed=args.seed,
        plot_format=args.plot_format,
    )
