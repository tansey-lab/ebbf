import argparse
import logging

from ebbf.compat import get_num_cpus
from ebbf.data.atera import convert_atera_to_spatialdata


def main():
    parser = argparse.ArgumentParser(
        description="Convert a 10x Atera output directory (experiment.spatial + *.zarr.zip) "
        "to a SpatialData zarr directory that the EBBF pipeline reads"
    )
    parser.add_argument("atera_dir", type=str, help="Atera onboard-analysis output directory")
    parser.add_argument("output", type=str, help="Output SpatialData zarr directory")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Threads for reading and writing transcripts (default: available CPUs)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )
    convert_atera_to_spatialdata(
        args.atera_dir,
        args.output,
        n_threads=args.threads or get_num_cpus(),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
