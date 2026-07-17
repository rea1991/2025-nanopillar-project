import argparse
import csv

# Import the CLI of quantify_pillar_nucleus_proximity
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
BASE_DIR = THIS_DIR.parents[1].resolve()

if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

DATA_DIR = BASE_DIR / "data"

import geometry_processing.helpers.quantify_pillar_nucleus_proximity as qpnp


def infer_out_dir_from_csv(csv_path: Path) -> Path:
    """
    Example:
      REP2_6h_1000nm_2umpitch_mesh_pillar_pairs.csv
    -> REP2_6h_1000nm_2umpitch_pillar_proximity
    """
    stem = csv_path.stem
    return csv_path.parent / f"{stem}_pillar_proximity"


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run quantify_pillar_nucleus_proximity.py over all mesh–pillar pairs listed in a CSV.\n\n"
            "The CSV is expected to have at least the columns:\n"
            "  mesh_path,pillar_path\n"
            "where pillar_path can be 'NA' for unmatched meshes."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to a CSV file with columns 'mesh_path' and 'pillar_path'.",
    )

    parser.add_argument(
        "--out-dir", type=Path, required=True, help=("Output directory for quantify_pillar_nucleus_proximity results. ")
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for pillar proximity ratio (passed through to quantify_pillar_nucleus_proximity.py). "
        "Default: 0.5",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_cli()

    csv_path: Path = args.csv
    if not csv_path.is_file():
        print(f"Error: CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    out_dir: Path
    if args.out_dir is None:
        out_dir = infer_out_dir_from_csv(csv_path)
    else:
        out_dir = args.out_dir

    meshes: list[str] = []
    pillars: list[str] = []

    with csv_path.open() as f:
        reader = csv.DictReader(f)
        if "mesh_path" not in reader.fieldnames or "pillar_path" not in reader.fieldnames:
            print("Error: CSV must contain columns 'mesh_path' and 'pillar_path'.", file=sys.stderr)
            sys.exit(1)

        for row in reader:
            mesh_path = row["mesh_path"]
            pillar_path = row["pillar_path"]

            # Skip rows without a pillar file
            if pillar_path == "NA" or not pillar_path.strip():
                print(f"Skipping (no pillars): {mesh_path}")
                continue

            meshes.append(mesh_path)
            pillars.append(pillar_path)

    if not meshes:
        print("Error: No valid (mesh, pillar) pairs found in CSV.", file=sys.stderr)
        sys.exit(1)

    # Build argv for quantify_pillar_nucleus_proximity.py
    argv = ["prog"]  # dummy script name
    argv += ["--mesh", *meshes]
    argv += ["--pillar-coords", *pillars]
    argv += ["--out-dir", str(out_dir)]
    argv += ["--threshold", str(args.threshold)]
    argv += ["--debug"]

    # Call quantify_pillar_nucleus_proximity.main() with synthesized CLI args
    sys.argv = argv
    qpnp.main()


if __name__ == "__main__":
    main()
