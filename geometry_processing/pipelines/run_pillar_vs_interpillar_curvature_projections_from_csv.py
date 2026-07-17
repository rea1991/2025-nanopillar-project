import argparse
import csv
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
BASE_DIR = THIS_DIR.parents[1].resolve()

if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

import geometry_processing.helpers.pillar_vs_interpillar_curvature_projections as cproj


def infer_out_dir_from_csv(csv_path: Path) -> Path:
    """
    Example:
      REP3_mesh_pillar_pairs.csv
    -> REP3_mesh_pillar_pairs_curvature_projections
    """
    stem = csv_path.stem
    return csv_path.parent / f"{stem}_curvature_projections"


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the curvature-projection script over all mesh–curvature–pillar triplets listed in a CSV.\n\n"
            "The CSV is expected to have at least the columns:\n"
            "- mesh_path,\n"
            "- curvature_path,\n"
            "- pillar_path,\n"
            "where curvature_path or pillar_path can be 'NA' for unmatched meshes."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to a CSV file with columns 'mesh_path', 'curvature_path' and 'pillar_path'.",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for curvature-projection results. ",
    )

    parser.add_argument(
        "--curv-type",
        type=str,
        default="mean_curvature",
        choices=[
            "mean_curvature",
            "gauss_curvature",
            "min_curvature",
            "max_curvature",
            "shape_index",
            "curvedness",
        ],
        help="Type of curvature to use, forwarded to the curvature-projection script. " "Default: mean_curvature.",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="If set, enable debug mode in the curvature-projection script.",
    )

    return parser.parse_args()


def main() -> None:
    print("")
    args = parse_cli()

    csv_path: Path = args.csv
    if not csv_path.is_file():
        print(f"Error: CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    out_dir: Path = args.out_dir

    meshes: list[str] = []
    curvatures: list[str] = []
    pillars: list[str] = []

    with csv_path.open() as f:
        reader = csv.DictReader(f)
        required_cols = {"mesh_path", "curvature_path", "pillar_path"}
        if not required_cols.issubset(reader.fieldnames or []):
            print(
                f"Error: CSV must contain columns {', '.join(sorted(required_cols))}.",
                file=sys.stderr,
            )
            sys.exit(1)

        for row in reader:
            mesh_path = row["mesh_path"]
            curv_path = row["curvature_path"]
            pillar_path = row["pillar_path"]

            # Skip rows without curvature or without pillars
            if curv_path == "NA" or not curv_path.strip():
                print(f"Skipping (no curvature): {mesh_path}\n")
                continue
            if pillar_path == "NA" or not pillar_path.strip():
                print(f"Skipping (no pillars): {mesh_path}\n")
                continue

            meshes.append(mesh_path)
            curvatures.append(curv_path)
            pillars.append(pillar_path)

    if not meshes:
        print("Error: No valid (mesh, curvature, pillar) triplets found in CSV.", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    # We will store:
    #  1) triplets in order
    #  2) distances (avg_dist_1, avg_dist_2) for each triplet
    distances: list[tuple[str, str, str, float | None, float | None]] = []

    for mesh_path_str, curv_path_str, pillar_path_str in zip(meshes, curvatures, pillars):
        mesh_path = Path(mesh_path_str)
        curv_path = Path(curv_path_str)
        pillar_path = Path(pillar_path_str)

        print(f"Processing {mesh_path}...")
        nuc_name = mesh_path.parent.name  # e.g. "nuc1"
        group_name = pillar_path.stem.split("_nuc")[0]
        nuc_out_dir = out_dir / group_name / nuc_name
        if args.debug:
            (nuc_out_dir / "debug").mkdir(parents=True, exist_ok=True)
        else:
            nuc_out_dir.mkdir(parents=True, exist_ok=True)

        # Call the processing function and collect distances
        avg_dist_1, avg_dist_2 = cproj.process_one(
            mesh_path=mesh_path,
            curv_path=curv_path,
            pillar_coords_path=pillar_path,
            out_dir=nuc_out_dir,
            target_curvature=args.curv_type,
            debug=args.debug,
        )
        distances.append((mesh_path_str, curv_path_str, pillar_path_str, avg_dist_1, avg_dist_2))

    # After processing all triplets, write the two summary files
    triplets_file = out_dir / "triplets_processed.csv"
    distances_file = out_dir / "distances_summary.csv"

    # 1) Triplets file: only the paths, in order
    with triplets_file.open("w", newline="") as f_trip:
        writer = csv.writer(f_trip)
        writer.writerow(["mesh_path", "curvature_path", "pillar_path"])
        for mesh_path_str, curv_path_str, pillar_path_str in zip(meshes, curvatures, pillars):
            writer.writerow([mesh_path_str, curv_path_str, pillar_path_str])

    # 2) Distances file: paths + the two distances
    with distances_file.open("w", newline="") as f_dist:
        writer = csv.writer(f_dist)
        writer.writerow(
            [
                "mesh_path",
                "curvature_path",
                "pillar_path",
                "avg_dist_pillar_barycenters",
                "avg_dist_inter_pillars",
            ]
        )
        for mesh_path_str, curv_path_str, pillar_path_str, avg_dist_1, avg_dist_2 in distances:
            writer.writerow(
                [
                    mesh_path_str,
                    curv_path_str,
                    pillar_path_str,
                    "" if avg_dist_1 is None else f"{avg_dist_1:.6f}",
                    "" if avg_dist_2 is None else f"{avg_dist_2:.6f}",
                ]
            )

    print(f"\nWrote triplets list to: {triplets_file}")
    print(f"Wrote distances summary to: {distances_file}")


if __name__ == "__main__":
    main()
