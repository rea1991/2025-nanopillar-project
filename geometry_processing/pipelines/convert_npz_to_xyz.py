import argparse
from pathlib import Path

import numpy as np


def npz_to_xyz(npz_path: Path, out_xyz_path: Path) -> None:
    """
    Load a NPZ of pillar coordinates and save all pillar points as pillars.xyz.
    Assumes each array in the NPZ is of shape (N_points, 3).
    """
    data = np.load(npz_path)
    # Concatenate all arrays inside the npz
    pillars = []
    for key in data.files:
        arr = data[key]
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"{npz_path}: array '{key}' is not of shape (N, 3)")
        pillars.append(arr)
    if not pillars:
        raise ValueError(f"{npz_path}: contains no arrays")
    pillars = np.vstack(pillars)

    out_xyz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_xyz_path, pillars)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert .npz pillar coordinate files to .xyz files. "
        "It loops over three subfolders: '2umpitch', '3umpitch', '4umpitch'. "
        "This script is meant to be part of a pipeline, as it assumes a certain folder structure."
    )
    parser.add_argument(
        "--coords-root",
        type=Path,
        required=True,
        help="Root directory containing the folders '2umpitch', '3umpitch', '4umpitch', "
        "each of which contains pillar coordinate .npz files. "
        "\nExample: REP1/coordinate_files/pillars/6h/1000nm",
    )
    parser.add_argument(
        "--recon-root",
        type=Path,
        required=True,
        help="Root directory where output files will be stored.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coords_root: Path = args.coords_root
    recon_root: Path = args.recon_root

    for pitch_dir in ["2umpitch", "3umpitch", "4umpitch"]:
        in_pitch_dir = coords_root / pitch_dir

        if not in_pitch_dir.is_dir():
            continue

        for npz_path in sorted(in_pitch_dir.glob("*.npz")):

            print(npz_path)

            stem = npz_path.stem  # without .npz
            # Remove the trailing '_pillar_physical_coords'
            suffix = "_pillar_physical_coords"
            if not stem.endswith(suffix):
                print(f"Skipping {npz_path} (unexpected name)")
                continue
            base = stem[: -len(suffix)]

            # base = "260121_..._2umpitch_Z_stack1_nuc1"
            # split into experiment part and nucleus part
            # experiment_dir = "260121_..._2umpitch_Z_stack1"
            # nuc_dir = "nuc1"
            parts = base.split("_")
            if "nuc" not in parts[-1]:
                print(f"Skipping {npz_path} (cannot parse nucleus from '{base}')")
                continue
            nuc_dir = parts[-1]
            experiment_dir = "_".join(parts[:-1])

            out_dir = recon_root / pitch_dir / experiment_dir / nuc_dir
            out_xyz_path = out_dir / "pillars.xyz"

            print(f"Processing {npz_path} -> {out_xyz_path}\n")
            npz_to_xyz(npz_path, out_xyz_path)


if __name__ == "__main__":
    main()
