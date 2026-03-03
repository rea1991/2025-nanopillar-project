import argparse
import os
import pathlib
import sys

import numpy as np
import pymeshlab
from numpy.typing import NDArray

THIS_DIR = os.path.dirname(__file__)
COLORMAP_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "utils"))
sys.path.append(COLORMAP_DIR)
from meshlab_colormap import _apply_ramp, color_ramp_array

CURVATURE_IDX = {
    "mean": 0,
    "gauss": 1,
    "kmin": 2,
    "kmax": 3,
    "shape_index": 4,
    "curvedness": 5,
}


def make_cli() -> argparse.ArgumentParser:
    def existing_mesh_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Mesh file not found: {arg}")
        if p.suffix.lower() not in (".ply", ".obj", ".stl"):
            raise argparse.ArgumentTypeError(f"Mesh file '{arg}' must have a .ply, .obj or .stl extension.")
        return p

    def existing_curv_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Curvature file not found: {arg}")
        if p.suffix.lower() != ".npy":
            raise argparse.ArgumentTypeError(f"Curvature file '{arg}' must have a .npy extension.")
        return p

    def output_mesh_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if p.suffix.lower() != ".ply":
            raise argparse.ArgumentTypeError(f"Output file '{arg}' must have a .ply extension.")
        if p.parent and not p.parent.exists():
            raise argparse.ArgumentTypeError(f"Output directory does not exist: {p.parent}")
        return p

    cli = argparse.ArgumentParser(description="Apply colors to an input mesh based on curvature data (.npy).")

    cli.add_argument(
        "--mesh",
        required=True,
        type=existing_mesh_file,
        help="Input geometry-only mesh (e.g. .ply, .obj, .stl).",
    )
    cli.add_argument(
        "--curv",
        required=True,
        type=existing_curv_file,
        help="Curvature matrix (.npy), shape (N_vertices, 6).",
    )
    cli.add_argument(
        "--type",
        required=True,
        choices=list(CURVATURE_IDX.keys()),
        help=("Type of curvature to visualize. Possible choices: mean, gauss, kmin, kmax, shape_index, curvedness."),
    )
    cli.add_argument(
        "--out",
        required=True,
        type=output_mesh_file,
        help="Output colored mesh (.ply).",
    )

    return cli


def main():
    parser = make_cli()
    args = parser.parse_args()

    # Load curvature matrix: shape (N_vertices, 6)
    curv_matrix = np.load(args.curv)
    col_idx = CURVATURE_IDX[args.type]
    curvature = curv_matrix[:, col_idx]

    # Load mesh geometry
    ms_in = pymeshlab.MeshSet()
    ms_in.load_new_mesh(str(args.mesh))
    mesh_in = ms_in.current_mesh()
    v = mesh_in.vertex_matrix()
    f = mesh_in.face_matrix()

    # Check coherency
    if v.shape[0] != curvature.shape[0]:
        raise ValueError(
            f"Vertex count mismatch: mesh has {v.shape[0]} vertices, "
            f"curvature array has {curvature.shape[0]} values."
        )

    # MeshLab-style RGBA colors in uint8 [0,255]
    rgba_u8 = color_ramp_array(curvature)  # (N,4), uint8

    # Convert to float64 [0,1] as expected by pymeshlab
    v_color_matrix = rgba_u8.astype(np.float64) / 255.0

    # Create a new mesh with vertex colors (note the keyword and 4 channels)
    mesh_colored = pymeshlab.Mesh(vertex_matrix=v, face_matrix=f, v_color_matrix=v_color_matrix)

    ms_out = pymeshlab.MeshSet()
    ms_out.add_mesh(mesh_colored, "colored_mesh")

    ms_out.save_current_mesh(str(args.out))
    print(f"Saved MeshLab-colored mesh to {args.out}")


if __name__ == "__main__":
    main()
