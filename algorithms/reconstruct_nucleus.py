import argparse
import logging
import pathlib
from typing import Optional

import numpy as np
import pymeshlab
from numpy.typing import NDArray


def make_cli() -> argparse.ArgumentParser:
    def existing_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Voxel coordinate file not found: {arg}")
        if p.suffix.lower() not in (".npy", ".txt"):
            raise argparse.ArgumentTypeError(f"File '{arg}' must have a .npy or .txt extension.")
        return p

    def valid_folder(arg: str) -> pathlib.Path:
        """
        Validates that the provided argument is an existing writable folder.
        """
        folder = pathlib.Path(arg)
        if folder.exists() and folder.is_dir():
            return folder
        raise NotADirectoryError(arg)

    cli = argparse.ArgumentParser(
        description="The script reads a TXT file of triplets (assumed to represent boundary points of a certain "
        "object, e.g., a cell nucleus). It outputs two surface approximations, corresponding to the two orientations "
        "of the estimated normal vectors."
    )

    cli.add_argument(
        "coords",
        type=existing_file,
        help="Path to voxel coordinates in (Z,Y,X) order. Supported formats: .npy and .txt.",
    )

    cli.add_argument(
        "--output-folder",
        type=valid_folder,
        default=pathlib.Path.cwd(),
        help="Path to the output folder, where results will be saved.\n"
        "when not specified, the output will be saved in current working directory.",
    )

    cli.add_argument("--verbose", default=False, action="store_true", help="Verbose logging (DEBUG)")

    return cli


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_coords(path: pathlib.Path, delimiter: Optional[str], dtype: Optional[str]) -> NDArray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path).astype(dtype=dtype)
    return np.loadtxt(path, delimiter=delimiter).astype(dtype=dtype)


if __name__ == "__main__":

    # Create the CLI parser
    args = vars(make_cli().parse_args())

    setup_logging(logging.DEBUG if args["verbose"] else logging.INFO)

    output_path = str(args["output_folder"] / pathlib.Path("surface"))

    pts = load_coords(args["coords"], delimiter=None, dtype="float")

    logging.info("Loaded points array shape: %s", pts.shape)

    # MeshSet class: https://pymeshlab.readthedocs.io/en/latest/classes/meshset.html
    # Mesh class: https://pymeshlab.readthedocs.io/en/latest/classes/mesh.html#pmeshlab.Mesh
    m = pymeshlab.Mesh(vertex_matrix=pts)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(m)

    k_neighbors = 10
    smooth_iter = 0
    logging.info("Computing normals (k=%d, smoothiter=%d)...", k_neighbors, smooth_iter)
    ms.compute_normal_for_point_clouds(k=k_neighbors, smoothiter=smooth_iter)
    normals_m1 = ms.current_mesh().vertex_normal_matrix()
    logging.debug("Normals shape: %s", normals_m1.shape)
    logging.info("Running screened Poisson surface reconstruction...")
    ms.generate_surface_reconstruction_screened_poisson()
    logging.info("Computing principal curvature directions per vertex...")
    # ms.compute_curvature_principal_directions_per_vertex(method=4, curvcolormethod=1)
    ms.compute_curvature_principal_directions_per_vertex(
        method=4, curvcolormethod=0, scale=pymeshlab.PercentageValue(2.5)
    )
    logging.info("Saving output mesh to %s", f"{output_path}-mean_curv.ply")
    ms.save_current_mesh(f"{output_path}-mean_curv.ply")
    ms.compute_curvature_principal_directions_per_vertex(
        method=4, curvcolormethod=1, scale=pymeshlab.PercentageValue(2.5)
    )
    logging.info("Saving output mesh to %s", f"{output_path}-gauss_curv.ply")
    ms.save_current_mesh(f"{output_path}-gauss_curv.ply")
    ms.compute_curvature_principal_directions_per_vertex(
        method=4, curvcolormethod=2, scale=pymeshlab.PercentageValue(2.5)
    )
    logging.info("Saving output mesh to %s", f"{output_path}-min_curv.ply")
    ms.save_current_mesh(f"{output_path}-min_curv.ply")
    ms.compute_curvature_principal_directions_per_vertex(
        method=4, curvcolormethod=3, scale=pymeshlab.PercentageValue(2.5)
    )
    logging.info("Saving output mesh to %s", f"{output_path}-max_curv.ply")
    ms.save_current_mesh(f"{output_path}-max_curv.ply")
    ms.compute_curvature_principal_directions_per_vertex(
        method=4, curvcolormethod=4, scale=pymeshlab.PercentageValue(2.5)
    )
    logging.info("Saving output mesh to %s", f"{output_path}-shape_index.ply")
    ms.save_current_mesh(f"{output_path}-shape_index.ply")
    ms.compute_curvature_principal_directions_per_vertex(
        method=4, curvcolormethod=5, scale=pymeshlab.PercentageValue(2.5)
    )
    logging.info("Saving output mesh to %s", f"{output_path}-curvedness.ply")
    ms.save_current_mesh(f"{output_path}-curvedness.ply")
    logging.info("Done.")
