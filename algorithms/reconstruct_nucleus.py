import argparse
import logging
import pathlib
from typing import Optional

import numpy as np
import pyclesperanto as cle
import pymeshlab
from numpy.typing import NDArray

use_gpu = True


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


def coords_to_binary_label(coords: NDArray) -> NDArray:
    """
    Convert coords (N,3) to a binary label (assumption: coords ordering is (Z, Y, X)).
    """
    shape = tuple((np.max(coords, axis=0) + 1).tolist())
    label = np.zeros(shape)

    z, y, x = coords.T
    if ((z < 0) | (y < 0) | (x < 0) | (z >= shape[0]) | (y >= shape[1]) | (x >= shape[2])).any():
        raise IndexError("Some coordinates lie outside the target image shape.")
    label[z, y, x] = 1
    return label


def detect_boundary_points_from_label(label_arr: NDArray, use_gpu: bool = False) -> NDArray:
    """
    Use pyclesperanto.detect_label_edges to find boundary voxels.
    Returns coordinates as (N, 3) array with ordering (Z, Y, X).
    """
    if use_gpu:
        # Compute edges (object-side boundary)
        label_cl = cle.push(label_arr)
        edges_cl = cle.detect_label_edges(label_cl)

        # Compute exterior shell: dilate object, subtract original
        object_mask_cl = cle.greater_constant(label_cl, scalar=0)

        # Ensure edges are restricted to object voxels (this removes any outside voxels)
        interior_edges_cl = cle.binary_and(edges_cl, object_mask_cl)
        interior_edges = cle.pull(interior_edges_cl)

    else:
        edges = cle.detect_label_edges(label_arr)
        object_mask = cle.greater_constant(label_arr, scalar=0)
        interior_edges = cle.binary_and(edges, object_mask)
    coords = np.argwhere(interior_edges > 0)
    return coords


def save_points(points: NDArray, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, points, fmt="%d", delimiter=" ")


if __name__ == "__main__":

    # Create the CLI parser
    args = vars(make_cli().parse_args())

    setup_logging(logging.DEBUG if args["verbose"] else logging.INFO)

    output_path = args["output_folder"] / pathlib.Path("surface")

    # Load voxel coordinates representing the nucleus
    pts = load_coords(args["coords"], delimiter=None, dtype="int")

    # Extract boundary
    binary_label = coords_to_binary_label(pts)
    bpts = detect_boundary_points_from_label(binary_label, use_gpu=use_gpu)
    save_points(bpts, args["output_folder"] / "boundary_voxels.txt")

    logging.info("Loaded points array shape: %s", pts.shape)

    # MeshSet class: https://pymeshlab.readthedocs.io/en/latest/classes/meshset.html
    # Mesh class: https://pymeshlab.readthedocs.io/en/latest/classes/mesh.html#pmeshlab.Mesh
    m = pymeshlab.Mesh(vertex_matrix=bpts)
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
