import argparse
import logging
import pathlib
from typing import Optional, Tuple, Union

import numpy as np
import pyclesperanto as cle
import pymeshlab
from numpy.typing import NDArray
from scipy.spatial import cKDTree

use_gpu = True


def make_cli() -> argparse.ArgumentParser:
    def existing_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Coordinate file not found: {arg}")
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
        help="Path to the coordinate file, with columns in (Z,Y,X) order. Supported formats: .npy and .txt.",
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


def detect_boundary_points_from_label(
    label_arr: NDArray, return_interior: bool = False, use_gpu: bool = False
) -> Union[NDArray, Tuple[NDArray, NDArray]]:
    """
    Use pyclesperanto.detect_label_edges to find boundary voxels.
    Optionally, interior voxels are also returned.
    """
    if use_gpu:
        # Push to GPU
        label_cl = cle.push(label_arr)

        # Compute edges (object-side boundary)
        edges_cl = cle.detect_label_edges(label_cl)

        # Compute exterior shell: dilate object, subtract original
        object_mask_cl = cle.greater_constant(label_cl, scalar=0)

        # Ensure edges are restricted to object voxels (this removes any outside voxels)
        boundary_cl = cle.binary_and(edges_cl, object_mask_cl)

        # Interior (object without boundary) = object_mask AND (NOT boundary)
        not_boundary_cl = cle.binary_not(boundary_cl)
        interior_mask_cl = cle.binary_and(object_mask_cl, not_boundary_cl)

        # Pull results back to host
        boundary = cle.pull(boundary_cl)
        interior_mask = cle.pull(interior_mask_cl)

    else:
        edges = cle.detect_label_edges(label_arr)
        object_mask = cle.greater_constant(label_arr, scalar=0)
        boundary = cle.binary_and(edges, object_mask)
        interior_mask = object_mask & (boundary == 0)
    boundary_coords = np.argwhere(boundary > 0)

    if return_interior:
        interior_coords = np.argwhere(interior_mask > 0)
        return boundary_coords, interior_coords

    return boundary_coords


def orient_normals_using_interior_points(
    ms: pymeshlab.MeshSet, interior_points: NDArray[float], k_nearest: int = 1, use_mean_of_k: bool = False
) -> pymeshlab.MeshSet:
    """
    Orient vertex normals of the current mesh in `ms` so they point outward using known interior points.

    For each vertex S with normal n, we locate nearby interior point(s), denoted here by I, and compute
    v = I - S (which points inward). If dot(n, v) > 0 the normal points inward and is flipped.

    Parameters
    ----------
    ms: pymeshlab.MeshSet
        MeshSet whose current mesh is the point cloud with computed normals. You must call
        ms.compute_normal_for_point_clouds(...) before calling this.
    interior_points: NDArray[float]
        (M,3) array of points known to be inside the shape.
    k_nearest: int
        Number of nearest interior points to query for each surface vertex.
    use_mean_of_k: bool
        If True, it averages the k nearest interior points for each surface vertex before computing the
        vector-to-interior. If False, it uses only the single nearest among the k queried.

    Returns
    -------
    pymeshlab.MeshSet
        MeshSet whose current mesh is the original point cloud with corrected normals
    """
    mesh = ms.current_mesh()
    verts = mesh.vertex_matrix()
    normals = mesh.vertex_normal_matrix()
    oriented = normals.copy()

    # Build an index into the set of input points
    tree = cKDTree(interior_points)

    if k_nearest == 1 and not use_mean_of_k:
        dists, idxs = tree.query(verts, k=1)
        nearest_interior = interior_points[idxs]
    else:
        # Query k_nearest, then average (if requested) or pick the single nearest
        k = max(1, k_nearest)
        dists, idxs = tree.query(verts, k=k)
        # If k==1 shapes differ; force consistent shapes
        if k == 1:
            idxs = idxs.reshape(-1, 1)
        if use_mean_of_k:
            nearest_interior = interior_points[idxs].mean(axis=1)
        else:
            # Take the nearest among the k (first column)
            nearest_interior = interior_points[idxs[:, 0]]

    vec_to_interior = nearest_interior - verts  # points inward

    # Compute dot product between current normals and vec_to_interior
    dots = np.einsum("ij,ij->i", oriented, vec_to_interior)

    # Find which normals to flip and perform the flip
    flip_mask = dots > 0.0
    oriented[flip_mask] *= -1.0

    # Delete current mesh and define a new mesh with the original point cloud but corrected normals
    new_mesh = pymeshlab.Mesh(vertex_matrix=verts, v_normals_matrix=oriented)
    ms.delete_current_mesh()
    ms.add_mesh(new_mesh)

    return ms


def save_points(points: NDArray, out_path: pathlib.Path, fmt: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, points, fmt=fmt, delimiter=" ")


if __name__ == "__main__":

    # Create the CLI parser
    args = vars(make_cli().parse_args())

    setup_logging(logging.DEBUG if args["verbose"] else logging.INFO)

    output_path = args["output_folder"] / pathlib.Path("surface")

    # Load triplets of coordinates representing the nucleus
    pts = load_coords(args["coords"], delimiter=None, dtype="float")

    # Compute voxel indices
    pts_mins = pts.min(axis=0)
    pts_step_sizes = np.array(
        [
            np.unique(pts[:, 0])[1] - np.unique(pts[:, 0])[0],
            np.unique(pts[:, 1])[1] - np.unique(pts[:, 1])[0],
            np.unique(pts[:, 2])[1] - np.unique(pts[:, 2])[0],
        ]
    )
    pts_ids = ((pts - pts_mins) / pts_step_sizes).astype(int)

    # Extract boundary
    binary_label = coords_to_binary_label(pts_ids)
    bpts, ipts = detect_boundary_points_from_label(binary_label, return_interior=True, use_gpu=use_gpu)

    # Save resulting points
    save_points(pts, args["output_folder"] / "original_pts.txt", fmt="%f")
    save_points(bpts, args["output_folder"] / "boundary_pts.txt", fmt="%f")
    save_points(ipts, args["output_folder"] / "interior_pts.txt", fmt="%f")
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
    ms = orient_normals_using_interior_points(ms, ipts, k_nearest=1, use_mean_of_k=True)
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
