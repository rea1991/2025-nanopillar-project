import argparse
import os
import pathlib
import sys
from typing import Optional, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pymeshlab
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

THIS_DIR = os.path.dirname(__file__)
UTILS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "utils"))
sys.path.append(UTILS_DIR)
import linear_algebra
import meshlab_colormap
import parse_filenames

CURVATURE_IDX = {
    "mean_curvature": 0,
    "gauss_curvature": 1,
    "min_curvature": 2,
    "max_curvature": 3,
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

    def existing_pillar_coords_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Pillar coordinates file not found: {arg}")
        if p.suffix.lower() != ".npz":
            raise argparse.ArgumentTypeError(f"Pillar coordinates file '{arg}' must have a .npz extension.")
        return p

    def existing_output_dir(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Output directory does not exist: {arg}")
        if not p.is_dir():
            raise argparse.ArgumentTypeError(f"Output path is not a directory: {arg}")
        return p

    cli = argparse.ArgumentParser(
        description=("Compute average projection of curvature values, around and away from pillar coordinates.")
    )

    cli.add_argument(
        "--mesh",
        required=True,
        type=existing_mesh_file,
        help="Input surface mesh (accepted formats: .ply, .obj, .stl).",
    )
    cli.add_argument(
        "--curv-values",
        required=True,
        type=existing_curv_file,
        help="Curvature matrix in .npy format.",
    )
    cli.add_argument(
        "--pillar-coords",
        required=True,
        type=existing_pillar_coords_file,
        help="Pillar coordinates file in .npz format, e.g., *_pillar_physical_coords.npz.",
    )
    cli.add_argument(
        "--curv-type",
        required=True,
        choices=list(CURVATURE_IDX.keys()),
        help=(
            "Type of curvature to visualize. Possible choices: mean_curvature, gauss_curvature, "
            "min_curvature, max_curvature, shape_index, curvedness."
        ),
    )
    cli.add_argument(
        "--out-dir",
        required=True,
        type=pathlib.Path,
        help="Output directory where results will be stored.\n"
        "If the specified folder does not already exist, it will be created.",
    )

    return cli


def points_within_epsilon(p1: NDArray[float], p2: NDArray[float], epsilon: float) -> NDArray[bool]:
    """
    Return a boolean mask indicating which points in A lie within distance epsilon of any point in B.

    Parameters
    ----------
    p1: NDArray[float]
        Array of 3D points
    p2: NDArray[float]
        Array of 3D points
    epsilon : float
        Distance threshold. A point in p1 is considered "in" p2 if its Euclidean distance
        to any point in p2 is <= epsilon.

    Returns
    -------
    NDArray[bool]
        Boolean mask where True means the corresponding point in p1 has at least
        one neighbor in p2 within distance epsilon.
    """

    assert p1.ndim == 2 and p1.shape[1] == 3
    assert p2.ndim == 2 and p2.shape[1] == 3

    if len(p1) == 0:
        return np.zeros(len(p1), dtype=bool)
    if len(p2) == 0:
        return np.zeros(len(p2), dtype=bool)

    # kd-tree for quick nearest-neighbor lookup
    tree = cKDTree(p2)

    # Find all points in A within distance r of point(s) B
    neighbors = tree.query_ball_point(p1, r=epsilon, return_length=False)  # list of lists

    return np.array([len(nb) > 0 for nb in neighbors], dtype=bool)


def plot_meshlab_projection(
    proj: NDArray[float],
    curvs: NDArray[float],
    cmap_full_data_range: Optional[bool] = True,
    plo: Optional[float] = 10.0,
    phi: Optional[float] = 90.0,
) -> Tuple[NDArray[float], matplotlib.colorizer.ScalarMappable, str]:
    """
    Compute a MeshLab-style RGBA projection and the corresponding mappable.

    Parameters
    ----------
    proj: NDArray[float]
        2D array to be mapped to RGBA colors (e.g., the projection/image to show).
    curvs: NDArray[float]
        1D or flat array of scalar values used to compute percentiles and the full data range for the colormap
        normalization.
    cmap_full_data_range: bool, optional
        If True, build a composite colormap over the full data range of ``curvs``, with red/blue clamping outside
        the [``plo``, ``phi``] percentiles. If False, use only the interior ramp corresponding to [``minq``, ``maxq``]
        (the percentile cutoffs).
    plo: float, optional
        Lower percentile (in [0, 100]) used for clipping and for the lower cutoff of the interior ramp.
    phi: float, optional
        Upper percentile (in [0, 100]) used for clipping and for the upper cutoff of the interior ramp.

    Returns
    -------
    rgba_proj: NDArray[float]
        The projection mapped to RGBA colors.
    mappable: matplotlib.cm.ScalarMappable
        A ScalarMappable configured with the appropriate colormap and normalization; can be passed to ``plt.colorbar``.
    cbar_text : str
        Descriptive label for the colorbar, indicating how values relate to the chosen percentiles.
    """

    # 1) Base MeshLab ramp
    meshlab_cmap = meshlab_colormap.get_meshlab_cmap()

    # 2) Compute percentile-based clipping range from curvs
    minq = float(np.percentile(curvs, plo))
    maxq = float(np.percentile(curvs, phi))

    # Use color_ramp_array to produce the RGBA image with clamping
    rgba_proj = meshlab_colormap.color_ramp_array(
        proj,
        minq=minq,
        maxq=maxq,
        percentile_clip=(plo, phi),
    )

    # 3) Colormap and normalization for the colorbar
    if cmap_full_data_range:
        # Global range
        data_min = float(np.min(curvs))
        data_max = float(np.max(curvs))

        # Positions (0–1) of the percentile cutoffs within the full range
        pos_minq = (minq - data_min) / (data_max - data_min)
        pos_maxq = (maxq - data_min) / (data_max - data_min)

        # Map t = 0, 0.25, 0.5, 0.75, 1 into [pos_minq, pos_maxq]
        t_knots = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        pos_knots = pos_minq + t_knots * (pos_maxq - pos_minq)
        colors_knots = [meshlab_cmap(t) for t in t_knots]

        # Build full-range colormap
        cmap_points = []
        cmap_points.append((0.0, (1.0, 0.0, 0.0, 1.0)))  # solid red bottom
        cmap_points.append((pos_minq, (1.0, 0.0, 0.0, 1.0)))  # red at the lower cutoff
        for x, c in zip(pos_knots, colors_knots):
            cmap_points.append((x, c))
        cmap_points.append((pos_maxq, (0.0, 0.0, 1.0, 1.0)))  # blue at the upper cutoff
        cmap_points.append((1.0, (0.0, 0.0, 1.0, 1.0)))  # solid blue top
        cmap = LinearSegmentedColormap.from_list("meshlab_full", cmap_points)
        norm = Normalize(vmin=data_min, vmax=data_max)
        cbar_text = f"Scalar values (red: <{plo:.0f}th pctile, blue: >{phi:.0f}th pctile)"
    else:
        # Only interior ramp [minq, maxq]
        cmap = meshlab_cmap
        norm = Normalize(vmin=minq, vmax=maxq)
        cbar_text = f"Scalar values [{plo:.0f}–{phi:.0f}th pctile]"

    # 4) Colorbar attached to this axes
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])  # needed for some backends

    return rgba_proj, mappable, cbar_text


def project_neighborhood(verts_in_roi, cols_in, roi_length, roi_height, npix_x=10, npix_y=10, fill_value=-10):

    cols = np.asarray(cols_in, dtype=float)

    # Make cols 2D: (N,) -> (N, 1)
    if cols.ndim == 1:
        cols = cols[:, None]

    assert verts_in_roi.shape[0] == cols.shape[0]
    n_channels = cols.shape[1]

    # Pixel size
    px_size_x = roi_length / float(npix_x)
    px_size_y = roi_height / float(npix_y)

    # Continuous pixel coordinates (0..n)
    p_x = verts_in_roi[:, 2] / px_size_x  # in [0, npix_x)
    p_y = verts_in_roi[:, 1] / px_size_y  # in [0, npix_y)

    # Nearest pixel index: round(coord - 0.5)
    ix = np.round(p_x - 0.5).astype(int)
    iy = np.round(p_y - 0.5).astype(int)

    # Clip to valid indices (handles boundary)
    ix = np.clip(ix, 0, npix_x - 1)
    iy = np.clip(iy, 0, npix_y - 1)

    # Flatten indexing
    flat_idx = iy * npix_x + ix
    flat_counts = np.zeros(npix_x * npix_y, dtype=int)
    np.add.at(flat_counts, flat_idx, 1)

    # Accumulate per-pixel sums for each channel
    flat_sums = np.zeros((npix_x * npix_y, n_channels), dtype=float)
    for c in range(n_channels):
        np.add.at(flat_sums[:, c], flat_idx, cols[:, c])
    counts = flat_counts.reshape(npix_y, npix_x)
    sums = flat_sums.reshape(npix_y, npix_x, n_channels)

    # Compute per-pixel average
    img = np.zeros_like(sums)
    nonzero = counts > 0
    img[nonzero] = sums[nonzero] / counts[nonzero, None]

    if img.shape[2] == 1:
        img_min = cols_in.min()
        img_max = cols_in.max()
        img = (img - img_min) / (img_max - img_min)

    # Handle fill_value for missing pixels
    fv = np.asarray(fill_value, dtype=float)
    if fv.shape == ():  # scalar -> broadcast to all channels
        fv = np.full((n_channels,), fv)
    img[~nonzero] = fv

    # For inpainting we need a 3-channel (BGR/RGB) image.
    # If scalar or fewer than 3 channels, pad to 3 channels.
    if n_channels == 1:
        img_3 = np.repeat(img, 3, axis=2)  # replicate scalar to 3 channels
    elif n_channels > 3:
        img_3 = img[:, :, :3]
    else:
        raise ValueError(f"This number of channels is not handled yet, got {n_channels}")

    # mask where we had fill_value (assumes fv is the "invalid" code)
    mask = np.all(img_3 == fv[0], axis=2).astype("uint8")

    # OpenCV expects 0..255 uint8
    img_input = (img_3 * 255.0).round().clip(0, 255).astype("uint8")

    inpainted = cv2.inpaint(img_input, mask, inpaintRadius=1, flags=cv2.INPAINT_TELEA)

    inpainted = inpainted.astype("float32") / 255.0
    inpainted = inpainted * (img_max - img_min) + img_min

    # If we originally had 1 channel, compress back to (H, W)
    if n_channels == 1:
        # take one channel from inpainted (they are all equal if starting from scalar)
        img_scalar = inpainted[:, :, 0]
        return img_scalar, counts

    return inpainted, counts


def is_p2_surrounded_by_p1_binned(p1, p2, band_width=5.0, pad=0.0, bins=8, min_per_bin=1):
    """
    bins: number of segments to split each side into
    min_per_bin: minimum number of points required per bin to consider that bin covered
    """
    xmin, ymin = p2.min(axis=0)
    xmax, ymax = p2.max(axis=0)
    results = {}

    # Helper to check bins along an interval
    def check_bins(interval_start, interval_end, axis_fixed, fixed_val):
        edges = np.linspace(interval_start, interval_end, bins + 1)
        bin_covered = np.zeros(bins, dtype=bool)
        for i in range(bins):
            v0, v1 = edges[i], edges[i + 1]
            if axis_fixed == 0:
                # fixed x position (left or right), variable y in [v0-pad, v1+pad]
                mask = (
                    (p1[:, 0] >= fixed_val[0])
                    & (p1[:, 0] <= fixed_val[1])
                    & (p1[:, 1] >= v0 - pad)
                    & (p1[:, 1] <= v1 + pad)
                )
            else:
                # fixed y position (top or bottom), variable x in [v0-pad, v1+pad]
                mask = (
                    (p1[:, 1] >= fixed_val[0])
                    & (p1[:, 1] <= fixed_val[1])
                    & (p1[:, 0] >= v0 - pad)
                    & (p1[:, 0] <= v1 + pad)
                )
            # but we also require closeness to the side within band_width:
            if axis_fixed == 0:
                # fixed x band; fixed_val gives [x_min_band, x_max_band]
                pass  # mask already included band in x
            # mark covered if enough points
            bin_covered[i] = mask.sum() >= min_per_bin
        return bin_covered.all()

    # left: x in [xmin - band_width, xmin), y in [ymin, ymax]
    results["left"] = check_bins(ymin, ymax, axis_fixed=0, fixed_val=(xmin - band_width, xmin))
    results["right"] = check_bins(ymin, ymax, axis_fixed=0, fixed_val=(xmax, xmax + band_width))
    results["bottom"] = check_bins(xmin, xmax, axis_fixed=1, fixed_val=(ymin - band_width, ymin))
    results["top"] = check_bins(xmin, xmax, axis_fixed=1, fixed_val=(ymax, ymax + band_width))

    results["surrounded"] = all(results[s] for s in ("left", "right", "top", "bottom"))
    return results


def find_nearest_submesh_in_generalized_cylinder(
    verts: NDArray[float],
    faces: NDArray[int],
    p: NDArray[float],
    l: float,
    h: float,
) -> NDArray[int]:
    """
    This function finds the sub-meshes (connected components w.r.t. an adjacency map) inside a (generalized) cylinder.
    The directrix of the generalized cylinder is defined with a height (`l`) and width (`h`) around a central point
    (`p`). The axis is the z-axis. The function then keeps the sub-mesh that is closest to `p` and returns its vertices.

    Parameters
    ----------
    verts : NDArray[float]
        Vertices of the mesh in a 3D space. Shape: (n_vertices, 3).
    faces : NDArray[int]
        Faces of the mesh represented by vertex indices. Shape: (n_faces, 3).
    p : NDArray[float]
        Central point for the generalized cylinder and the sub-mesh selection. Shape: (3,).
    l : float
        Width of the base of the generalized cylinder.
    h : float
        Height of the base of the generalized cylinder.

    Returns
    -------
    NDArray[int]
        Indices of the vertices belonging to the closest connected component (sub-mesh) within the generalized cylinder.
        If no connected components are found, an empty array is returned.

    """
    verts_cnt = verts - p
    n_vertices = verts.shape[0]

    # 1) Extract vertices and faces inside the generalized cylinder
    inside_mask = (np.abs(verts_cnt[:, 2]) <= l / 2) & (np.abs(verts_cnt[:, 1]) <= h / 2)
    inside_indices = np.nonzero(inside_mask)[0]
    face_mask = inside_mask[faces].all(axis=1)
    inside_faces = faces[face_mask]

    # 2) Build adjacency from inside faces
    rows, cols = [], []
    for f in inside_faces:
        i, j, k = f
        rows.extend([i, j, k])
        cols.extend([j, k, i])  # (i-j), (j-k), (k-i)
    if len(rows) == 0:
        # No inside faces at all → no connected components
        return np.array([], dtype=int)
    data = np.ones(len(rows), dtype=np.int8)
    adj = csr_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))

    # 3) Find connected components (i.e., the sub-meshes)
    _, labels_raw = connected_components(csgraph=adj, directed=False)

    # Initialize labels: 0 = outside/isolated; >0 = valid component
    labels = np.zeros(n_vertices, dtype=int)

    # Consider only vertices that are inside the generalized cylinder
    inside_labels_raw = labels_raw[inside_mask]
    unique_c, counts = np.unique(inside_labels_raw, return_counts=True)

    # Keep components with at least 2 inside vertices
    valid_components = set(unique_c[counts >= 2])  # TODO: consider a higher value with a certain number of faces

    # Map raw component ids to {1, ..., K}
    comp_map = {c_id: new_id for new_id, c_id in enumerate(sorted(valid_components), start=1)}
    for v_global, c_id in zip(inside_indices, inside_labels_raw):
        if c_id in comp_map:
            labels[v_global] = comp_map[c_id]

    # Component ids actually used:
    component_ids = np.unique(labels)
    component_ids = component_ids[component_ids > 0]
    if component_ids.size == 0:
        return np.array([], dtype=int)

    # 4) Find the closest component to p (via minimal vertex distance)
    dists = np.linalg.norm(verts - p[None, :], axis=1)
    comp_min_dist = {}
    for cid in component_ids:
        comp_verts_idx = np.where(labels == cid)[0]
        comp_min_dist[cid] = dists[comp_verts_idx].min()
    closest_component_id, _ = min(comp_min_dist.items(), key=lambda kv: kv[1])

    # Indices of vertices in that component (in the original mesh)
    submesh_vertex_indices = np.where(labels == closest_component_id)[0]

    # Return indices of vertices in that component
    return submesh_vertex_indices


def projected_local_neighborhood(
    verts: NDArray[float],
    curvs: NDArray[float],
    faces: NDArray[int],
    p: NDArray[float],
    l: float,
    h: float,
    npix_x: int,
    npix_y: int,
    keep_within_distance=False,
    generate_plot: bool = False,
    cmap_full_data_range: bool = True,
) -> Tuple[Optional[NDArray[float]], bool]:

    # The following variable is introduced: is_p_under_mesh
    # When True, it means that the input point p is away from the under the nucleus and away from its boundary

    # Find vertices of the submesh inside a generalized cylinder that is closest to a given point
    verts_in_generalized_cylinder_idx = find_nearest_submesh_in_generalized_cylinder(
        verts,
        faces,
        p,
        l,
        h,
    )

    # If no mesh vertices in this generalized cylinder, skip this pillar entirely
    verts_in_generalized_cylinder = verts[verts_in_generalized_cylinder_idx]
    if verts_in_generalized_cylinder.size == 0:
        is_p_under_mesh = False
        return None, is_p_under_mesh

    # Avoid getting neighborhoods too close to the "boundary" of the nucleus
    res = is_p2_surrounded_by_p1_binned(
        p1=verts[:, 1:], p2=verts_in_generalized_cylinder[:, 1:], band_width=5.0, bins=5, pad=0.0, min_per_bin=500
    )
    if not res.get("surrounded", True):
        is_p_under_mesh = False
        return None, is_p_under_mesh
    else:

        # Check if any vertex in the generalized cylinder is within epsilon of the barycenter
        # p1 = verts_in_generalized_cylinder, p2 = {pillar_barycenter}
        mask = points_within_epsilon(
            p1=verts_in_generalized_cylinder,
            p2=p[None, :],
            epsilon=1,
        )
        has_close_vertex = bool(mask.any())
        if not keep_within_distance:  # in this case, the distance criterion is skipped
            has_close_vertex = True

        if not has_close_vertex:
            is_p_under_mesh = True
            return None, is_p_under_mesh
        else:

            # Slicing + translation of the spatial coordinates to the first quadrant
            verts_cnt = verts - p
            verts_cnt_in_roi = verts_cnt[verts_in_generalized_cylinder_idx] + np.array([0, h / 2, l / 2])
            curvs_in_roi = curvs[verts_in_generalized_cylinder_idx]
            proj, counts = project_neighborhood(
                verts_cnt_in_roi, curvs_in_roi, l, h, npix_x=npix_x, npix_y=npix_y, fill_value=-10
            )
            proj = np.flipud(proj)
            is_p_under_mesh = True

            # Optional plot
            if generate_plot:
                fig, axes = plt.subplots(1, 2, figsize=(8, 6))
                ax0, ax1 = axes

                # 1) Scatterplot
                ax0.scatter(verts[:, 2], verts[:, 1], color="red", s=0.05, label="verts", alpha=0.25)
                ax0.scatter(
                    verts_in_generalized_cylinder[:, 2],
                    verts_in_generalized_cylinder[:, 1],
                    color="green",
                    s=1,
                    alpha=0.5,
                    label="patch",
                )
                ax0.scatter(p[2], p[1], color="black", s=5, label="centroid")

                ax0.set_xlabel("x")
                ax0.set_ylabel("y")
                ax0.set_title("2D scatter plot")
                ax0.grid(True)
                ax0.axis("equal")
                ax0.legend(loc="best")

                # 2) Projection
                rgba_proj, mappable, cbar_text = plot_meshlab_projection(
                    proj, curvs, cmap_full_data_range=cmap_full_data_range, plo=plo, phi=phi
                )
                ax1.imshow(rgba_proj, interpolation="nearest")
                cbar = plt.colorbar(mappable, ax=ax1)
                cbar.set_label(cbar_text)
                ax1.set_title("Projection")
                ax1.axis("off")
                plt.tight_layout()
                plt.show()

                # # Plot: around pillars
                # fig, ax = plt.subplots(1, 1, figsize=(5, 5))
                # ax.imshow(rgba_proj, interpolation="nearest")
                # cbar = plt.colorbar(mappable, ax=ax)
                # cbar.set_label(cbar_text)
                # ax.set_title("Projection")
                # ax.axis("off")
                # plt.tight_layout()
                # plt.show()
            return proj, is_p_under_mesh


if __name__ == "__main__":

    print("")

    # Region for projection
    roi_length = 1.5
    roi_height = 1.5
    npix_x = 100
    npix_y = 100

    # Plotting
    plo, phi = 10.0, 90.0
    # plo, phi = .0001, 99.9999
    cmap_full_data_range = True
    VERBOSE_PLOTTING = True
    SAVE_PLOTS = True

    parser = make_cli()
    args = parser.parse_args()

    # Create the output folder if not existing
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load mesh geometry
    mesh_set = pymeshlab.MeshSet()
    mesh_set.load_new_mesh(str(args.mesh))
    mesh = mesh_set.current_mesh()
    verts = np.array(mesh.vertex_matrix())
    faces = np.array(mesh.face_matrix())

    # Alpha-wrap:
    alpha_wrap = pymeshlab.MeshSet()
    alpha_wrap.add_mesh(pymeshlab.Mesh(vertex_matrix=verts, face_matrix=faces))
    alpha_wrap.generate_alpha_wrap(alpha=pymeshlab.PercentageValue(20))
    verts_alpha_wrap = np.array(alpha_wrap.current_mesh().vertex_matrix())
    faces_alpha_wrap = np.array(alpha_wrap.current_mesh().face_matrix())

    # Regex components
    parsed_metadata = parse_filenames.parse_filename_tokens(args.pillar_coords)
    date = parsed_metadata["date"]
    experiment = parsed_metadata["experiment"]
    sample_code = parsed_metadata["sample_code"]
    pillar_height = parsed_metadata["pillar_height"]
    pitch = parsed_metadata["pitch"]
    nuc = parsed_metadata["nucleus_number"]
    image_number = parsed_metadata["image_number"]
    target_curvature = args.curv_type

    # Load curvature matrix: shape (N_vertices, 6)
    curv_matrix = np.load(args.curv_values)
    idx_target_curvature = CURVATURE_IDX[target_curvature]
    curvs = curv_matrix[:, idx_target_curvature]

    # Check coherency
    if verts.shape[0] != curvs.shape[0]:
        raise ValueError(
            f"Vertex count mismatch: mesh has {verts.shape[0]} vertices, "
            f"curvature array has {curvs.shape[0]} values."
        )

    # Load pillar coordinates
    pillars_coords = np.load(args.pillar_coords)

    # List of projections
    nb_projs = []

    # Loop over pillars
    pillars = None
    pillars_barycenters = None
    verts_near_pillars = None
    pillars_projected_on_nucleus = None
    pillars_projected_on_alpha_wrap = None
    for key in pillars_coords.files:

        # Current pillar
        pillar = pillars_coords[key]

        # Compute pillar barycenter
        pillar_barycenter = np.mean(pillar, axis=0)
        pillars_barycenters = (
            np.vstack((pillars_barycenters, pillar_barycenter))
            if pillars_barycenters is not None
            else pillar_barycenter
        )

        # We extract a square region of interest around the barycenter of the pillar that will be used for the
        # projection
        nb_proj, is_pillar_barycenter_under_nucleus = projected_local_neighborhood(
            verts,
            curvs,
            faces,
            pillar_barycenter,
            roi_length,
            roi_height,
            npix_x,
            npix_y,
            keep_within_distance=True,
            generate_plot=VERBOSE_PLOTTING,
            cmap_full_data_range=cmap_full_data_range,
        )
        if nb_proj is not None:

            # This neighborhood will be stored in a list for averaging
            nb_projs.append(nb_proj)

        if is_pillar_barycenter_under_nucleus:

            # Project barycenter on nuclear surface
            intersections_nucleus = linear_algebra.mesh_xline_intersection(verts, faces, pillar_barycenter)

            # Project barycenter on alpha wrap
            intersections_alpha_wrap = linear_algebra.mesh_xline_intersection(
                verts_alpha_wrap, faces_alpha_wrap, pillar_barycenter
            )
            # Keep only intersection points closest to pillars
            intersections_nucleus = intersections_nucleus[np.argmin(intersections_nucleus[:, 0])]
            intersections_alpha_wrap = intersections_alpha_wrap[np.argmin(intersections_alpha_wrap[:, 0])]

            # Store these intersection points
            pillars_projected_on_nucleus = (
                np.vstack((pillars_projected_on_nucleus, intersections_nucleus))
                if pillars_projected_on_nucleus is not None
                else intersections_nucleus
            )
            pillars_projected_on_alpha_wrap = (
                np.vstack((pillars_projected_on_alpha_wrap, intersections_alpha_wrap))
                if pillars_projected_on_alpha_wrap is not None
                else intersections_alpha_wrap
            )

        pillars = pillar if pillars is None else np.vstack((pillars, pillar))

    np.savetxt(os.path.join(args.out_dir, "pillars.xyz"), pillars)
    np.savetxt(os.path.join(args.out_dir, "pillars_projected_on_nucleus.xyz"), pillars_projected_on_nucleus)
    np.savetxt(os.path.join(args.out_dir, "pillars_projected_on_alpha_wrap.xyz"), pillars_projected_on_alpha_wrap)

    if len(nb_projs) > 0:
        mean_of_nb_projs = np.zeros(nb_projs[0].shape)
        for i in range(len(nb_projs)):
            mean_of_nb_projs += nb_projs[i] / len(nb_projs)
        np.save(os.path.join(args.out_dir, "mean_of_projs_near_pillars.npy"), mean_of_nb_projs)

        # Plot: avg. projection around pillars
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        rgba_mean_of_nb_projs, mappable, cbar_text = plot_meshlab_projection(
            mean_of_nb_projs, curvs, cmap_full_data_range=cmap_full_data_range, plo=plo, phi=phi
        )
        ax.imshow(rgba_mean_of_nb_projs, interpolation="nearest")
        cbar = plt.colorbar(mappable, ax=ax)
        cbar.set_label(cbar_text)
        ax.set_title("Mean projection around pillars")
        ax.axis("off")  # hide pixel axes; remove if you want them visible
        if SAVE_PLOTS:
            fig.savefig(os.path.join(args.out_dir, "mean_of_projs_near_pillars.png"), dpi=300)
            plt.close(fig)
        else:
            plt.show()

    dists = np.linalg.norm(pillars_projected_on_nucleus - pillars_projected_on_alpha_wrap, axis=1)
    avg_dist = dists.mean()
    print(f"The average distance for this nucleus is: {avg_dist.item()}")

    ### PSEUDO-RANDOM PROJECTIONS
    from farthest_point_refinement import sample_k_shrunk

    # Generate new points inside the bounding box shrunk by eps:
    k = 24
    eps = 1
    new_pts = sample_k_shrunk(pillars_barycenters[:, 1:], k=k, eps=eps, avoid_prev=True)
    new_pts = np.column_stack((np.full((new_pts.shape[0], 1), pillars_barycenters[:, 0].mean()), new_pts))

    # Plot sampling
    if VERBOSE_PLOTTING:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(pillars_barycenters[:, 2], pillars_barycenters[:, 1], c="C0", label="original points")
        ax.scatter(new_pts[:, 2], new_pts[:, 1], c="C3", s=80, marker="X", label="sampled points")
        for i, p in enumerate(new_pts):
            ax.annotate(str(i + 1), (p[0], p[1]), color="C3", fontsize=9, xytext=(4, 4), textcoords="offset points")

        xmin, ymin = pillars_barycenters[:, [2, 1]].min(axis=0)
        xmax, ymax = pillars_barycenters[:, [2, 1]].max(axis=0)
        xmin_s, ymin_s = xmin + eps, ymin + eps
        xmax_s, ymax_s = xmax - eps, ymax - eps

        rect_x = [xmin, xmax, xmax, xmin, xmin]
        rect_y = [ymin, ymin, ymax, ymax, ymin]
        rect_xs = [xmin_s, xmax_s, xmax_s, xmin_s, xmin_s]
        rect_ys = [ymin_s, ymin_s, ymax_s, ymax_s, ymin_s]
        ax.plot(rect_x, rect_y, c="k", lw=1, ls="--", label="original AABB")
        ax.plot(rect_xs, rect_ys, c="k", lw=1, label=f"shrunk AABB (eps={eps})")

        # x- and y- limits
        ax.set_aspect("equal", "box")
        ax.set_xlim(xmin - 0.05, xmax + 0.05)
        ax.set_ylim(ymin - 0.05, ymax + 0.05)

        # Shrink axes width to make room on the right for the legend
        fig.subplots_adjust(right=0.75)
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=True)

        # Plot in top-left corner
        if SAVE_PLOTS:
            fig.savefig(os.path.join(args.out_dir, "sampling.png"), dpi=300)
            plt.close(fig)
        else:
            plt.show()

    # List of square regions away from pillars:
    outer_projs = []
    for new_pt in new_pts:
        outer_proj, is_pillar_barycenter_under_nucleus = projected_local_neighborhood(
            verts,
            curvs,
            faces,
            new_pt,
            roi_length,
            roi_height,
            npix_x,
            npix_y,
            keep_within_distance=False,
            generate_plot=VERBOSE_PLOTTING,
        )
        if outer_proj is not None:
            outer_projs.append(outer_proj)

    # Projecting square regions away from pillars:
    mean_of_outer_projs = np.zeros(outer_projs[0].shape)
    for i in range(len(outer_projs)):
        mean_of_outer_projs += outer_projs[i] / len(outer_projs)
    np.save(os.path.join(args.out_dir, "mean_of_projs_away_pillars.npy"), mean_of_outer_projs)

    # Plot: avg. projection away from pillars
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    rgba_mean_of_outer_projs, mappable, cbar_text = plot_meshlab_projection(
        mean_of_outer_projs, curvs, cmap_full_data_range=cmap_full_data_range, plo=plo, phi=phi
    )
    ax.imshow(rgba_mean_of_outer_projs, interpolation="nearest")
    cbar = plt.colorbar(mappable, ax=ax)
    cbar.set_label(cbar_text)
    ax.set_title("Mean projection between pillars")
    ax.axis("off")  # hide pixel axes; remove if you want them visible
    if SAVE_PLOTS:
        fig.savefig(os.path.join(args.out_dir, "mean_of_projs_away_pillars.png"), dpi=300)
        plt.close(fig)
    else:
        plt.show()

    print(f"Output saved to {args.out_dir}")
