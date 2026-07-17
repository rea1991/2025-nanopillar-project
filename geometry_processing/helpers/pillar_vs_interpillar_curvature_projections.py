import argparse
import os
import pathlib
import sys
from typing import Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pymeshlab
import scipy
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from numpy.typing import NDArray

THIS_DIR = pathlib.Path(__file__).resolve().parent
BASE_DIR = THIS_DIR.parent.resolve()

if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from algorithms.point_sampling import sample_centroids_from_filtered_triangulation
from geometry_processing.helpers import geometry
from geometry_processing.helpers import quantify_pillar_nucleus_proximity as qpnp
from utils import linear_algebra, meshlab_colormap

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

    cli = argparse.ArgumentParser(
        description=("Compute average projection of curvature values, around and away from pillar coordinates.")
    )

    cli.add_argument(
        "--mesh",
        required=True,
        type=existing_mesh_file,
        nargs="+",
        help="One or more input surface meshes (accepted formats: .ply, .obj, .stl).",
    )
    cli.add_argument(
        "--curv-values",
        required=True,
        type=existing_curv_file,
        nargs="+",
        help="One or more curvature matrices in .npy format (one per mesh).",
    )
    cli.add_argument(
        "--pillar-coords",
        required=True,
        type=existing_pillar_coords_file,
        nargs="+",
        help="One or more pillar coordinate files in .npz format (one per mesh).",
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
    cli.add_argument(
        "--debug",
        action="store_true",
        help="If set, generate and save global and intermediate plots.",
    )

    return cli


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
        # cmap_points.append((pos_minq, (1.0, 0.0, 0.0, 1.0)))  # red at the lower cutoff
        for x, c in zip(pos_knots, colors_knots):
            cmap_points.append((x, c))
        # cmap_points.append((pos_maxq, (0.0, 0.0, 1.0, 1.0)))  # blue at the upper cutoff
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


def projected_local_neighborhood(
    verts: NDArray[float],
    curvs: NDArray[float],
    faces: NDArray[int],
    pillar: NDArray[float],
    p: NDArray[float],
    l: float,
    h: float,
    npix_x: int,
    npix_y: int,
    apply_proximity_criterion=False,
    debug: bool = False,
    out_path: Optional[pathlib.Path] = None,
    cmap_full_data_range: bool = True,
    plo: float = 10.0,
    phi: float = 90.0,
) -> Tuple[Optional[NDArray[float]], bool]:

    params = qpnp.ProcessingParams()

    keep_pillar, is_pillar_close, verts_in_generalized_cylinder_idx = qpnp.assess_pillar_nucleus_contact(
        verts=verts,
        faces=faces,
        pillar=pillar,
        p=p,
        params=params,
        apply_proximity_criterion=apply_proximity_criterion,
    )

    # Step 1–2 failed: p is not under the mesh / too close to boundary
    if not keep_pillar:
        is_p_under_mesh = False
        return None, is_p_under_mesh

    # Step 3: we are under the mesh, but too far from surface
    if is_pillar_close == 0 and apply_proximity_criterion:
        is_p_under_mesh = True
        return None, is_p_under_mesh

    # From here: p is under mesh, away from boundary, AND close to the surface
    verts_in_roi = verts[verts_in_generalized_cylinder_idx]
    verts_cnt_in_roi = verts_in_roi - p + np.array([0, h / 2, l / 2])
    curvs_in_roi = curvs[verts_in_generalized_cylinder_idx]

    proj, counts = geometry.project_neighborhood(
        verts_cnt_in_roi,
        curvs_in_roi,
        l,
        h,
        npix_x=npix_x,
        npix_y=npix_y,
        fill_value=-10,
    )
    proj = np.flipud(proj)
    is_p_under_mesh = True

    if debug and out_path is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8, 6))
        ax0, ax1 = axes

        # 1) Scatterplot
        ax0.scatter(verts[:, 2], verts[:, 1], color="red", s=0.05, label="verts", alpha=0.25)
        ax0.scatter(
            verts_in_roi[:, 2],
            verts_in_roi[:, 1],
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
        plt.savefig(out_path, dpi=300)
        plt.close(fig)

    return proj, is_p_under_mesh


def plot_sampling(
    pts: NDArray[float],
    new_pts: NDArray[float],
    tri: scipy.spatial.Delaunay,
    mask_eq: NDArray[bool],
    out_dir: pathlib.Path,
    filename: str = "sampling.png",
) -> None:
    """
    Plot Delaunay triangulation of input 2D points and highlight almost-equilateral triangles and their centroids.

    Parameters
    ----------
    pts : NDArray[float]
        Array of input points.
    new_pts : NDArray[float]
        Centroids of almost-equilateral triangles.
    tri : scipy.spatial.Delaunay
        Delaunay triangulation built on input points.
    mask_eq : NDArray[bool]
        Boolean mask of length tri.simplices.shape[0], True for almost-equilateral triangles.
    out_dir : Path or None
        Output directory where the image is saved.
    filename : str, optional
        Name of the output image file.
    """

    fig, ax = plt.subplots(figsize=(6, 6))

    # All triangles (faint gray)
    for simplex in tri.simplices:
        tri_coords = pts[simplex]
        tri_closed = np.vstack([tri_coords, tri_coords[0]])
        ax.plot(tri_closed[:, 0], tri_closed[:, 1], color="0.85", lw=0.5, zorder=1)

    # Equilateral-ish triangles (highlight)
    for simplex, keep in zip(tri.simplices, mask_eq):
        if not keep:
            continue
        tri_coords = pts[simplex]
        tri_closed = np.vstack([tri_coords, tri_coords[0]])
        ax.plot(tri_closed[:, 0], tri_closed[:, 1], color="C1", lw=1.2, zorder=2)

    # Original points
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        c="C0",
        s=5,
        label="input points",
        zorder=3,
    )

    # Centroids of equilateral-ish triangles
    if new_pts.size > 0:
        ax.scatter(
            new_pts[:, 0],
            new_pts[:, 1],
            c="C3",
            s=30,
            marker="X",
            label="new points",
            zorder=4,
        )

    ax.set_aspect("equal", "box")
    ax.set_title("Delaunay-based sampling")
    ax.legend(loc="best")
    plt.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / filename, dpi=300)
    plt.close(fig)


def save_and_plot_mean_projection(
    projs: Sequence[NDArray[float]],
    curvs: NDArray[float],
    out_dir: pathlib.Path,
    npy_name: str,
    png_name: str,
    title: str,
    cmap_full_data_range: Optional[bool] = True,
    plo: Optional[float] = 10.0,
    phi: Optional[float] = 90.0,
    debug: Optional[bool] = False,
) -> NDArray[float]:
    """
    Compute the mean of a list of 2D projections, save it to .npy,
    and optionally plot it.

    Parameters
    ----------
    projs : sequence of NDArray[float]
        List of projection arrays, all with the same shape.
    curvs : NDArray[float]
        Curvature array passed to plot_meshlab_projection.
    out_dir : Path
        Output directory.
    npy_name : str
        Filename for the .npy file (e.g. "mean_of_projs_near_pillars.npy").
    png_name : str
        Filename for the .png file (e.g. "mean_of_projs_near_pillars.png").
    title : str
        Title for the plot.
    cmap_full_data_range : Optional[bool]
            If True, build a composite colormap over the full data range of ``curvs``, with red/blue clamping outside
            the [``plo``, ``phi``] percentiles. If False, use only the interior ramp corresponding to
            [``minq``, ``maxq``] (the percentile cutoffs).
    plo : Optional[float]
        Lower percentile (in [0, 100]) used for clipping and for the lower cutoff of the interior ramp.
    phi :  Optional[float]
        Upper percentile (in [0, 100]) used for clipping and for the upper cutoff of the interior ramp.
    debug : Optional[bool]
        If True, generate the plot and store it in the "debug" subdirectory of ``out_dir``.


    Returns
    -------
    mean_proj : NDArray[float]
        The averaged projection array.
    """

    # Compute the mean projection
    projs = list(projs)
    if len(projs) == 0:
        raise ValueError("projs must be non-empty")
    mean_proj = np.zeros(projs[0].shape)
    for p in projs:
        mean_proj += p / len(projs)
    np.save(out_dir / npy_name, mean_proj)

    # Optionally plot the mean projection and save it to a file
    if debug:
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        rgba_mean, mappable, cbar_text = plot_meshlab_projection(
            mean_proj,
            curvs,
            cmap_full_data_range=cmap_full_data_range,
            plo=plo,
            phi=phi,
        )
        ax.imshow(rgba_mean, interpolation="nearest")
        cbar = plt.colorbar(mappable, ax=ax)
        cbar.set_label(cbar_text)
        ax.set_title(title)
        ax.axis("off")
        (out_dir / "debug").mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "debug" / png_name, dpi=300)
        plt.close(fig)

    return mean_proj


def compute_mean_depth(
    points: NDArray[float],
    verts_1: NDArray[float],
    faces_1: NDArray[int],
    verts_2: NDArray[float],
    faces_2: NDArray[int],
    out_dir: Optional[pathlib.Path] = None,
    debug: Optional[bool] = False,
    filename_prefix: Optional[str] = "",
) -> Tuple[Optional[NDArray[float]], Optional[NDArray[float]], Optional[float]]:
    """
    This function computes the mean depth at given points as the mean distance between the projections of the points
    onto two input meshes: the nucleus and its alpha-wrap. For each input point, it intersects a vertical line with
    the two meshes and keep, on each, the intersection closest to the bottom. It then computes distances between
    matched intersections and average.

    Parameters
    ----------
    points : NDArray[float]
        Array of 3D points, shape (N, 3).
    verts_1, faces_1 : NDArray[float], NDArray[int]
        Vertices and faces of the first mesh (the nucleus).
    verts_2, faces_2 : NDArray[float], NDArray[int]
        Vertices and faces of the second mesh (the alpha-wrap).
    out_dir : Optional[Path]
        Folder where debug XYZ files are saved. If None, no file is written.
    debug : Optional[bool]
        If True, save projections as XYZ files (if any).
    filename_prefix : Optional[str]
        Prefix for filenames, e.g. "pillar_" or "inter_nucleus_".

    Returns
    -------
    proj_1 : NDArray[float] or None
        Projection points on the first mesh, or None if no valid intersection is found.
    proj_2 : NDArray[float] or None
        Projection points on the second mesh, or None if no valid intersection is found.
    avg_dist : float or None
        Mean distance between proj_1 and proj_2, or None if no valid intersection is found.
    """

    projections_on_1 = []
    projections_on_2 = []

    for p in points:
        # Intersections with mesh 1
        inter_1 = linear_algebra.mesh_xline_intersection(verts_1, faces_1, p)
        # Intersections with mesh 2
        inter_2 = linear_algebra.mesh_xline_intersection(verts_2, faces_2, p)

        # Skip if no intersections on either mesh
        if inter_1 is None or inter_2 is None or len(inter_1) == 0 or len(inter_2) == 0:
            continue

        # Keep the closest intersection along axis 0 (as in your current code)
        inter_1 = inter_1[np.argmin(inter_1[:, 0])]
        inter_2 = inter_2[np.argmin(inter_2[:, 0])]
        projections_on_1.append(inter_1)
        projections_on_2.append(inter_2)

    if len(projections_on_1) == 0:
        print("No valid intersections found for given points.")
        return None, None, None

    proj_1 = np.stack(projections_on_1, axis=0)
    proj_2 = np.stack(projections_on_2, axis=0)

    if debug and out_dir is not None:
        debug_dir = out_dir / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            debug_dir / f"{filename_prefix}projections_on_nucleus.xyz",
            proj_1,
        )
        np.savetxt(
            debug_dir / f"{filename_prefix}projections_on_alpha_wrap.xyz",
            proj_2,
        )

    dists = np.linalg.norm(proj_1 - proj_2, axis=1)
    avg_dist = dists.mean().item()

    return proj_1, proj_2, avg_dist


def process_one(
    mesh_path: pathlib.Path,
    curv_path: pathlib.Path,
    pillar_coords_path: pathlib.Path,
    out_dir: pathlib.Path,
    roi_length: float = 1.5,
    roi_height: float = 1.5,
    npix_x: int = 100,
    npix_y: int = 100,
    plo: float = 10.0,
    phi: float = 90.0,
    cmap_full_data_range: bool = True,
    target_curvature: str = "mean_curvature",
    debug: bool = False,
) -> Tuple[Optional[float], Optional[float]]:

    # Load mesh geometry
    mesh_set = pymeshlab.MeshSet()
    mesh_set.load_new_mesh(str(mesh_path))
    mesh = mesh_set.current_mesh()
    verts = np.array(mesh.vertex_matrix())
    faces = np.array(mesh.face_matrix())

    # Alpha-wrap:
    alpha_wrap = pymeshlab.MeshSet()
    alpha_wrap.add_mesh(pymeshlab.Mesh(vertex_matrix=verts, face_matrix=faces))
    alpha_wrap.generate_alpha_wrap(alpha=pymeshlab.PercentageValue(20))
    verts_alpha_wrap = np.array(alpha_wrap.current_mesh().vertex_matrix())
    faces_alpha_wrap = np.array(alpha_wrap.current_mesh().face_matrix())

    # Save alpha-wrap mesh
    if debug:
        alpha_wrap.save_current_mesh(str(out_dir / "debug/alpha_wrap.ply"))

    # Load curvature matrix: shape (N_vertices, 6)
    curv_matrix = np.load(curv_path)
    idx_target_curvature = CURVATURE_IDX[target_curvature]
    curvs = curv_matrix[:, idx_target_curvature]

    # Check coherency
    if verts.shape[0] != curvs.shape[0]:
        raise ValueError(
            f"Vertex count mismatch: mesh has {verts.shape[0]} vertices, "
            f"curvature array has {curvs.shape[0]} values."
        )

    # Load pillar coordinates
    pillars_coords = np.load(pillar_coords_path)

    # 1) NEIGHBORHOOD PROJECTION AROUND PILLARS

    # List of projections
    nb_projs = []

    # Extract relevant pillars and neighborhood projections
    relevant_pillar_barycenters = []
    for key in pillars_coords.files:

        # Current pillar
        pillar = pillars_coords[key]

        # Compute pillar barycenter
        pillar_barycenter = np.mean(pillar, axis=0)

        # Barycenter classification & neighborhood projection
        nb_proj, is_pillar_barycenter_under_nucleus = projected_local_neighborhood(
            verts,
            curvs,
            faces,
            pillar,
            pillar_barycenter,
            roi_length,
            roi_height,
            npix_x,
            npix_y,
            apply_proximity_criterion=True,
            debug=debug,
            out_path=out_dir / f"debug/proj_around_pillar_{key}.png",
            cmap_full_data_range=cmap_full_data_range,
            plo=plo,
            phi=phi,
        )

        # Store to compute average projection
        if nb_proj is not None:
            nb_projs.append(nb_proj)
            relevant_pillar_barycenters.append(pillar_barycenter)
    if len(relevant_pillar_barycenters) == 0:
        print("No pillars were relevant for the current curvature.")
        return None, None
    relevant_pillar_barycenters = np.stack(relevant_pillar_barycenters, axis=0)
    if debug:
        np.savetxt(os.path.join(out_dir, "debug/relevant_pillar_barycenters.xyz"), relevant_pillar_barycenters)

    # Compute mean projection
    _ = save_and_plot_mean_projection(
        projs=nb_projs,
        curvs=curvs,
        out_dir=out_dir,
        npy_name="mean_of_projs_around_pillars.npy",
        png_name="mean_of_projs_around_pillars.png",
        title="Mean projection around pillars",
        cmap_full_data_range=cmap_full_data_range,
        plo=plo,
        phi=phi,
        debug=debug,
    )

    # Measure the depth of pillar-induced invagination
    proj_nucleus, proj_alpha, avg_dist_1 = compute_mean_depth(
        points=relevant_pillar_barycenters,
        verts_1=verts,
        faces_1=faces,
        verts_2=verts_alpha_wrap,
        faces_2=faces_alpha_wrap,
        out_dir=out_dir,
        debug=debug,
        filename_prefix="pillar_",
    )
    if avg_dist_1 is None:
        print("No valid intersections found for pseudorandom points.")
        return None, None
    else:
        print(f"Average nucleus–alpha-wrap distance at pillar barycenters: {avg_dist_1:.4f}")

    # 2) NEIGHBORHOOD PROJECTION BETWEEN PILLARS

    # Sample new points (in 2D) and then lift them to 3D
    if relevant_pillar_barycenters.shape[0] < 3:
        print("Not enough pillars to applying the point-sampling method. Stopping here.")
        return avg_dist_1, None
    new_pts, tri, mask_eq = sample_centroids_from_filtered_triangulation(
        relevant_pillar_barycenters[:, 1:],
        equilateral_tol=1.05,  # up to 5% side-length variation
        min_edge_length=0.0,  # set >0 if you want to skip very small triangles
    )
    new_pts = np.column_stack((np.full((new_pts.shape[0], 1), relevant_pillar_barycenters[:, 0].mean()), new_pts))

    # Plot sampling in debug mode
    if debug and out_dir is not None:
        plot_sampling(
            pts=relevant_pillar_barycenters[:, 1:],
            new_pts=new_pts[:, 1:],
            tri=tri,
            mask_eq=mask_eq,
            out_dir=out_dir / "debug",
            filename="sampling_between_pillars.png",
        )

    # Neighborhood projections
    outer_projs = []
    for n_new_pt, new_pt in enumerate(new_pts):
        outer_proj, is_pillar_barycenter_under_nucleus = projected_local_neighborhood(
            verts,
            curvs,
            faces,
            new_pt[None, :],
            new_pt,
            roi_length,
            roi_height,
            npix_x,
            npix_y,
            apply_proximity_criterion=False,
            debug=debug,
            out_path=out_dir / f"debug/proj_new_square_region_{n_new_pt}.png",
            plo=plo,
            phi=phi,
        )
        if outer_proj is not None:
            outer_projs.append(outer_proj)
    if len(outer_projs) == 0:
        print("No outer projections were extracted for the  current mesh and set of pillars. Stopping here.")
        return avg_dist_1, None

    # Projecting square regions away from pillars:
    _ = save_and_plot_mean_projection(
        projs=outer_projs,
        curvs=curvs,
        out_dir=out_dir,
        npy_name="mean_of_projs_away_pillars.npy",
        png_name="mean_of_projs_away_pillars.png",
        title="Mean projection between pillars",
        cmap_full_data_range=cmap_full_data_range,
        plo=plo,
        phi=phi,
        debug=debug,
    )

    # Nucleus-alpha-wrap difference in depth for sampled points
    proj_nucleus_inter, proj_alpha_inter, avg_dist_2 = compute_mean_depth(
        points=new_pts,
        verts_1=verts,
        faces_1=faces,
        verts_2=verts_alpha_wrap,
        faces_2=faces_alpha_wrap,
        out_dir=out_dir,
        debug=debug,
        filename_prefix="inter_nucleus_",
    )
    if avg_dist_2 is None:
        print("No valid intersections found for sampled points.")
    else:
        print(f"Average nucleus–alpha-wrap distance at pseudo-random points: {avg_dist_2:.4f}")

    # Optional: only compare if both distances are available
    if (avg_dist_1 is not None) and (avg_dist_2 is not None):
        if avg_dist_1 > avg_dist_2:
            print("Pillars produce invaginations")
        else:
            print("Pillars do NOT produce invaginations")

    print(f"Output saved to {out_dir}\n")

    return avg_dist_1, avg_dist_2


def main() -> None:
    print("")
    parser = make_cli()
    args = parser.parse_args()

    # Basic consistency check
    if not (len(args.mesh) == len(args.curv_values) == len(args.pillar_coords)):
        parser.error(
            f"--mesh ({len(args.mesh)}), --curv-values ({len(args.curv_values)}), "
            f"and --pillar-coords ({len(args.pillar_coords)}) must have the same length."
        )

    for mesh_path, curv_path, pillar_coords_path in zip(args.mesh, args.curv_values, args.pillar_coords):

        print(f"\nProcessing {mesh_path}...")

        # Define a per-nucleus output directory
        nuc_name = pathlib.Path(mesh_path).parent.name  # e.g. "nuc1"
        out_dir = args.out_dir / pillar_coords_path.stem.split("_nuc")[0] / nuc_name
        if args.debug:
            (out_dir / "debug").mkdir(parents=True, exist_ok=True)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)

        _, _ = process_one(
            mesh_path=mesh_path,
            curv_path=curv_path,
            pillar_coords_path=pillar_coords_path,
            out_dir=out_dir,
            roi_length=2.0,
            roi_height=2.0,
            npix_x=50,
            npix_y=50,
            plo=10.0,
            phi=90.0,
            cmap_full_data_range=True,
            target_curvature=args.curv_type,
            debug=args.debug,
        )


if __name__ == "__main__":
    main()
