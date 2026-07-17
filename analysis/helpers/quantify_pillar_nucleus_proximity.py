import argparse
import pathlib
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pymeshlab
from numpy.typing import NDArray

THIS_DIR = pathlib.Path(__file__).resolve().parent
BASE_DIR = THIS_DIR.parents[1].resolve()

if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

import analysis.helpers.geometry_processing as geometry_processing


@dataclass
class ProcessingParams:
    roi_length: float = 1.5  # generalized cylinder: length of the rectangular base
    roi_height: float = 1.5  # generalized cylinder: height of the rectangular base
    band_width: float = 5.0  # surrounding coverage test: thickness of the band outside the region on each side
    bins: int = 10  # surrounding coverage test: number of bins per side
    pad: float = 0.0  # surrounding coverage test: extra margin added along the varying axis
    min_per_bin: int = 200  # surrounding coverage test: minimum number of points required in each bin
    epsilon: float = 0.5  # point-cloud proximity test: max distance for a point in p1 to be considered close to p2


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


def assess_pillar_nucleus_contact(
    verts: NDArray[float],
    faces: NDArray[int],
    pillar: NDArray[float],
    p: NDArray[float],
    params: object,
    apply_proximity_criterion: bool = True,
) -> Tuple[bool, Optional[int], Optional[NDArray[int]]]:
    """
    Process a single pillar w.r.t. the nucleus surface:
      1) Find the sub-mesh in generalized cylinder (defined from the pillar barycenter `p`) that is closest to `p`, if
         any.
      2) Check surrounding coverage (y,z only): only pillars under the nucleus surface and away from its boundary
         (w.r.t. a Cartesian projection) are considered.
      3) Determine label based on proximity between pillar and nucleus surface.

    Returns
    -------
    keep_pillar: bool
        False if the pillar should be skipped entirely.
    is_pillar_close: int or None
        1 if the pillar is deemed to be close enough to the nucleus surface, 0 otherwise.
        This label is meaningful ONLY if keep_pillar is True.
    idx: NDArray[int] or None
        Indices of the vertices in the sub-mesh, or None if skipped.
    """

    # 1) Generalized cylinder around given point p (e.g., pillar barycenter)
    idx = geometry_processing.find_nearest_submesh_in_generalized_cylinder(
        verts,
        faces,
        p,
        params.roi_length,
        params.roi_height,
    )
    verts_in_generalized_cylinder = verts[idx]
    if verts_in_generalized_cylinder.size == 0:
        # no mesh vertices -> skip pillar entirely
        return False, 0, None

    # 2) Surrounding coverage test (y,z only)
    res = is_p2_surrounded_by_p1_binned(
        p1=verts[:, 1:],
        p2=verts_in_generalized_cylinder[:, 1:],
        band_width=params.band_width,
        bins=params.bins,
        pad=params.pad,
        min_per_bin=params.min_per_bin,
    )
    if not res.get("surrounded", True):
        # this pillar is too close to the boundary -> skip pillar entirely
        return False, 0, idx

    # 3) Label this pillar
    if apply_proximity_criterion:
        mask = geometry_processing.points_within_epsilon(
            p1=verts_in_generalized_cylinder,
            p2=pillar,
            epsilon=params.epsilon,
        )
        is_pillar_close = int(bool(mask.any()))

    else:
        # proximity criterion is intentionally skipped
        is_pillar_close = None

    return True, is_pillar_close, idx


def compute_pillar_proximity_ratio(
    mesh_path: pathlib.Path,
    pillar_coords_path: pathlib.Path,
    out_dir: Optional[pathlib.Path] = None,
    params: Optional[ProcessingParams] = None,
    save_debug: bool = False,
) -> float:
    """
    Compute the pillar–mesh proximity ratio for a single (mesh, pillar_coords) pair.

    The function:
      - loads the nucleus surface mesh and pillar coordinates,
      - extracts, for each pillar, a local submesh within a generalized cylinder,
      - discards pillars not under the nucleus surface (surrounding coverage test),
      - labels each remaining pillar as 'proximal' if any vertex of the local
        submesh lies within distance epsilon of the pillar point cloud,
      - returns the ratio of 'proximal' pillars among all considered pillars.

    If save_debug is True and if out_dir is provided, it saves the following point clouds for debugging:
      - pillars.xyz
      - pillars_barycenters.xyz
      - verts_in_generalized_cylinders.xyz
      - verts_near_pillars.xyz

    Returns
    -------
    pillar_proximity_ratio : float
        Fraction of considered pillars that are proximal to the mesh surface.
        NaN if no pillars pass the surrounding coverage test.
    """
    if params is None:
        params = ProcessingParams()

    # Load mesh geometry
    mesh_set = pymeshlab.MeshSet()
    mesh_set.load_new_mesh(str(mesh_path))
    mesh = mesh_set.current_mesh()
    verts = np.array(mesh.vertex_matrix())
    faces = np.array(mesh.face_matrix())

    # Load pillar coordinates
    pillar_coords = np.load(pillar_coords_path)

    # Keep track of relevant pillars
    selected_pillars = []
    selected_pillars_barycenters = []
    selected_verts_in_generalized_cylinders = []
    selected_verts_near_pillars = []
    labels_list = []

    all_barycenters = []
    all_pillars = []
    potential_pillars_barycenters = []
    potential_verts_in_generalized_cylinders = []

    for key in pillar_coords.files:
        # Current pillar
        pillar = pillar_coords[key]  # shape (N_points_pillar, 3)
        all_pillars.append(pillar)

        # Compute pillar barycenter
        pillar_barycenter = np.mean(pillar, axis=0)  # shape (3,)
        all_barycenters.append(pillar_barycenter)

        # Assess pillar proximity to the nucleus surface
        keep_pillar, is_pillar_close, verts_in_generalized_cylinder_idx = assess_pillar_nucleus_contact(
            verts=verts,
            faces=faces,
            pillar=pillar,
            p=pillar_barycenter,
            params=params,
        )

        if verts_in_generalized_cylinder_idx is not None:
            potential_pillars_barycenters.append(pillar_barycenter)
            potential_verts_in_generalized_cylinders.append(verts[verts_in_generalized_cylinder_idx, :])

        if not keep_pillar:
            continue
        verts_in_generalized_cylinder = verts[verts_in_generalized_cylinder_idx, :]

        # Keep track of relevant data
        labels_list.append(is_pillar_close)
        selected_verts_near_pillars.append(verts_in_generalized_cylinder)
        selected_verts_in_generalized_cylinders.append(verts_in_generalized_cylinder)
        selected_pillars.append(pillar)
        selected_pillars_barycenters.append(pillar_barycenter)

    # Fraction of pillars close to the nucleus surface
    labels = np.asarray(labels_list, dtype=int)
    pillar_proximity_ratio = labels.mean() if labels.size > 0 else np.nan

    # Retrieve and save point clouds for debugging purposes
    if save_debug and out_dir is not None:
        pillars = np.vstack(selected_pillars) if selected_pillars else np.empty((0, 3))
        pillars_barycenters = (
            np.vstack(selected_pillars_barycenters) if selected_pillars_barycenters else np.empty((0, 3))
        )
        verts_in_generalized_cylinders = (
            np.vstack(selected_verts_in_generalized_cylinders)
            if selected_verts_in_generalized_cylinders
            else np.empty((0, 3))
        )
        verts_near_pillars = np.vstack(selected_verts_near_pillars) if selected_verts_near_pillars else np.empty((0, 3))

        # Save outputs for this mesh/pillar pair
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_dir / "selected_pillars.xyz", pillars)
        np.savetxt(out_dir / "selected_pillars_barycenters.xyz", pillars_barycenters)
        np.savetxt(out_dir / "selected_verts_in_generalized_cylinders.xyz", verts_in_generalized_cylinders)
        np.savetxt(out_dir / "selected_verts_near_pillars.xyz", verts_near_pillars)

        potential_pillars_barycenters = (
            np.vstack(potential_pillars_barycenters) if potential_pillars_barycenters else np.empty((0, 3))
        )
        potential_verts_in_generalized_cylinders = (
            np.vstack(potential_verts_in_generalized_cylinders)
            if potential_verts_in_generalized_cylinders
            else np.empty((0, 3))
        )
        all_pillars_barycenters = np.vstack(all_barycenters)
        all_pillars = np.vstack(all_pillars)
        np.savetxt(out_dir / "potential_pillars_barycenters.xyz", potential_pillars_barycenters)
        np.savetxt(out_dir / "potential_verts_in_generalized_cylinders.xyz", potential_verts_in_generalized_cylinders)
        np.savetxt(out_dir / "all_pillars_barycenters.xyz", all_pillars_barycenters)
        np.savetxt(out_dir / "all_pillars.xyz", all_pillars)

    return pillar_proximity_ratio


def make_cli() -> argparse.ArgumentParser:
    def existing_mesh_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Mesh file not found: {arg}")
        if p.suffix.lower() not in (".ply", ".obj", ".stl"):
            raise argparse.ArgumentTypeError(f"Mesh file '{arg}' must have a .ply, .obj or .stl extension.")
        return p

    def existing_pillar_coords_file(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Pillar coordinates file not found: {arg}")
        if p.suffix.lower() != ".npz":
            raise argparse.ArgumentTypeError(f"Pillar coordinates file '{arg}' must have a .npz extension.")
        return p

    cli = argparse.ArgumentParser(
        description=(
            "Compute, for one or more nucleus meshes, the fraction of pillars that are in "
            "proximity of the mesh surface.\n\n"
            "For each (mesh, pillar_coords) pair, this script:\n"
            "  1. Loads a 3D surface mesh of a nucleus.\n"
            "  2. Loads pillar coordinates from a .npz file.\n"
            "  3. For each pillar, extracts a local submesh in a generalized cylinder (rectangular base).\n"
            "  4. Discards pillars not under the nucleus.\n"
            "  5. Labels remaining pillars as 'proximal' if any vertex lies within a "
            "     distance epsilon of the pillar.\n"
            "  6. Computes the pillar proximity ratio (fraction of pillars labeled as proximal to the nucleus).\n"
            "  7. Saves per-pair point clouds and a global summary."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument(
        "--mesh",
        required=True,
        type=existing_mesh_file,
        nargs="+",
        help="One or more input surface meshes (accepted formats: .ply, .obj, .stl).",
    )

    cli.add_argument(
        "--pillar-coords",
        required=True,
        type=existing_pillar_coords_file,
        nargs="+",
        help="One or more pillar coordinate files in .npz format, "
        "e.g., *_pillar_physical_coords.npz. Must match number of meshes.",
    )

    cli.add_argument(
        "--out-dir",
        required=True,
        type=pathlib.Path,  # let us create it if needed
        help="Output directory where per-mesh results and summary will be stored.",
    )

    cli.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help=(
            "Threshold on the pillar proximity ratio to obtain a 0/1 classification per mesh. "
            "A mesh is classified as 1 if its proximity ratio >= threshold."
        ),
    )

    cli.add_argument(
        "--debug",
        action="store_false",
        help="If set, save various point clouds for debugging.",
    )

    return cli


def define_nucleus_name(mesh_path: pathlib.Path) -> str:
    # mesh_path = .../260204_HeLa_HP1aGFP_REP2_6h_1000nm_3umpitch_Z_stack4/nuc2/surface.ply
    nuc_dir = mesh_path.parent.name  # "nuc2"
    experiment_dir = mesh_path.parent.parent.name  # "260204_HeLa_HP1aGFP_REP2_6h_1000nm_3umpitch_Z_stack4"
    return f"{experiment_dir}_{nuc_dir}"


def process_one(
    mesh_path: pathlib.Path,
    pillar_path: pathlib.Path,
    out_root: pathlib.Path,
    params: ProcessingParams,
    threshold: float,
    debug: bool = False,
) -> Tuple[float, float]:

    # Define a per-nucleus output directory
    nuc_name = pathlib.Path(mesh_path).parent.name  # e.g. "nuc1"
    out_dir = out_root / pillar_path.stem.split("_nuc")[0] / nuc_name

    if debug:
        out_dir.mkdir(parents=True, exist_ok=True)

    proximity_ratio = compute_pillar_proximity_ratio(
        mesh_path=mesh_path,
        pillar_coords_path=pillar_path,
        out_dir=out_dir,
        params=params,
        save_debug=debug,
    )

    if np.isnan(proximity_ratio):
        cls = np.nan
    else:
        cls = 1 if proximity_ratio >= threshold else 0

    complete_nucleus_name = define_nucleus_name(mesh_path)
    print(
        f"{complete_nucleus_name}: proximity_ratio = {proximity_ratio:.3f}, " f"class = {cls} (threshold = {threshold})"
    )

    return proximity_ratio, cls


def main() -> None:
    params = ProcessingParams()
    parser = make_cli()
    args = parser.parse_args()
    print("")

    # Basic consistency check: meshes and pillar files must pair up
    if len(args.mesh) != len(args.pillar_coords):
        parser.error(
            f"--mesh (got {len(args.mesh)}) and --pillar-coords "
            f"(got {len(args.pillar_coords)}) must have the same length."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    proximity_ratios = []
    classifications = []

    for mesh_path, pillar_path in zip(args.mesh, args.pillar_coords):
        proximity_ratio, cls = process_one(
            mesh_path=mesh_path,
            pillar_path=pillar_path,
            out_root=args.out_dir,
            params=params,
            threshold=args.threshold,
            debug=args.debug,
        )
        proximity_ratios.append(proximity_ratio)

        # Classification based on threshold
        if np.isnan(proximity_ratio):
            cls = np.nan  # When np.nan, something is off...
        else:
            cls = 1 if proximity_ratio >= args.threshold else 0
        classifications.append(cls)

    fractions = np.array(proximity_ratios, dtype=float)
    classifications = np.array(classifications, dtype=float)  # keep as float so np.nan is allowed

    # Save summary arrays
    np.savetxt(
        args.out_dir / "pillar_proximity_ratios.txt",
        fractions,
        fmt="%f",
        delimiter="",
    )
    np.savetxt(
        args.out_dir / "classification_vector.txt",
        classifications,
        fmt="%.0f",  # prints 0/1; NaNs will be written as 'nan'
        delimiter="",
    )

    # Save mesh file names in the same order as the vectors above
    mesh_names = np.array([str(m) for m in args.mesh], dtype=object)
    np.savetxt(
        args.out_dir / "mesh_files.txt",
        mesh_names,
        fmt="%s",
        delimiter="",
    )

    print("\nSummary:")
    print("  Mesh files:", [define_nucleus_name(m) for m in args.mesh])
    print("  pillar proximity ratio:", fractions)
    print("  classification vector:", classifications)
    print(f"Statistics and mesh list saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
