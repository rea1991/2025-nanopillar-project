import argparse
import logging
import pathlib

import numpy as np
import pymeshlab


def make_cli() -> argparse.ArgumentParser:
    def existing_txt(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Txt file not found: {arg}")
        if p.suffix.lower() != ".txt":
            raise argparse.ArgumentTypeError(f"File '{arg}' does not have a .txt extension.")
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
        type=existing_txt,
        help="Path to the .txt file containing boundary points (N x 3) in (Z,Y,X) order.",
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


if __name__ == "__main__":

    # Create the CLI parser
    args = vars(make_cli().parse_args())

    setup_logging(logging.DEBUG if args["verbose"] else logging.INFO)

    output_path_1 = str(
        args["output_folder"] / pathlib.Path(f"{args["coords"].stem.split("_bound", 1)[0]}_surface1.ply")
    )
    output_path_2 = str(
        args["output_folder"] / pathlib.Path(f"{args["coords"].stem.split("_bound", 1)[0]}_surface2.ply")
    )

    pts = np.loadtxt(args["coords"], dtype=float)
    logging.info("Loaded points array shape: %s", pts.shape)

    # MeshSet class: https://pymeshlab.readthedocs.io/en/latest/classes/meshset.html
    # Mesh class: https://pymeshlab.readthedocs.io/en/latest/classes/mesh.html#pmeshlab.Mesh
    m = pymeshlab.Mesh(vertex_matrix=pts)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(m)

    # Surface 1
    k_neighbors = 10
    smooth_iter = 0
    logging.info("Computing normals (k=%d, smoothiter=%d)...", k_neighbors, smooth_iter)
    ms.compute_normal_for_point_clouds(k=k_neighbors, smoothiter=smooth_iter)
    normals_m1 = ms.current_mesh().vertex_normal_matrix()
    logging.debug("Normals shape: %s", normals_m1.shape)
    logging.info("Running screened Poisson surface reconstruction...")
    ms.generate_surface_reconstruction_screened_poisson()
    logging.info("Computing principal curvature directions per vertex...")
    ms.compute_curvature_principal_directions_per_vertex(method=4, curvcolormethod=1)
    logging.info("Saving output mesh to %s", output_path_1)
    ms.save_current_mesh(output_path_1)

    # Surface 2
    logging.info("Inverting normals before reconstruction")
    normals_m2 = normals_m1 * -1
    m2 = pymeshlab.Mesh(vertex_matrix=pts, v_normals_matrix=normals_m2)
    ms.add_mesh(m2)
    logging.info("Running screened Poisson surface reconstruction...")
    ms.generate_surface_reconstruction_screened_poisson()
    logging.info("Computing principal curvature directions per vertex...")
    ms.compute_curvature_principal_directions_per_vertex(method=4, curvcolormethod=1)
    logging.info("Saving output mesh to %s", output_path_2)
    ms.save_current_mesh(output_path_2)

    logging.info("Done.")
