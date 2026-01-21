import argparse
import pathlib
from typing import Tuple

import bioio_czi
import numpy as np
import pyclesperanto as cle
from bioio import BioImage
from numpy.typing import NDArray

use_gpu = True


def make_cli() -> argparse.ArgumentParser:
    def existing_npy(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Voxel coordinate file not found: {arg}")
        if p.suffix.lower() != ".npy":
            raise argparse.ArgumentTypeError(f"File '{arg}' does not have a .npy extension.")
        return p

    def existing_czi(arg: str) -> pathlib.Path:
        p = pathlib.Path(arg)
        if not p.exists():
            raise argparse.ArgumentTypeError(f"Image file not found: {arg}")
        if p.suffix.lower() != ".czi":
            raise argparse.ArgumentTypeError(f"File '{arg}' does not have a .czi extension.")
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
        description="The script reads a TXT file of voxel index triplets (assumed to encode a binary mask of a certain "
        "object, e.g., a cell nucleus) and a CZI image file. It outputs only the triplets that lie on the "
        "structure boundary. Boundary coordinates are suitable for downstream tasks such as surface "
        "approximation."
    )

    cli.add_argument(
        "coords",
        type=existing_npy,
        help="Path to the .npy file containing voxel coordinates (N x 3) in (Z,Y,X) order.\n"
        "These indexes can be used to define a binary mask.",
    )

    cli.add_argument(
        "czi",
        type=existing_czi,
        help="Path to the .czi image from which the voxel coordinates originated.",
    )

    cli.add_argument(
        "--output-folder",
        type=valid_folder,
        default=pathlib.Path.cwd(),
        help="Path to the output folder, where results will be saved.\n"
        "when not specified, the output will be saved in current working directory.",
    )

    return cli


def load_nucleus_coords(path: pathlib.Path) -> NDArray:
    if not path.exists():
        raise FileNotFoundError(f"Coordinate file not found: {path}")
    coords = np.load(path)
    return coords.astype(int)


def load_image_as_array(czi_path: pathlib.Path) -> Tuple[NDArray, NDArray]:
    if not czi_path.exists():
        raise FileNotFoundError(f"CZI file not found: {czi_path}")
    img = BioImage(str(czi_path), reader=bioio_czi.Reader)
    img_arr = img.data[0, 0, :, :, :].astype(np.uint8)
    voxel_sizes = np.array([img.physical_pixel_sizes.X, img.physical_pixel_sizes.Y, img.physical_pixel_sizes.Z])
    return img_arr, voxel_sizes


def coords_to_binary_label(coords: NDArray, shape: Tuple[int, int, int]) -> NDArray:
    """
    Convert coords (N,3) to a binary label volume of given shape.
    Assumes coords ordering is (Z, Y, X).
    """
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
        label_cl = cle.push(label_arr)
        edges_cl = cle.detect_label_edges(label_cl)
        edges = cle.pull(edges_cl)
    else:
        edges = cle.detect_label_edges(label_arr)
    coords = np.argwhere(edges > 0)
    return coords


def save_points(points: NDArray, out_path: pathlib.Path, fmt: str = "txt") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, points, fmt="%d", delimiter=" ")


if __name__ == "__main__":

    # Create the CLI parser
    args = vars(make_cli().parse_args())

    output_path = args["output_folder"] / args["coords"].stem.split("_nuc", 1)[0]
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / pathlib.Path(f"{args["coords"].stem}_boundary_points.txt")

    coords = load_nucleus_coords(args["coords"])
    img_arr, voxel_sizes = load_image_as_array(args["czi"])
    label = coords_to_binary_label(coords, img_arr.shape)
    pts_vox = detect_boundary_points_from_label(label, use_gpu=use_gpu)
    save_points(pts_vox, output_path)

    # Optionally print a short summary (remove if you prefer no output)
    print(f"Saved {pts_vox.shape[0]} boundary points to {output_path}")
