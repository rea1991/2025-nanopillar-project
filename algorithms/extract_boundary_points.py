import pathlib
from typing import Tuple

import bioio_czi
import numpy as np
import pyclesperanto as cle
from bioio import BioImage
from numpy.typing import NDArray

coords_path = pathlib.Path("data/input/250911_HeLaHp1_s2_p5_1600nm_4umpitch_4_nuc3_voxel_coords.npy")
czi_path = pathlib.Path("data/input/") / pathlib.Path(f"{coords_path.stem.split('_nuc', 1)[0]}.czi")

out_path = (
    pathlib.Path("output/3D/")
    / coords_path.stem.split("_nuc", 1)[0]
    / pathlib.Path(f"{coords_path.stem}_boundary_points.txt")
)

use_gpu = True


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

    coords = load_nucleus_coords(coords_path)
    img_arr, voxel_sizes = load_image_as_array(czi_path)
    label = coords_to_binary_label(coords, img_arr.shape)
    pts_vox = detect_boundary_points_from_label(label, use_gpu=use_gpu)
    save_points(pts_vox, out_path)

    # Optionally print a short summary (remove if you prefer no output)
    print(f"Saved {pts_vox.shape[0]} boundary points to {out_path}")
