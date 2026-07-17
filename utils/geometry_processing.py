import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def points_within_epsilon(p1: NDArray[float], p2: NDArray[float], epsilon: float) -> NDArray[bool]:
    """
    For each point in p1, check whether there exists at least one point in p2 within Euclidean distance epsilon.

    Parameters
    ----------
    p1: NDArray[float]
        Query points.
    p2: NDArray[float]
        Reference points used to build the KD-tree.
    epsilon : float
        Radius within which to search for neighbors.

    Returns
    -------
    NDArray[bool]
        Boolean mask where True means the corresponding point in p1 has at least one neighbor in p2 within distance
        epsilon.
    """

    assert p1.ndim == 2 and p1.shape[1] == 3
    assert p2.ndim == 2 and p2.shape[1] == 3

    if len(p1) == 0:
        return np.zeros(0, dtype=bool)
    if len(p2) == 0:
        return np.zeros(len(p1), dtype=bool)

    # kd-tree for quick nearest-neighbor lookup
    tree = cKDTree(p2)

    # Find all points in A within distance r of point(s) B
    neighbors = tree.query_ball_point(p1, r=epsilon, return_length=False)  # list of lists

    return np.array([len(nb) > 0 for nb in neighbors], dtype=bool)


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
    # If fewer than 3 channels, pad to 3 channels by repetition (1 channel) or averaging (two channels)
    if n_channels == 1:
        img_3 = np.repeat(img, 3, axis=2)
    elif n_channels == 2:
        # Pad the 3rd channel with the mean of the first two
        img_3 = np.concatenate([img, img.mean(axis=2, keepdims=True)], axis=2)
    else:
        raise ValueError(f"Unexpected number of channels: {n_channels}")

    # mask where we had fill_value
    # If fv has fewer than 3 channels, repeat; if more, truncate
    if fv.ndim == 0:
        fv_3 = np.repeat(fv[None], 3, axis=0)
    else:
        if fv.size < 3:
            fv_3 = np.repeat(fv, 3)[:3]
        else:
            fv_3 = fv[:3]
    mask = np.all(img_3 == fv_3[None, None, :], axis=2).astype("uint8")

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
