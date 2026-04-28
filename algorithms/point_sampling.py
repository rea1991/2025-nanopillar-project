# Copyright (C) 2025 Andrea Raffo <andrea.raffo@ibv.uio.no>
#
# SPDX-License-Identifier: MIT

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay, Voronoi


def farthest_point_in_shrunk_aabb(sites: NDArray[float], eps: float = 0.0) -> Tuple[NDArray[float], float]:
    """
    Find a point inside the axis-aligned bounding box of `sites` such that: 1) it is at least `eps` away from the
    box edges (i.e., inside the box shrunk by eps); 2) it maximizes the minimum Euclidean distance to the points in
    `sites`.

    Parameters
    ----------
    sites : NDArray[float]
        Array of 2D points with shape (N, 2). N must be >= 3.
    eps : float, optional
        Margin to shrink the bounding box on all sides. Must satisfy that the shrunk box is non-empty.

    Returns
    -------
    Tuple[NDArray[float], float]
        Tuple (pt, dist) where `pt` is a 2-array giving the coordinates of the chosen point (inside the shrunk box)
        and `dist` is the minimum Euclidean distance from `pt` to the points in `sites`.
    """
    pts = np.asarray(sites, dtype=float)
    if pts.size < 3:
        raise ValueError("There must be at least three points for a well-defined bounding box.")
    # TODO It should be checked that the points are in general position

    # Shrunk axis-aligned bounding box
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    xmin_s, ymin_s = xmin + eps, ymin + eps
    xmax_s, ymax_s = xmax - eps, ymax - eps
    if xmin_s >= xmax_s or ymin_s >= ymax_s:
        raise ValueError("epsilon too large: shrunk box is empty")

    def in_box(p):
        return (
            (p[0] >= xmin_s - 1e-12)
            and (p[0] <= xmax_s + 1e-12)
            and (p[1] >= ymin_s - 1e-12)
            and (p[1] <= ymax_s + 1e-12)
        )

    def dist_to_sites(p, sites_arr):
        # (sites_arr - p).T has shape (2,N); * unpacks that into two 1D arrays
        return np.min(np.hypot(*(sites_arr - p).T))

    box = np.array([[xmin_s, ymin_s], [xmax_s, ymin_s], [xmax_s, ymax_s], [xmin_s, ymax_s]])
    candidates = [tuple(c) for c in box]

    # Voronoi diagram of input points
    # NB: V.points = coordinates of input points
    # NB: V.vertices = coordinates of the Voronoi vertices
    V = Voronoi(pts)

    # 1) We start by adding Voronoi vertices as candidate points
    for v in V.vertices:
        if in_box(v):
            candidates.append(tuple(v))

    # 2) We also consider as potential candidates those points obtained by intersecting infinite ridges with the shrunk
    # axis-aligned bounding box

    # Barycenter of input points
    center = V.points.mean(axis=0)

    # Edges of the axis-aligned bounding box
    edges = [
        ((xmin_s, ymin_s), (xmax_s, ymin_s)),
        ((xmax_s, ymin_s), (xmax_s, ymax_s)),
        ((xmax_s, ymax_s), (xmin_s, ymax_s)),
        ((xmin_s, ymax_s), (xmin_s, ymin_s)),
    ]

    # Loop over simplexes and keep only those that are unbounded
    # NB: ridge points = indices of the points between which each Voronoi ridge lies
    # NB: ridge vertices = indices of the Voronoi vertices forming each Voronoi ridge
    for point_idx, simplex in zip(V.ridge_points, V.ridge_vertices):
        if -1 in simplex:  # The ridge is unbounded (goes to infinity)

            # Retrieve the two points defining the ridge
            i, j = point_idx
            p_i = pts[i]
            p_j = pts[j]

            # Build unit direction of the perpendicular bisector (ray direction)
            dir_vec = p_j - p_i
            normal = np.array([-dir_vec[1], dir_vec[0]])
            nrm = np.linalg.norm(normal)
            if nrm == 0:  # degenerate case (the two sites are coincident)
                continue
            normal /= nrm

            # Origin of the bisector ray
            mid = (p_i + p_j) / 2

            # Orient the ray consistently (pointing outward from the diagram center)
            if np.dot(center - mid, normal) > 0:
                normal = -normal

            # Intersect the ray mid + t*normal (t>=0) with each box edge segment
            for a, b in edges:
                a = np.array(a)
                b = np.array(b)
                s = b - a
                A = np.column_stack((normal, -s))
                if abs(np.linalg.det(A)) < 1e-12:  # parallel/numerical degenerate
                    continue
                sol = np.linalg.solve(A, a - mid)
                t = sol[0]
                u = sol[1]
                if t >= 0 and -1e-12 <= u <= 1 + 1e-12:
                    p_int = mid + t * normal
                    if in_box(p_int):  # check if the point is inside shrunk AABB
                        candidates.append(tuple(p_int))

    # Find a point maximizing the distances
    best_pt = None
    best_dist = -1.0
    for c in candidates:
        p = np.array(c)
        d = dist_to_sites(p, pts)
        if d > best_dist:
            best_dist = d
            best_pt = p.copy()
    return best_pt, float(best_dist)


def sample_k_farthest_points_in_shrunk_aabb(
    points: NDArray[float], k: int, eps: float = 0.0, avoid_prev: bool = True
) -> NDArray[float]:
    """
    Greedy farthest-point sampling inside the bounding box shrunk by `eps`.

    Each sampled point is chosen to maximize the minimum distance to the current set of sites. If `avoid_prev` is True,
    previously sampled points are added to the site set so subsequent samples avoid them (farthest-point sampling).
    If False, each sample only considers distance to the original `points`.

    Parameters
    ----------
    points : NDArray[float]
        Array of original 2D points with shape (N, 2).
    k : int
        Number of points to sample.
    eps : float, optional
        Margin to shrink the bounding box on all sides before sampling.
    avoid_prev : bool, optional
        Whether to include previously sampled points as sites.

    Returns
    -------
    NDArray[float]
        Array of sampled points with shape (k, 2).
    """
    orig = np.asarray(points, dtype=float)
    if orig.size == 0:
        raise ValueError("points must be non-empty")
    samples = []
    sites = orig.copy()
    for _ in range(k):
        pt, _ = farthest_point_in_shrunk_aabb(sites, eps=eps)
        samples.append(pt)
        if avoid_prev:
            sites = np.vstack((sites, pt))
    return np.asarray(samples)


def sample_centroids_from_filtered_triangulation(
    points: NDArray[float],
    equilateral_tol: Optional[float] = 1.05,
    min_edge_length: Optional[float] = 0.0,
) -> tuple[NDArray[float], Delaunay, NDArray[bool]]:
    """
    This function aims at sampling 2D points in-between (x,y)-projected barycentres of pillars. To do so, we apply a
    heuristic procedure: from a point cloud, compute Delaunay triangulation, keep only 'almost equilateral' triangles,
    and return their centroids.

    Parameters
    ----------
    points : NDArray[float]
        Array of 2D points, shape (N, 2).
    equilateral_tol : Optional[float]
        Threshold on ratio max_side/min_side. A triangle is kept if this ratio <= equilateral_tol. For example:
        - 1.0  -> only perfectly equilateral (numerically unrealistic)
        - 1.05 -> sides may differ up to 5%
        - 1.2  -> more permissive, up to 20% difference
    min_edge_length : Optional[float]
        Filter out triangles whose shortest edge is below this length (to avoid tiny degenerates near noise/duplicates).

    Returns
    -------
    centroids : NDArray[float]
        Centroids of triangles that pass the equilateral filter, shape is (K, 2).
    tri : scipy.spatial.Delaunay
        The Delaunay triangulation of the points.
    mask_equilateral : NDArray[bool]
        Boolean array of length tri.simplices.shape[0], True for triangles that passed the filter.
    """
    pts = np.asarray(points, dtype=float)
    tri = Delaunay(pts)
    centroids = []
    mask_equilateral = np.zeros(len(tri.simplices), dtype=bool)

    for k, simplex in enumerate(tri.simplices):
        p0 = pts[simplex[0]]
        p1 = pts[simplex[1]]
        p2 = pts[simplex[2]]

        # Side lengths
        a = np.linalg.norm(p1 - p0)
        b = np.linalg.norm(p2 - p1)
        c = np.linalg.norm(p0 - p2)
        lengths = np.array([a, b, c])

        # Skip very small triangles if desired
        if min_edge_length > 0.0 and lengths.min() < min_edge_length:
            continue

        # Check whether the triangle is 'almost equilateral'
        ratio = lengths.max() / lengths.min() if lengths.min() > 0 else np.inf
        if ratio <= equilateral_tol:
            mask_equilateral[k] = True
            ctri = (p0 + p1 + p2) / 3.0
            centroids.append(ctri)

    return np.array(centroids), tri, mask_equilateral


if __name__ == "__main__":

    # Parameters
    k = 20  # Number of points to sample
    eps = 0.05  # distance from axis-aligned bounding box edges

    # Define a random list of points:
    np.random.seed(0)
    pts = np.random.rand(30, 2)

    # Generate new points inside the bounding box shrunk by eps:
    new_pts = sample_k_farthest_points_in_shrunk_aabb(pts, k, eps=eps, avoid_prev=True)

    # Plot results
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pts[:, 0], pts[:, 1], c="C0", label="original points")
    ax.scatter(new_pts[:, 0], new_pts[:, 1], c="C3", s=80, marker="X", label="sampled points")
    for i, p in enumerate(new_pts):
        ax.annotate(str(i + 1), (p[0], p[1]), color="C3", fontsize=9, xytext=(4, 4), textcoords="offset points")

    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    xmin_s, ymin_s = xmin + eps, ymin + eps
    xmax_s, ymax_s = xmax - eps, ymax - eps

    rect_x = [xmin, xmax, xmax, xmin, xmin]
    rect_y = [ymin, ymin, ymax, ymax, ymin]
    rect_xs = [xmin_s, xmax_s, xmax_s, xmin_s, xmin_s]
    rect_ys = [ymin_s, ymin_s, ymax_s, ymax_s, ymin_s]
    ax.plot(rect_x, rect_y, c="k", lw=1, ls="--", label="original AABB")
    ax.plot(rect_xs, rect_ys, c="k", lw=1, label=f"shrunk AABB (eps={eps})")

    ax.set_aspect("equal", "box")
    ax.set_xlim(xmin - 0.05, xmax + 0.05)
    ax.set_ylim(ymin - 0.05, ymax + 0.05)

    # shrink axes width to make room on the right for the legend
    fig.subplots_adjust(right=0.75)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=True)
    plt.show()
