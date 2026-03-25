import numpy as np
from numpy.typing import NDArray


def mesh_xline_intersection(v: NDArray[float], f: NDArray[int], p0: NDArray[float]) -> NDArray[float]:
    """
    Intersect a straight line parallel to the x-axis and passing through p0 = (x0, y0, z0)
    with a triangle mesh given by a set of vertices v and a set of faces f, where f is an array of indices.
    Returns intersection points as an (N, 3) numpy array.
    """
    x0, y0, z0 = p0  # x0 isn't used in the computation; we solve for x

    # Triangle vertices in 3D
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]

    # Project to yz-plane
    v0_yz = v0[:, 1:3]
    v1_yz = v1[:, 1:3]
    v2_yz = v2[:, 1:3]

    # Edges in 2D (yz)
    e1 = v1_yz - v0_yz
    e2 = v2_yz - v0_yz

    # The point in yz-plane through which the line passes
    p_yz = np.array([y0, z0], dtype=float)

    # Vector from v0_yz to (y0, z0)
    p_rel = p_yz - v0_yz

    # Solve p_rel = alpha * e1 + beta * e2 in 2D, i.e., this system of linear equations:
    # [ e1x  e2x ] [alpha] = [p_rel_x]
    # [ e1y  e2y ] [beta ]   [p_rel_y]
    # by Cramer's rule

    # denom = det([e1, e2])
    denom = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]

    # Mask out degenerate projected triangles (zero or near-zero area in yz)
    mask_valid = np.abs(denom) > 1e-12
    denom_safe = denom[mask_valid]

    # Prepare alpha, beta arrays filled with NaN (for invalid triangles)
    alpha = np.full(f.shape[0], np.nan, dtype=float)
    beta = np.full(f.shape[0], np.nan, dtype=float)

    # Restrict to valid triangles
    p_rel_valid = p_rel[mask_valid]
    e1_valid = e1[mask_valid]
    e2_valid = e2[mask_valid]

    # Cramer's rule in 2D:
    alpha[mask_valid] = (p_rel_valid[:, 0] * e2_valid[:, 1] - p_rel_valid[:, 1] * e2_valid[:, 0]) / denom_safe
    beta[mask_valid] = (e1_valid[:, 0] * p_rel_valid[:, 1] - e1_valid[:, 1] * p_rel_valid[:, 0]) / denom_safe

    # Barycentric coordinates (for the full 3D triangle):
    # lam0 at v0, lam1 at v1, lam2 at v2
    lam1 = alpha
    lam2 = beta
    lam0 = 1.0 - alpha - beta

    # Check if the point is inside a triangle in barycentric coordinates
    # (allow small negative values up to -eps because of floating-point noise)
    eps = 1e-8
    inside = (lam0 >= -eps) & (lam1 >= -eps) & (lam2 >= -eps)

    # Only consider triangles that are non-degenerate AND contain the point
    idx = np.where(inside & mask_valid)[0]
    if idx.size == 0:
        return np.empty((0, 3), dtype=float)

    # Interpolate x using barycentric coordinates
    x0_tri = v0[idx, 0]
    x1_tri = v1[idx, 0]
    x2_tri = v2[idx, 0]
    lam0_i = lam0[idx]
    lam1_i = lam1[idx]
    lam2_i = lam2[idx]

    # x = lam0 * x(v0) + lam1 * x(v1) + lam2 * x(v2)
    x = lam0_i * x0_tri + lam1_i * x1_tri + lam2_i * x2_tri

    # Build intersection points: (x, y0, z0)
    xs = x.astype(float)
    ys = np.full_like(xs, y0, dtype=float)
    zs = np.full_like(xs, z0, dtype=float)
    pts = np.column_stack((xs, ys, zs))

    # Sort intersections along x (useful for closed surfaces with multiple intersections: enter/exit pairs)
    order = np.argsort(pts[:, 0])
    return pts[order]
