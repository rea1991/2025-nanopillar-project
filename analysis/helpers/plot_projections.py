import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

THIS_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.abspath(os.path.join(THIS_DIR, "../../scratch/"))
sys.path.append(BASE_DIR)

from analysis.helpers import pillar_depths_analysis
from utils import meshlab_colormap


def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9\-_.]+", "_", s)


def load_condition_images(group_rows: List[Dict[str, Optional[str]]]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    around_images: List[np.ndarray] = []
    away_images: List[np.ndarray] = []

    for row in group_rows:
        around_path = row.get("projs_around_path")
        away_path = row.get("projs_away_path")

        if not around_path or not away_path:
            continue

        ap = Path(around_path)
        wp = Path(away_path)
        if not ap.is_file() or not wp.is_file():
            continue

        try:
            around = np.load(ap)
            away = np.load(wp)
        except Exception as e:
            print(f"Warning: failed to load {ap} or {wp}: {e}")
            continue

        around_images.append(around)
        away_images.append(away)

    return around_images, away_images


def add_scale_bar(
    ax: plt.Axes,
    image_shape: Tuple[int, int],
    roi_length: float,
    scale_bar_length_phys: float,
    label: str = "µm",
) -> None:
    H, W = image_shape
    scale_bar_px = W * (scale_bar_length_phys / roi_length)

    y_bar = H - H * 0.05
    x_start = W * 0.1
    x_end = x_start + scale_bar_px

    ax.plot(
        [x_start, x_end],
        [y_bar, y_bar],
        color="black",
        linewidth=2,
    )

    ax.text(
        (x_start + x_end) / 2.0,
        y_bar - H * 0.03,
        f"{scale_bar_length_phys:g} {label}",
        color="black",
        ha="center",
        va="bottom",
        fontsize=8,
    )


def normalize_images_for_plot(
    mean_around: np.ndarray,
    mean_away: np.ndarray,
    plot_mode: str,
    height: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    all_data = np.concatenate([mean_around.ravel(), mean_away.ravel()])
    data_max_abs = float(np.max(np.abs(all_data)))

    if plot_mode == "auto_range":
        max_abs = data_max_abs

    elif plot_mode == "fixed_by_height":
        if height == "1000nm":
            max_abs = 0.85
        elif height == "1600nm":
            max_abs = 3.5
        else:
            raise AttributeError(f"Case not handled in fixed_by_height: {height}")

    elif plot_mode == "standardize":
        max_abs = data_max_abs
        mean_around = mean_around / max_abs
        mean_away = mean_away / max_abs
        max_abs = 1.0

    else:
        raise ValueError(f"Unknown plot_mode: {plot_mode}")

    return mean_around, mean_away, max_abs


def plot_meshlab_projection(
    proj: np.ndarray,
    curvs: np.ndarray,
    cmap_full_data_range: Optional[bool] = True,
    plo: Optional[float] = 10.0,
    phi: Optional[float] = 90.0,
) -> Tuple[np.ndarray, ScalarMappable, str]:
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


def plot_colorbar_only(
    vmin: float,
    vmax: float,
    out_dir: Path,
    plot_mode: str,
    debug: bool = False,
) -> None:
    from matplotlib.colors import Normalize

    meshlab_cmap = meshlab_colormap.get_meshlab_cmap()
    norm = Normalize(vmin=vmin, vmax=vmax)

    # Create a separate, small figure just for the colorbar
    fig, ax = plt.subplots(figsize=(4, 0.25))  # width, height in inches
    fig.subplots_adjust(bottom=0.5)

    # Create a dummy scalar mappable for the colorbar
    sm = plt.cm.ScalarMappable(cmap=meshlab_cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=ax, orientation="horizontal")
    # You can customize the label if you want:
    # cbar.set_label("Your label here")

    fname = f"{plot_mode}-colorbar.svg"
    out_path = out_dir / fname

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    if debug:
        print(f"Saved horizontal colorbar plot (mode={plot_mode}) to: {out_path}")


def plot_mean_projections_meshlab(
    mean_around: np.ndarray,
    mean_away: np.ndarray,
    t: str,
    h: str,
    p: str,
    out_dir: Path,
    debug: bool = False,
) -> None:
    rgba_around, mappable_around, cbar_text = plot_meshlab_projection(
        proj=mean_around,
        curvs=mean_around.ravel(),
        cmap_full_data_range=True,
        plo=10.0,
        phi=90.0,
    )
    rgba_away, mappable_away, _ = plot_meshlab_projection(
        proj=mean_away,
        curvs=mean_away.ravel(),
        cmap_full_data_range=True,
        plo=10.0,
        phi=90.0,
    )

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    ax1, ax2 = axes

    ax1.imshow(rgba_around)
    ax1.set_title("Mean around pillars")
    ax1.axis("off")
    fig.colorbar(mappable_around, ax=ax1, fraction=0.046, pad=0.04, label=cbar_text)

    ax2.imshow(rgba_away)
    ax2.set_title("Mean away from pillars")
    ax2.axis("off")
    fig.colorbar(mappable_away, ax=ax2, fraction=0.046, pad=0.04, label=cbar_text)

    fig.suptitle(f"time={t}, height={h}, pitch={p}", fontsize=10)

    fname = f"meshlab-{sanitize(t)}-{sanitize(h)}-{sanitize(p)}.svg"
    out_path = out_dir / fname
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    if debug:
        print(f"Saved MeshLab-style projection plot for (time={t}, height={h}, pitch={p}) to: {out_path}")


def plot_mean_projections_standard(
    mean_around: np.ndarray,
    mean_away: np.ndarray,
    t: str,
    h: str,
    p: str,
    out_dir: Path,
    plot_mode: str,
    vmin: float,
    vmax: float,
    debug: bool = False,
) -> None:
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import Normalize

    meshlab_cmap = meshlab_colormap.get_meshlab_cmap()
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(8, 4))
    gs = gridspec.GridSpec(
        1,
        3,
        width_ratios=[1, 1, 0.05],
        wspace=0.2,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    im1 = ax1.imshow(mean_around, cmap=meshlab_cmap, norm=norm)
    ax1.set_title("Mean around pillars")
    ax1.axis("off")

    im2 = ax2.imshow(mean_away, cmap=meshlab_cmap, norm=norm)
    ax2.set_title("Mean away from pillars")
    ax2.axis("off")

    roi_length = 3.0
    scale_bar_length_phys = 1.0
    add_scale_bar(ax1, mean_around.shape, roi_length, scale_bar_length_phys)
    add_scale_bar(ax2, mean_away.shape, roi_length, scale_bar_length_phys)

    fig.colorbar(im1, cax=cax)
    fig.suptitle(f"time={t}, height={h}, pitch={p}", fontsize=10)

    fname = f"{plot_mode}-{sanitize(t)}-{sanitize(h)}-{sanitize(p)}.svg"
    out_path = out_dir / fname

    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message="This figure includes Axes that are not compatible with tight_layout",
        )
        fig.tight_layout()

    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    if debug:
        print(f"Saved mean projection plot for (time={t}, height={h}, pitch={p}, mode={plot_mode}) " f"to: {out_path}")


def plot_mean_projections(
    rows: List[Dict[str, Optional[str]]],
    out_dir: Path,
    plot_mode: str = "standardize",
    debug: bool = False,
) -> None:
    """
    Group by condition (time, pillar_height, pitch). For each condition:
      - load all projs_around and projs_away matrices
      - compute mean image for each
      - plot side-by-side "around-" and "between pillars" and save the figure in out_dir

    plot_mode has the following options:
    - "meshlab" – plots the images using the common colormap by MeshLab.
    - "auto_range" – use max_abs from the data for vmin, vmax.
    - "fixed_by_height" – set max_abs to 0.85 or 3.5 depending on h.
    - "standardize" – divide by max_abs so values are in [−1,1].

    Figures are saved as:
      mean_projections_time-<time>_height-<height>_pitch-<pitch>.png
    """

    # Build groups: key = (time, pillar_height, pitch)
    groups = pillar_depths_analysis.group_rows_by_condition(rows)
    if not groups:
        print("No rows with time, pillar_height, and pitch metadata to plot.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    if debug:
        print("\n=== Mean projection images per condition (time, height, pitch) ===")
    for (t, h, p), group_rows in sorted(groups.items()):

        around_images, away_images = load_condition_images(group_rows)
        if not around_images or not away_images:
            print(f"Skipping condition (time={t}, height={h}, pitch={p}): no valid images.")
            continue

        # Stack and compute mean images
        around_stack = np.stack(around_images, axis=0)  # (N, H, W)
        away_stack = np.stack(away_images, axis=0)  # (N, H, W)

        mean_around = np.mean(around_stack, axis=0)
        mean_away = np.mean(away_stack, axis=0)
        mean_around = pillar_depths_analysis.center_image_by_extremum_abs(mean_around)

        if plot_mode == "meshlab":
            plot_mean_projections_meshlab(mean_around, mean_away, t, h, p, out_dir, debug)
            continue

        mean_around, mean_away, max_abs = normalize_images_for_plot(mean_around, mean_away, plot_mode, h)
        vmin, vmax = -max_abs, max_abs
        plot_mean_projections_standard(mean_around, mean_away, t, h, p, out_dir, plot_mode, vmin, vmax, debug)
        plot_colorbar_only(vmin, vmax, out_dir, plot_mode, debug)
