"""
MeshLab curvature colormap
==========================
Based on the MeshLab / VCGlib source code. The following scripts were consulted:

- `src/meshlabplugins/filter_meshing/meshfilter.cpp`:
    - builds a histogram H of quality (curvature) values;
    - uses the 10th- and 90th- percentiles, denoted by `H.Percentile(0.1f)` and `H.Percentile(0.9f)`, as minq/maxq.

- `vcg/complex/algorithms/update/color.h`:
    - PerVertexQualityRamp calls `ComputePerVertexQualityMinMax(m)` per vertex `m`.

- In `vcg/space/color4.h`, `SetColorRamp` and `ColorRamp`:
  - apply piecewise-linear "red→green→blue" ramp over [minq, maxq];
  - clamp values outside the range.

The pipeline is:
  1. Compute curvature, which is stored as per-vertex quality scalar.
  2. Build a histogram of all quality values.
  3. Clip the range to [10th percentile, 90th percentile].
  4. Apply the red→yellow→green→cyan→blue ramp linearly over that range.
  5. Vertices below the 10th percentile are set to red. Vertices above the 90th percentile are set to blue.
"""

from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray


def _apply_ramp(t: NDArray[float]) -> NDArray[int]:
    """
    Map normalized scalars in [0, 1] to an RGBA “traffic” colormap. The ramp is piecewise-defined over four intervals:
    - Red → Yellow for $t \in [0.00, 0.25)$
    - Yellow → Green for $t \in [0.25, 0.50)$
    - Green → Cyan for $t \in [0.50, 0.75)$
    - Cyan → Blue for $t \in [0.75, 1.00]$

    Alpha is always 255 (fully opaque).

    Parameters
    ----------
    t : NDArray[float]
        Flat 1D array of floats, already clipped to $[0, 1]$.

    Returns
    -------
    NDArray[int]
        Array of shape $(N, 4)$, where each row is `[R, G, B, A]` corresponding to one input value in `t`.
    """
    r = np.zeros(len(t), dtype=np.uint8)
    g = np.zeros(len(t), dtype=np.uint8)
    b = np.zeros(len(t), dtype=np.uint8)
    a = np.full(len(t), 255, dtype=np.uint8)

    # Red → Yellow (t in [0.00, 0.25))
    m = t < 0.25
    s = t[m] / 0.25
    r[m] = 255
    g[m] = (255 * s).astype(np.uint8)
    b[m] = 0

    # Yellow → Green (t in [0.25, 0.50))
    m = (t >= 0.25) & (t < 0.50)
    s = (t[m] - 0.25) / 0.25
    r[m] = (255 * (1 - s)).astype(np.uint8)
    g[m] = 255
    b[m] = 0

    # Green → Cyan (t in [0.50, 0.75))
    m = (t >= 0.50) & (t < 0.75)
    s = (t[m] - 0.50) / 0.25
    r[m] = 0
    g[m] = 255
    b[m] = (255 * s).astype(np.uint8)

    # Cyan → Blue (t in [0.75, 1.00])
    m = t >= 0.75
    s = (t[m] - 0.75) / 0.25
    r[m] = 0
    g[m] = (255 * (1 - s)).astype(np.uint8)
    b[m] = 255

    return np.stack([r, g, b, a], axis=-1)


def color_ramp_array(
    values: NDArray[float],
    minq: Optional[float] = None,
    maxq: Optional[float] = None,
    percentile_clip: Tuple[float, float] = (10.0, 90.0),
) -> NDArray[int]:
    """
    Map a scalar array to RGBA colors using the MeshLab-style curvature colormap. The mapping is defined as follows:

    - The active value range is taken from the data percentiles
      `[percentile_clip[0], percentile_clip[1]]` (by default, 10th–90th).
    - Values below the lower bound map to red: $(255, 0, 0, 255)$.
    - Values above the upper bound map to blue: $(0, 0, 255, 255)$.
    - Values within the range are linearly remapped to $[0, 1]$ and passed to the internal piecewise ramp (Red → Yellow
      → Green → Cyan → Blue).

    If `minq` and/or `maxq` are provided, they override the percentile-based bounds for the lower and upper range
    respectively.

    Parameters
    ----------
    values : NDArray[float]
        Input scalar field of arbitrary shape (e.g., curvature values).
    minq : Optional[float]
        Lower bound for the color mapping. If `None`, it is computed as the `percentile_clip[0]`-th percentile of
        `values`.
    maxq : Optional[float]
        Upper bound for the color mapping. If `None`, it is computed as the `percentile_clip[1]`-th percentile of
        `values`.
    percentile_clip : Tuple[float, float]
        Pair `(low, high)` specifying which percentiles of the data define the active range when `minq` or `maxq` are
        not given.

    Returns
    -------
    NDArray[int]
        RGBA image.
    """
    values = np.asarray(values, dtype=float)
    original_shape = values.shape
    flat = values.ravel()

    # Determine range via percentiles (matching MeshLab's H.Percentile(0.1f/0.9f))
    if minq is None:
        minq = float(np.percentile(flat, percentile_clip[0]))
    if maxq is None:
        maxq = float(np.percentile(flat, percentile_clip[1]))

    # Normalize to [0, 1] and CLAMP (out-of-range → full Red or full Blue)
    if maxq == minq:
        t = np.zeros_like(flat)
    else:
        t = (flat - minq) / (maxq - minq)
    t = np.clip(t, 0.0, 1.0)

    rgba = _apply_ramp(t)
    return rgba.reshape(*original_shape, 4)


def get_meshlab_cmap(n: int = 256):
    """
    Construct a Matplotlib colormap that reproduces the MeshLab curvature ramp.

    The colormap samples the continuous ramp used by `_apply_ramp` over the interval $[0, 1]$, covering only the
    interior (non-clamped) region of the mapping:
    - $t = 0$ → red
    - $t \approx 0.25$ → yellow
    - $t \approx 0.50$ → green
    - $t \approx 0.75$ → cyan
    - $t = 1$ → blue

    Parameters
    ----------
    n : int
        Number of discrete color samples to generate across $[0, 1]$ (default: 256)."

    Returns
    -------
    matplotlib.colors.ListedColormap
        A `ListedColormap` instance named `"meshlab_curvature"` whose entries correspond to the sampled RGBA ramp.
    """
    from matplotlib.colors import ListedColormap

    t = np.linspace(0.0, 1.0, n)
    rgba = _apply_ramp(t) / 255.0
    return ListedColormap(rgba, name="meshlab_curvature")


def visualize(
    values: NDArray[float],
    percentile_clip: Tuple[float, float] = (10.0, 90.0),
    bins: int = 100,
    save_path: str = None,
) -> None:
    """
    Visualize a 1D array of scalar values using the MeshLab-style curvature colormap. The figure consists of two stacked
    panels:
    - Top panel: a color bar spanning the percentile-clipped range.
    - Bottom panel: a histogram of values where each bin is colored according to the same ramp, including clamping at
      the extremes.

    The active color range is defined by the percentiles `[percentile_clip[0], percentile_clip[1]]`.
    Values below this interval map to red, and values above it map to blue, matching the behavior used in
    `color_ramp_array`.

    Parameters
    ----------
    values : NDArray[float]]
        1D array of scalar values (e.g., curvature).
    percentile_clip : Tuple[float, float]
        Lower and upper percentiles used to define the active color range (default: 10, 90).
    bins : int
        Number of bins for the histogram (default: 100).
    save_path : str
        If not `None`, the figure is saved to this file path. The figure is always displayed at the end.

    Returns
    -------
    None
        The function is for visualization only; it does not return data.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    values = np.asarray(values, dtype=float).ravel()
    plo, phi = percentile_clip
    minq = float(np.percentile(values, plo))
    maxq = float(np.percentile(values, phi))

    print(f"Value range  : [{values.min():.3f}, {values.max():.3f}]")
    print(f"{plo:.0f}th percentile : {minq:.3f}  (values below → solid Red)")
    print(f"{phi:.0f}th percentile : {maxq:.3f}  (values above → solid Blue)")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 5),
        gridspec_kw={"height_ratios": [1, 4]},
    )
    fig.suptitle(
        f"MeshLab curvature colormap  —  {plo:.0f}th/{phi:.0f}th percentile clipping",
        fontsize=12,
    )

    # --- Panel 1: colour bar ---
    cmap = get_meshlab_cmap()
    norm = mpl.colors.Normalize(vmin=minq, vmax=maxq)
    cb = mpl.colorbar.ColorbarBase(axes[0], cmap=cmap, norm=norm, orientation="horizontal")
    cb.set_label(f"Curvature  [{plo:.0f}th–{phi:.0f}th pctile: {minq:.3f} to {maxq:.3f}]")
    axes[0].set_title("Color bar  (values outside range clamp to solid red or blue)", fontsize=9)

    # --- Panel 2: histogram coloured by the ramp ---
    counts, bin_edges = np.histogram(values, bins=bins)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_colors = color_ramp_array(bin_centres, minq=minq, maxq=maxq) / 255.0
    bar_width = bin_edges[1] - bin_edges[0]

    for centre, count, col in zip(bin_centres, counts, bin_colors):
        axes[1].bar(centre, count, width=bar_width, color=col[:3], edgecolor="none")

    axes[1].axvline(minq, color="k", ls="--", lw=1, label=f"{plo:.0f}th pctile ({minq:.3f})")
    axes[1].axvline(maxq, color="k", ls=":", lw=1, label=f"{phi:.0f}th pctile ({maxq:.3f})")
    axes[1].legend(fontsize=8)
    axes[1].xaxis.set_major_locator(MultipleLocator(0.2))
    axes[1].set_xlabel("Curvature value")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Distribution of curvature values", fontsize=9)

    # Rotate labels only on axes[1]
    for label in axes[1].get_xticklabels():
        label.set_rotation(45)
        label.set_fontsize(8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved to {save_path}")
    plt.show()


if __name__ == "__main__":
    path = "data/input/tests/verts_curvs.txt"
    curvature = np.loadtxt(path)
    visualize(curvature, bins=250, save_path="output/tests/meshlab_colormap_demo.png")
