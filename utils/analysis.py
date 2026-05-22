import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
from scipy.ndimage import shift


def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9\-_.]+", "_", s)


def group_rows_by_condition(
    rows: List[Dict[str, Optional[str]]],
) -> Dict[Tuple[str, str, str], List[Dict[str, Optional[str]]]]:
    groups: Dict[Tuple[str, str, str], List[Dict[str, Optional[str]]]] = {}
    for row in rows:
        # # Skip if classification is not 1
        # cls = row.get("classification")
        # if cls is None or int(cls) != 1:
        #     continue

        t = row.get("time")
        h = row.get("pillar_height")
        p = row.get("pitch")
        if not t or not h or not p:
            continue
        key = (t, h, p)
        groups.setdefault(key, []).append(row)
    return groups


def compare_pillar_vs_interpillar_depths(
    rows: List[Dict[str, Optional[str]]],
    out_dir: Path,
) -> None:
    """
    For rows that have both distances and valid time, pillar_height, and pitch, compute:

      - Differences d_pillars - d_inter
      - Group by (time, pillar_height, pitch)
      - For each group:
          n, mean(diffs), std(diffs), and paired test

    Prints the results to stdout and generates simple visualizations:
      - Paired plot (pillars vs. interpillars per sample)
      - Boxplot of differences (d_pillars - d_inter)
    """

    out_dir.mkdir(parents=True, exist_ok=True)

    alpha = 0.05  # significance threshold

    # Build groups: key = (time, pillar_height, pitch)
    groups: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = {}

    for row in rows:
        t = row.get("time")
        h = row.get("pillar_height")
        p = row.get("pitch")
        if t is None or h is None or p is None:
            continue

        d1_str = (row.get("avg_dist_pillar_barycenters") or "").strip()
        d2_str = (row.get("avg_dist_inter_pillars") or "").strip()

        if not d1_str or not d2_str:
            continue

        try:
            d1 = float(d1_str)
            d2 = float(d2_str)
        except ValueError:
            continue

        key = (t, h, p)
        groups.setdefault(key, []).append((d1, d2))

    if not groups:
        print("No valid rows with both distances and metadata to analyze.")
        return

    print("\n=== Paired analysis by (time, pillar_height, pitch) ===")
    for (t, h, p), pairs in sorted(groups.items()):
        data = np.array(pairs, dtype=float)
        d_pillars = data[:, 0]
        d_inter = data[:, 1]
        diffs = d_pillars - d_inter

        n = diffs.size
        mean_diff = float(np.mean(diffs))
        std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

        print(f"\nGroup time={t!r}, pillar_height={h!r}, pitch={p!r}:")
        print(f"  n = {n}")
        print(f"  mean(d_pillars - d_inter) = {mean_diff:.4g}")
        print(f"  std(d_pillars - d_inter)  = {std_diff:.4g}")

        if n < 2:
            print("  (n < 2: not enough data for a significance test)")
            # Still make a simple plot of the raw values for transparency
            _plot_group_pillar_vs_interpillar(
                d_pillars, d_inter, diffs, t, h, p, alpha=None, p_val=None, out_dir=out_dir
            )
            continue

        # Paired t-test: d_pillars vs d_inter
        t_res = stats.ttest_rel(d_pillars, d_inter, nan_policy="omit")
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)

        print(f"  paired t-test (alpha = {alpha:.3f}): t = {t_stat:.4g}, p = {p_val:.4g}")

        if p_val < alpha:
            print("  => Statistically significant difference between d_pillars and d_inter " f"(p < {alpha:.3f}).")
        else:
            print("  => No statistically significant difference between d_pillars and d_inter " f"(p >= {alpha:.3f}).")

        # Visualization for this group
        _plot_group_pillar_vs_interpillar(d_pillars, d_inter, diffs, t, h, p, alpha=alpha, p_val=p_val, out_dir=out_dir)


def _plot_group_pillar_vs_interpillar(
    d_pillars: np.ndarray,
    d_inter: np.ndarray,
    diffs: np.ndarray,
    t: str,
    h: str,
    p: str,
    alpha: Optional[float],
    p_val: Optional[float],
    out_dir: Path,
) -> None:
    """
    For one (time, height, pitch) group, make:
      - Paired scatter/line plot of pillars vs. interpillars.
      - Boxplot of differences (d_pillars - d_inter) with a reference line at 0.
    """
    n = len(diffs)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(8, 4))

    # Left: paired plot
    x_positions = [0, 1]
    for i in range(n):
        ax_left.plot(
            x_positions,
            [d_pillars[i], d_inter[i]],
            color="gray",
            alpha=0.5,
            linewidth=1,
        )
    ax_left.scatter(
        np.zeros(n),
        d_pillars,
        color="tab:blue",
        # label="pillars",
        zorder=3,
    )
    ax_left.scatter(
        np.ones(n),
        d_inter,
        color="tab:orange",
        # label="interpillars",
        zorder=3,
    )

    ax_left.set_xticks([0, 1])
    ax_left.set_xticklabels(["pillars", "interpillars"])
    ax_left.set_ylabel("distance")
    ax_left.set_title("Paired distances")
    ax_left.set_ylim(0.0, 2.5)

    # Right: distribution of differences (seaborn boxplot)
    sns.boxplot(y=diffs, ax=ax_right, width=0.5)
    ax_right.axhline(0.0, color="k", linestyle="--", linewidth=1)
    ax_right.set_xticks([0])
    ax_right.set_xticklabels(["pillars - inter"])
    ax_right.set_ylabel("difference")
    ax_right.set_ylim(-0.2, 1.8)
    title = "Differences"
    if alpha is not None and p_val is not None:
        title += f"\n(p = {p_val:.3g})"
    ax_right.set_title(title)

    fig.suptitle(f"time={t}, height={h}, pitch={p}", fontsize=10)
    fig.tight_layout()

    # Build a filename; include alpha/p_val marker if you like
    suffix = ""
    if alpha is not None and p_val is not None:
        suffix = "_sig" if p_val < alpha else "_ns"

    fname = f"paired-depths_time-{sanitize(t)}" f"_height-{sanitize(h)}" f"_pitch-{sanitize(p)}" f"{suffix}.svg"
    out_path = out_dir / fname

    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"Saved paired depth plot for (time={t}, height={h}, pitch={p}) to: {out_path}")


def compare_pillar_vs_interpillar_overview(
    rows: List[Dict[str, Optional[str]]],
    out_dir: Path,
) -> None:
    """
    Build overview plots over all (time, pillar_height, pitch) conditions:

      1) Figure with multiple subplots, each showing ONLY the paired scatter/line
         plot of pillar vs. interpillar distances for one condition.

      2) Figure with two stacked axes:
         - Top: boxplots of (d_pillars - d_inter) for all 6h conditions.
         - Bottom: boxplots of (d_pillars - d_inter) for all 24h conditions.

         Colors:
         - 6h, 1000 nm  -> shades of red
         - 6h, 1600 nm  -> shades of blue
         - 24h, 1000 nm -> shades of green
         - 24h, 1600 nm -> shades of purple
    """
    from matplotlib import cm

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Group data ----------
    groups: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = {}

    for row in rows:
        t = row.get("time")
        h = row.get("pillar_height")
        p = row.get("pitch")
        if t is None or h is None or p is None:
            continue

        d1_str = (row.get("avg_dist_pillar_barycenters") or "").strip()
        d2_str = (row.get("avg_dist_inter_pillars") or "").strip()
        if not d1_str or not d2_str:
            continue

        try:
            d1 = float(d1_str)
            d2 = float(d2_str)
        except ValueError:
            continue

        key = (t, h, p)
        groups.setdefault(key, []).append((d1, d2))

    if not groups:
        print("No valid rows with both distances and metadata to analyze.")
        return

    # sort groups for stable ordering
    sorted_items = sorted(groups.items())
    n_groups = len(sorted_items)

    # ---------------------------------------------------------------------
    # 1) Figure with multiple subplots: ONLY paired plots (pillars vs interpillars)
    # ---------------------------------------------------------------------
    max_panels = 12
    n_panels = min(n_groups, max_panels)
    n_rows, n_cols = 3, 4

    fig1, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(12, 8),
        sharey=True,
    )
    axes = np.array(axes).reshape(n_rows, n_cols)
    axes_flat = axes.ravel()

    for idx, ((t, h, p), pairs) in enumerate(sorted_items[:n_panels]):
        ax = axes_flat[idx]

        data = np.array(pairs, dtype=float)
        d_pillars = data[:, 0]
        d_inter = data[:, 1]
        n = len(d_pillars)

        x_positions = [0, 1]
        for i in range(n):
            ax.plot(
                x_positions,
                [d_pillars[i], d_inter[i]],
                color="gray",
                alpha=0.5,
                linewidth=1,
            )
        ax.scatter(
            np.zeros(n),
            d_pillars,
            color="tab:blue",
            zorder=3,
        )
        ax.scatter(
            np.ones(n),
            d_inter,
            color="tab:orange",
            zorder=3,
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["pillars", "interpillars"], rotation=45, ha="right")
        ax.set_ylim(0.0, 2.5)
        ax.set_title(f"time={t}\nh={h}, p={p}", fontsize=8)

        if idx % n_cols == 0:
            ax.set_ylabel("distance")

    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    fig1.suptitle("Paired pillar vs interpillar distances (all conditions)", fontsize=12)
    fig1.tight_layout(rect=[0, 0, 1, 0.95])

    fname1 = "overview_pillar_vs_interpillar.svg"
    out_path1 = out_dir / fname1
    fig1.savefig(out_path1, dpi=200)
    plt.close(fig1)

    print(f"Saved overview paired plot to: {out_path1}")

    # ---------------------------------------------------------------------
    # 2) Two stacked axes: boxplots of differences for 6h (top) and 24h (bottom)
    #    with color coding by (time, height), and three boxes per condition
    #    (REP1, REP2, REP3) side-by-side.
    # ---------------------------------------------------------------------

    def _height_group(h: str) -> str:
        """
        Normalize pillar_height into '1000', '1600', or 'other'
        based on whether '1000' or '1600' appears in the string.
        """
        hs = str(h)
        if "1000" in hs:
            return "1000"
        if "1600" in hs:
            return "1600"
        return "other"

    def _collect_for_time_with_reps(time_value: str):
        """
        For a given time ('6h' or '24h'), collect:
          - condition_labels: list of 'h=..., p=...' in plotting order,
          - condition_heights: same length list of raw pillar_height strings,
          - cond_to_exp_to_diffs: dict[label][experiment] -> list of diffs.

        Assumes every (time, h, p) has all three experiments REP1, REP2, REP3.
        """
        # (time, h, p) -> {exp -> list[diff]}
        tmp: Dict[Tuple[str, str, str], Dict[str, List[float]]] = {}
        # Also keep height for each condition
        cond_height: Dict[Tuple[str, str, str], str] = {}

        for row in rows:
            t = row.get("time")
            h = row.get("pillar_height")
            p = row.get("pitch")
            exp = row.get("experiment")

            if t != time_value or h is None or p is None or exp is None:
                continue

            d1_str = (row.get("avg_dist_pillar_barycenters") or "").strip()
            d2_str = (row.get("avg_dist_inter_pillars") or "").strip()
            if not d1_str or not d2_str:
                continue

            try:
                d1 = float(d1_str)
                d2 = float(d2_str)
            except ValueError:
                continue

            diff = d1 - d2
            key = (t, h, p)
            cond_height[key] = h
            tmp.setdefault(key, {}).setdefault(exp, []).append(diff)

        if not tmp:
            return [], [], {}

        # Sort conditions by (height_group, pitch) like before
        cond_keys_sorted = sorted(
            tmp.keys(),
            key=lambda key: (_height_group(key[1]), key[2]),
        )

        condition_labels: List[str] = []
        condition_heights: List[str] = []
        cond_to_exp_to_diffs: Dict[str, Dict[str, List[float]]] = {}

        for t, h, p in cond_keys_sorted:
            label = f"{h}\n{p}"
            exp_to_diffs = tmp[(t, h, p)]

            # Assert all three experiments are present and no others
            assert set(exp_to_diffs.keys()) == {"REP1", "REP2", "REP3"}, (
                f"Condition (time={t}, h={h}, p={p}) does not have exactly REP1, "
                f"REP2, REP3: found {sorted(exp_to_diffs.keys())}"
            )

            condition_labels.append(label)
            condition_heights.append(h)
            cond_to_exp_to_diffs[label] = exp_to_diffs

        return condition_labels, condition_heights, cond_to_exp_to_diffs

    # Determine horizontal size based on max number of conditions
    cond_labels_6h, cond_heights_6h, cond2exp2diffs_6h = _collect_for_time_with_reps("6h")
    cond_labels_24h, cond_heights_24h, cond2exp2diffs_24h = _collect_for_time_with_reps("24h")

    n_conditions_6h = len(cond_labels_6h)
    n_conditions_24h = len(cond_labels_24h)
    max_conditions = max(n_conditions_6h, n_conditions_24h, 1)

    fig2, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(max(8, 0.8 * max_conditions), 8),
        sharey=True,
    )

    # Common y-limits and ticks (denser ticks)
    y_min, y_max = -0.35, 2.3
    y_ticks = np.arange(y_min, y_max + 1e-6, 0.2)

    def _build_palette(labels, heights, time_label: str):
        """
        Returns (palette, order) where:
          - palette is a list of colors (one per unique label in x axis order),
          - order is the list of unique labels in x axis order,
        using different colormaps depending on (time, height_group).
        """
        if not labels:
            return [], []

        # Unique categories in the order they appear (seaborn uses this order by default)
        unique_labels = list(dict.fromkeys(labels))

        # Map each unique label to its height_group
        label_to_height_group: Dict[str, str] = {}
        for lbl, h in zip(labels, heights):
            if lbl not in label_to_height_group:
                label_to_height_group[lbl] = _height_group(h)

        # Collect labels by height_group
        height_groups_order = ["1000", "1600", "other"]
        height_group_to_labels: Dict[str, List[str]] = {hg: [] for hg in height_groups_order}
        for lbl in unique_labels:
            hg = label_to_height_group[lbl]
            height_group_to_labels.setdefault(hg, []).append(lbl)

        # Choose base colormaps per group depending on time
        if time_label == "6h":
            cmap_for_height_group = {
                "1000": cm.Reds,
                "1600": cm.Blues,
                "other": cm.Greys,
            }
        else:  # "24h"
            cmap_for_height_group = {
                "1000": cm.Greens,
                "1600": cm.Purples,
                "other": cm.Greys,
            }

        # Assign colors to each label
        label_to_color = {}
        for hg, labels_in_group in height_group_to_labels.items():
            if not labels_in_group:
                continue
            cmap = cmap_for_height_group.get(hg, cm.Greys)
            n = len(labels_in_group)
            # Avoid extremes (very light/very dark): use [0.3, 0.8]
            positions = np.linspace(0.3, 0.8, n)
            for lbl, pos in zip(labels_in_group, positions):
                label_to_color[lbl] = cmap(pos)

        palette = [label_to_color[lbl] for lbl in unique_labels]
        return palette, unique_labels

    def _plot_panel(
        ax,
        time_label: str,
        cond_labels: List[str],
        cond_heights: List[str],
        cond2exp2diffs: Dict[str, Dict[str, List[float]]],
    ):
        if not cond_labels:
            ax.set_visible(False)
            return

        palette, ordered_labels = _build_palette(cond_labels, cond_heights, time_label)
        label_to_color = dict(zip(ordered_labels, palette))

        n_conditions = len(ordered_labels)
        spacing = 0.8  # smaller -> triplets closer together
        base_positions = np.arange(n_conditions) * spacing

        # Box width and offsets for three experiments
        width = 0.2
        exps = ["REP1", "REP2", "REP3"]
        offsets = [-width, 0.0, width]  # left, center, right relative to base

        for i, label in enumerate(ordered_labels):
            color = label_to_color.get(label, "gray")
            exp_to_diffs = cond2exp2diffs[label]

            for exp, offset in zip(exps, offsets):
                diffs = exp_to_diffs[exp]
                pos = base_positions[i] + offset

                # One boxplot per (condition, experiment)
                bp = ax.boxplot(
                    diffs,
                    positions=[pos],
                    widths=width * 0.9,
                    patch_artist=True,
                    showfliers=False,
                )

                # Colored fill, black outlines
                for patch in bp["boxes"]:
                    patch.set(facecolor=color, edgecolor="black", alpha=0.8, linewidth=1.0)

                # Whiskers and caps: black
                for whisker in bp["whiskers"]:
                    whisker.set(color="black", linewidth=1.0)
                for cap in bp["caps"]:
                    cap.set(color="black", linewidth=1.0)

                # Median line: black
                for median in bp["medians"]:
                    median.set(color="black", linewidth=1.2)

        ax.axhline(0.0, color="k", linestyle="--", linewidth=1)
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(y_ticks)
        ax.yaxis.grid(True, which="major", linestyle="--", color="0.5")
        ax.set_axisbelow(True)  # ensure grid is behind the boxplots

        ax.set_ylabel("d_pillars - d_inter")

        if time_label == "6h":
            ax.set_title("Differences (d_pillars - d_inter) – 6h")
            ax.set_xticklabels([])
            ax.set_xlabel("")
        else:
            ax.set_title("Differences (d_pillars - d_inter) – 24h")
            ax.set_xticks(base_positions)
            ax.set_xticklabels(ordered_labels, rotation=0)
            ax.set_xlabel("Condition (height, pitch)")

    # Top: 6h
    _plot_panel(
        ax_top,
        "6h",
        cond_labels_6h,
        cond_heights_6h,
        cond2exp2diffs_6h,
    )

    # Bottom: 24h
    _plot_panel(
        ax_bottom,
        "24h",
        cond_labels_24h,
        cond_heights_24h,
        cond2exp2diffs_24h,
    )

    fig2.tight_layout()

    fname2 = "overview_boxplots_diffs_6h_24h.svg"
    out_path2 = out_dir / fname2
    fig2.savefig(out_path2, dpi=200)
    plt.close(fig2)

    print(f"Saved overview boxplots of differences (6h / 24h) to: {out_path2}")


def center_image_by_extremum_abs(img: np.ndarray) -> np.ndarray:
    """
    Recenters `img` so that the pixel with largest |intensity| is at the image center.
    Works for both positive and negative bumps.
    """
    img = np.asarray(img, dtype=float)
    h, w = img.shape

    abs_img = np.abs(img)
    max_idx = np.argmax(abs_img)
    y_max, x_max = np.unravel_index(max_idx, img.shape)

    x_center = (w - 1) / 2.0
    y_center = (h - 1) / 2.0

    shift_y = y_center - y_max
    shift_x = x_center - x_max

    return shift(img, shift=(shift_y, shift_x), order=3, mode="nearest")


import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def test_effects_on_diffs(
    rows: List[Dict[str, Optional[str]]],
    out_dir: Path,
    alpha: float = 0.05,
) -> None:
    """
    Test whether the difference d = d_pillars - d_inter depends on:
        - time,
        - pillar_height,
        - pitch,
    including all interactions, via an OLS model with categorical factors and ANOVA.

    Prints the ANOVA table to stdout and saves it as CSV in out_dir.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Build DataFrame with one row per valid measurement ----
    data_records = []
    for row in rows:
        t = row.get("time")
        h = row.get("pillar_height")
        p = row.get("pitch")

        d1_str = (row.get("avg_dist_pillar_barycenters") or "").strip()
        d2_str = (row.get("avg_dist_inter_pillars") or "").strip()

        if not t or not h or not p:
            continue
        if not d1_str or not d2_str:
            continue

        try:
            d1 = float(d1_str)
            d2 = float(d2_str)
        except ValueError:
            continue

        d = d1 - d2
        data_records.append(
            {
                "d": d,
                "time": str(t),
                "height": str(h),
                "pitch": str(p),
            }
        )

    if not data_records:
        print("No valid rows with both distances and metadata to analyze in ANOVA.")
        return

    df = pd.DataFrame.from_records(data_records)

    # Drop any rows with NaN just in case
    df = df.dropna(subset=["d", "time", "height", "pitch"])
    if df.empty:
        print("All rows became NaN after cleaning; cannot run ANOVA.")
        return

    print("\n=== Factorial analysis of d = d_pillars - d_inter ===")
    print(f"Number of observations: {len(df)}")

    # Show basic description
    desc = df["d"].describe()
    print("\nSummary of d (all conditions):")
    print(desc.to_string())

    # ---- Fit OLS model with categorical factors and all interactions ----
    # Formula: d ~ C(time)*C(height)*C(pitch)
    try:
        model = smf.ols("d ~ C(time) * C(height) * C(pitch)", data=df).fit()
    except Exception as e:
        print(f"Error fitting OLS model: {e}")
        return

    # Type II ANOVA is common for balanced-ish factorial designs.
    # You could switch to typ=3 if you need it.
    try:
        anova_table = sm.stats.anova_lm(model, typ=2)
    except Exception as e:
        print(f"Error computing ANOVA table: {e}")
        return

    # ---- Print ANOVA table ----
    print("\nANOVA table (Type II) for d ~ C(time)*C(height)*C(pitch):")
    print(anova_table.to_string())

    # Mark significant effects at the chosen alpha
    if "PR(>F)" in anova_table.columns:
        sig_mask = anova_table["PR(>F)"] < alpha
        significant_effects = anova_table.index[sig_mask].tolist()

        if significant_effects:
            print(f"\nEffects significant at alpha = {alpha:.3f}:")
            for eff in significant_effects:
                p_val = anova_table.loc[eff, "PR(>F)"]
                print(f"  {eff}: p = {p_val:.4g}")
        else:
            print(f"\nNo effects significant at alpha = {alpha:.3f}.")
    else:
        print("\nWarning: ANOVA table does not contain column 'PR(>F)'.")

    # ---- Save ANOVA table to CSV ----
    out_path = out_dir / "anova_time_height_pitch.csv"
    try:
        anova_table.to_csv(out_path)
        print(f"\nSaved ANOVA table to: {out_path}")
    except Exception as e:
        print(f"Error saving ANOVA CSV to {out_path}: {e}")
