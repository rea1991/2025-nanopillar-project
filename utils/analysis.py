import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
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

    import seaborn as sns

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

      1) overview_pillar_vs_interpillar.svg
         Grid of subplots; each panel shows paired pillar vs. interpillar distances for one (time, height, pitch)
         condition (lines + points).

      2) overview_boxplots_pillars_6h_24h.svg
         Two stacked panels:
           - Top: boxplots of d_pillars for all 6h conditions (REP1–REP3).
           - Bottom: boxplots of d_pillars for all 24h conditions.
         For each (height, pitch), the three REPs are shown side by side, and all boxes for that (height, pitch) share
         the same color (identical at 6h and 24h), defined via explicit hex codes.

      3) overview_boxplots_pillar_vs_interpillar_pairs_6h_24h.svg
         Two stacked panels (6h / 24h). For each (height, pitch), show a pair of boxplots: pillars vs. interpillars,
         with all REPs merged. The pillar and interpillar boxes for a given (height, pitch) share the same color as in
         plot 2).

      Legend:
         In 2) and 3), each panel has a legend in the upper left listing the (height, pitch) conditions with their
         corresponding colors.
    """

    import matplotlib.colors as mcolors
    from matplotlib.patches import Patch

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1) overview_pillar_vs_interpillar.svg ----------
    # Group raw pillar/interpillar distances by (time, height, pitch)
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

    # Sort groups for stable ordering
    sorted_items = sorted(groups.items())
    n_groups = len(sorted_items)

    # Grid: max 12 panels (3 x 4)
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

    print(f"\nSaved overview paired plot to: {out_path1}")

    # ---------- 2) and 3) boxplot overviews ----------

    def _height_group(h: str) -> str:
        """
        Map pillar_height to a coarse group label:
            '1000', '1600', or 'other',
        based on whether '1000' or '1600' appears in the string.
        Used only for ordering conditions along the x-axis.
        """
        hs = str(h)
        if "1000" in hs:
            return "1000"
        if "1600" in hs:
            return "1600"
        return "other"

    # ---------- 2) overview_boxplots_pillars_6h_24h.svg ----------
    # -----pillar-only boxplots (d_pillars per REP, 6h / 24h)-----
    def _collect_for_time_with_reps(time_value: str):
        """
        Helper for Figure 2 (pillar-only boxplots).
        For a given time ('6h' or '24h'), collect:

          - condition_labels: list of 'height\\npitch' strings in plotting order,
          - condition_heights: same-length list of raw pillar_height strings,
          - condition_pitches: same-length list of raw pitch strings,
          - cond_to_exp_to_vals: dict[label][experiment] -> list of d_pillars.

        Each label corresponds to one (time, height, pitch), and within each condition we keep d_pillars split by
        experiment (REP1, REP2, REP3).
        """
        # (time, h, p) -> {exp -> list[d_pillars]}
        tmp: Dict[Tuple[str, str, str], Dict[str, List[float]]] = {}

        for row in rows:
            t = row.get("time")
            h = row.get("pillar_height")
            p = row.get("pitch")
            exp = row.get("experiment")

            if t != time_value or h is None or p is None or exp is None:
                continue

            d1_str = (row.get("avg_dist_pillar_barycenters") or "").strip()
            if not d1_str:
                continue

            try:
                d1 = float(d1_str)
            except ValueError:
                continue

            key = (t, h, p)
            tmp.setdefault(key, {}).setdefault(exp, []).append(d1)

        if not tmp:
            return [], [], [], {}

        # Sort conditions by (height_group, pitch)
        cond_keys_sorted = sorted(
            tmp.keys(),
            key=lambda key: (_height_group(key[1]), key[2]),
        )

        condition_labels: List[str] = []
        condition_heights: List[str] = []
        condition_pitches: List[str] = []
        cond_to_exp_to_vals: Dict[str, Dict[str, List[float]]] = {}

        for t, h, p in cond_keys_sorted:
            label = f"{h}\n{p}"
            exp_to_vals = tmp[(t, h, p)]

            # Expect exactly REP1, REP2, REP3
            assert set(exp_to_vals.keys()) == {"REP1", "REP2", "REP3"}, (
                f"Condition (time={t}, h={h}, p={p}) does not have exactly REP1, "
                f"REP2, REP3: found {sorted(exp_to_vals.keys())}"
            )

            condition_labels.append(label)
            condition_heights.append(h)
            condition_pitches.append(p)
            cond_to_exp_to_vals[label] = exp_to_vals

        return condition_labels, condition_heights, condition_pitches, cond_to_exp_to_vals

    def _build_palette(labels, heights, time_label: str):
        """
        Returns (palette, order) where:
          - palette is a list of colors (one per unique label in x-axis order),
          - order is the list of unique labels in that order.

        Colors are assigned via explicit hex codes per (height, pitch) condition label. The `time_label` argument
        is present for backward compatibility but not used.
        """
        if not labels:
            return [], []

        # Unique categories in the order they appear
        unique_labels = list(dict.fromkeys(labels))

        # Explicit hex colors per condition label.
        # Keys must match exactly the labels f"{height}\\n{pitch}".
        # hex_for_label = {
        #     "1000nm\n2um": "#FDEDB7",
        #     "1000nm\n3um": "#FADA70",
        #     "1000nm\n4um": "#F8C828",
        #     "1600nm\n2um": "#AAD4C9",
        #     "1600nm\n3um": "#55A993",
        #     "1600nm\n4um": "#007E5D",
        # }
        # hex_for_label = {
        #     "1000nm\n2um": "#CEDDD8",
        #     "1000nm\n3um": "#9DBCB2",
        #     "1000nm\n4um": "#6C9A8B",
        #     "1600nm\n2um": "#F7DDD9",
        #     "1600nm\n3um": "#F0BBB3",
        #     "1600nm\n4um": "#E8998D",
        # }
        # hex_for_label = {
        #     "1000nm\n2um": "#FADAAA",
        #     "1000nm\n3um": "#F6B456",
        #     "1000nm\n4um": "#F18F01",
        #     "1600nm\n2um": "#ABD8E2",
        #     "1600nm\n3um": "#58B2C5",
        #     "1600nm\n4um": "#048BA8",
        # }
        hex_for_label = {
            "1000nm\n2um": "#FDCAAA",
            "1000nm\n3um": "#FC9655",
            "1000nm\n4um": "#FA6100",
            "1600nm\n2um": "#B1CAFA",
            "1600nm\n3um": "#6296F5",
            "1600nm\n4um": "#1461F0",
        }

        # Fallback color if a label is missing (should not happen ideally)
        default_hex = "#B0B0B0"

        label_to_color = {}
        for lbl in unique_labels:
            hex_color = hex_for_label.get(lbl, default_hex)
            label_to_color[lbl] = mcolors.to_rgba(hex_color)

        palette = [label_to_color[lbl] for lbl in unique_labels]
        return palette, unique_labels

    # Collect per-REP pillar data for 6h and 24h
    cond_labels_6h, cond_heights_6h, cond_pitches_6h, cond2exp2vals_6h = _collect_for_time_with_reps("6h")
    cond_labels_24h, cond_heights_24h, cond_pitches_24h, cond2exp2vals_24h = _collect_for_time_with_reps("24h")

    # Global color mapping: same color for same (height, pitch) at 6h and 24h
    all_labels = cond_labels_6h + cond_labels_24h
    all_heights = cond_heights_6h + cond_heights_24h
    palette_all, ordered_labels_all = _build_palette(all_labels, all_heights, time_label="global")
    label_to_color_global: Dict[str, object] = dict(zip(ordered_labels_all, palette_all))

    # Figure size based on max number of conditions
    n_conditions_6h = len(cond_labels_6h)
    n_conditions_24h = len(cond_labels_24h)
    max_conditions = max(n_conditions_6h, n_conditions_24h, 1)

    fig2, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(max(8, 0.8 * max_conditions), 8),
        sharey=True,
    )

    # Common y-limits and ticks for d_pillars
    y_min, y_max = 0.0, 2.5
    y_ticks = np.arange(y_min, y_max + 1e-6, 0.2)

    # --- Figure 2: pillar-only boxplots (per REP) ---
    def _plot_panel(
        ax,
        time_label: str,
        cond_labels: List[str],
        cond_heights: List[str],
        cond_pitches: List[str],
        cond2exp2vals: Dict[str, Dict[str, List[float]]],
        label_to_color_global: Dict[str, object],
    ):
        """
        Plot boxplots of d_pillars (split by REP) for one time point (6h or 24h).

        Returns a list of dicts describing the color used for each condition, suitable for writing to CSV.
        """
        if not cond_labels:
            ax.set_visible(False)
            return []

        # Use global mapping, but keep an ordered label list for plotting
        ordered_labels = list(dict.fromkeys(cond_labels))
        label_to_color = label_to_color_global

        # Map from label -> (height, pitch)
        label_to_height: Dict[str, str] = {}
        label_to_pitch: Dict[str, str] = {}
        for lbl, h, p in zip(cond_labels, cond_heights, cond_pitches):
            if lbl not in label_to_height:
                label_to_height[lbl] = h
                label_to_pitch[lbl] = p

        n_conditions = len(ordered_labels)
        spacing = 0.8
        base_positions = np.arange(n_conditions) * spacing

        # Box width and offsets for three experiments
        width = 0.2
        exps = ["REP1", "REP2", "REP3"]
        offsets = [-width, 0.0, width]  # left, center, right relative to base

        color_rows: List[Dict[str, object]] = []

        for i, label in enumerate(ordered_labels):
            color = label_to_color.get(label, "gray")
            exp_to_vals = cond2exp2vals[label]

            # Collect color info once per condition for CSV
            if isinstance(color, (list, tuple, np.ndarray)) and len(color) >= 3:
                r, g, b = color[:3]
                a = color[3] if len(color) > 3 else 1.0
            else:
                r, g, b, a = mcolors.to_rgba(color)
            color_hex = mcolors.to_hex((r, g, b, a), keep_alpha=True)

            color_rows.append(
                {
                    "time": time_label,
                    "height": label_to_height.get(label, ""),
                    "pitch": label_to_pitch.get(label, ""),
                    "label": label,
                    "color_r": float(r),
                    "color_g": float(g),
                    "color_b": float(b),
                    "color_a": float(a),
                    "color_hex": color_hex,
                }
            )

            # Plot the three boxplots for this condition
            for exp, offset in zip(exps, offsets):
                vals = exp_to_vals[exp]
                pos = base_positions[i] + offset

                bp = ax.boxplot(
                    vals,
                    positions=[pos],
                    widths=width * 0.9,
                    patch_artist=True,
                    showfliers=False,
                )

                for patch in bp["boxes"]:
                    patch.set(facecolor=color, edgecolor="black", alpha=0.8, linewidth=1.0)
                for whisker in bp["whiskers"]:
                    whisker.set(color="black", linewidth=1.0)
                for cap in bp["caps"]:
                    cap.set(color="black", linewidth=1.0)
                for median in bp["medians"]:
                    median.set(color="black", linewidth=1.2)

        # Legend (height, pitch) for this panel
        legend_handles = []
        for label in ordered_labels:
            color = label_to_color.get(label, "gray")
            if "\n" in label:
                h_str, p_str = label.split("\n", 1)
                if h_str == "1000nm":
                    h_str = "1.0um"
                elif h_str == "1600nm":
                    h_str = "1.6um"
            else:
                h_str, p_str = label, ""
            legend_label = f"height={h_str}, pitch={p_str}"
            legend_handles.append(Patch(facecolor=color, edgecolor="black", label=legend_label))

        ax.legend(
            handles=legend_handles,
            loc="upper left",
            fontsize=7,
            frameon=True,
        )

        ax.set_ylim(y_min, y_max)
        ax.set_yticks(y_ticks)
        ax.yaxis.grid(True, which="major", linestyle="--", color="0.5")
        ax.set_axisbelow(True)
        ax.set_ylabel("d_pillars")

        if time_label == "6h":
            ax.set_title("Pillar distances – 6h")
            ax.set_xticklabels([])
            ax.set_xlabel("")
        else:
            ax.set_title("Pillar distances – 24h")
            ax.set_xticks(base_positions)
            ax.set_xticklabels(ordered_labels, rotation=0)
            ax.set_xlabel("Condition (height, pitch)")

        return color_rows

    # Plot pillar-only boxplots (per REP) for 6h and 24h
    color_rows_6h = _plot_panel(
        ax_top,
        "6h",
        cond_labels_6h,
        cond_heights_6h,
        cond_pitches_6h,
        cond2exp2vals_6h,
        label_to_color_global,
    )
    color_rows_24h = _plot_panel(
        ax_bottom,
        "24h",
        cond_labels_24h,
        cond_heights_24h,
        cond_pitches_24h,
        cond2exp2vals_24h,
        label_to_color_global,
    )

    fig2.tight_layout()

    fname2 = "overview_boxplots_pillars_6h_24h.svg"
    out_path2 = out_dir / fname2
    fig2.savefig(out_path2, dpi=200)
    plt.close(fig2)

    print(f"\nSaved overview boxplots of pillar distances (6h / 24h) to: {out_path2}")

    # Save color mapping to CSV
    color_rows_all = (color_rows_6h or []) + (color_rows_24h or [])
    if color_rows_all:
        import pandas as pd

        df_colors = pd.DataFrame(color_rows_all)
        colors_path = out_dir / "boxplot_colors_by_condition.csv"
        df_colors.to_csv(colors_path, index=False)
        print(f"Saved boxplot color mapping to: {colors_path}")
    else:
        print("No colors to save (no conditions found).")

    # -------- 3) overview_boxplots_pillar_vs_interpillar_pairs_6h_24h.svg --------

    def _collect_merged_pillars_and_inters(time_value: str):
        """
        Helper for Figure 3 (pillar vs. interpillar pairs, REPs merged).
        For a given time ('6h' or '24h'), collect merged measurements per condition:

          - condition_labels: list of 'height\\npitch' in plotting order,
          - condition_heights: same-length list of raw pillar_height strings,
          - condition_pitches: same-length list of raw pitch strings,
          - cond_to_pillars: dict[label] -> list of d_pillars (all REPs merged),
          - cond_to_inters:  dict[label] -> list of d_inter (all REPs merged).

        All REPs for the same (time, height, pitch) are pooled into a single distribution per condition, separately
        for pillar and interpillar distances.
        """
        tmp_pillars: Dict[Tuple[str, str, str], List[float]] = {}
        tmp_inters: Dict[Tuple[str, str, str], List[float]] = {}

        for row in rows:
            t = row.get("time")
            h = row.get("pillar_height")
            p = row.get("pitch")

            if t != time_value or h is None or p is None:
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
            tmp_pillars.setdefault(key, []).append(d1)
            tmp_inters.setdefault(key, []).append(d2)

        if not tmp_pillars:
            return [], [], [], {}, {}

        # Sort conditions by (height_group, pitch)
        cond_keys_sorted = sorted(
            tmp_pillars.keys(),
            key=lambda key: (_height_group(key[1]), key[2]),
        )

        condition_labels: List[str] = []
        condition_heights: List[str] = []
        condition_pitches: List[str] = []
        cond_to_pillars: Dict[str, List[float]] = {}
        cond_to_inters: Dict[str, List[float]] = {}

        for t, h, p in cond_keys_sorted:
            label = f"{h}\n{p}"
            condition_labels.append(label)
            condition_heights.append(h)
            condition_pitches.append(p)
            cond_to_pillars[label] = tmp_pillars[(t, h, p)]
            cond_to_inters[label] = tmp_inters[(t, h, p)]

        return condition_labels, condition_heights, condition_pitches, cond_to_pillars, cond_to_inters

    # --- Figure 3: pillar vs. interpillar boxplot pairs (REPs merged) ---
    def _plot_panel_pairs(
        ax,
        time_label: str,
        cond_labels: List[str],
        cond_to_pillars: Dict[str, List[float]],
        cond_to_inters: Dict[str, List[float]],
        label_to_color_global: Dict[str, object],
    ):
        """
        Plot paired boxplots (pillar vs. interpillar) with all REPs merged, for one time point (6h or 24h).
        Colors are per (height, pitch) and shared with the pillar-only figure.
        """
        if not cond_labels:
            ax.set_visible(False)
            return

        ordered_labels = list(dict.fromkeys(cond_labels))
        label_to_color = label_to_color_global

        n_conditions = len(ordered_labels)
        spacing = 0.8
        base_positions = np.arange(n_conditions) * spacing

        width = 0.18
        offset_pair = 0.09  # half-spacing within each condition

        for i, label in enumerate(ordered_labels):
            color = label_to_color.get(label, "gray")
            vals_pillars = cond_to_pillars[label]
            vals_inters = cond_to_inters[label]

            pos_pillar = base_positions[i] - offset_pair
            pos_inter = base_positions[i] + offset_pair

            bp_pillar = ax.boxplot(
                vals_pillars,
                positions=[pos_pillar],
                widths=width * 0.9,
                patch_artist=True,
                showfliers=False,
            )
            bp_inter = ax.boxplot(
                vals_inters,
                positions=[pos_inter],
                widths=width * 0.9,
                patch_artist=True,
                showfliers=False,
            )

            for bp in (bp_pillar, bp_inter):
                for patch in bp["boxes"]:
                    patch.set(facecolor=color, edgecolor="black", alpha=0.8, linewidth=1.0)
                for whisker in bp["whiskers"]:
                    whisker.set(color="black", linewidth=1.0)
                for cap in bp["caps"]:
                    cap.set(color="black", linewidth=1.0)
                for median in bp["medians"]:
                    median.set(color="black", linewidth=1.2)

        # Legend (height, pitch) for this panel
        legend_handles = []
        for label in ordered_labels:
            color = label_to_color.get(label, "gray")
            if "\n" in label:
                h_str, p_str = label.split("\n", 1)
                if h_str == "1000nm":
                    h_str = "1.0um"
                elif h_str == "1600nm":
                    h_str = "1.6um"
            else:
                h_str, p_str = label, ""
            legend_label = f"height={h_str}, pitch={p_str}"
            legend_handles.append(Patch(facecolor=color, edgecolor="black", label=legend_label))

        ax.legend(
            handles=legend_handles,
            loc="upper left",
            fontsize=7,
            frameon=True,
        )

        ax.set_ylim(y_min, y_max)
        ax.set_yticks(y_ticks)
        ax.yaxis.grid(True, which="major", linestyle="--", color="0.5")
        ax.set_axisbelow(True)
        ax.set_ylabel("distance")

        if time_label == "6h":
            ax.set_title("Pillar vs interpillar distances – 6h (REPs merged)")
            ax.set_xticklabels([])
            ax.set_xlabel("")
        else:
            ax.set_title("Pillar vs interpillar distances – 24h (REPs merged)")
            ax.set_xticks(base_positions)
            ax.set_xticklabels(ordered_labels, rotation=0)
            ax.set_xlabel("Condition (height, pitch)")

    cond_labels_6h_pairs, cond_heights_6h_pairs, cond_pitches_6h_pairs, cond2pillars_6h, cond2inters_6h = (
        _collect_merged_pillars_and_inters("6h")
    )
    cond_labels_24h_pairs, cond_heights_24h_pairs, cond_pitches_24h_pairs, cond2pillars_24h, cond2inters_24h = (
        _collect_merged_pillars_and_inters("24h")
    )

    n_conditions_6h_pairs = len(cond_labels_6h_pairs)
    n_conditions_24h_pairs = len(cond_labels_24h_pairs)
    max_conditions_pairs = max(n_conditions_6h_pairs, n_conditions_24h_pairs, 1)

    fig_pairs, (ax_top_pairs, ax_bottom_pairs) = plt.subplots(
        2,
        1,
        figsize=(max(8, 0.8 * max_conditions_pairs), 8),
        sharey=True,
    )

    _plot_panel_pairs(
        ax_top_pairs,
        "6h",
        cond_labels_6h_pairs,
        cond2pillars_6h,
        cond2inters_6h,
        label_to_color_global,
    )
    _plot_panel_pairs(
        ax_bottom_pairs,
        "24h",
        cond_labels_24h_pairs,
        cond2pillars_24h,
        cond2inters_24h,
        label_to_color_global,
    )

    fig_pairs.tight_layout()
    fname_pairs = "overview_boxplots_pillar_vs_interpillar_pairs_6h_24h.svg"
    out_path_pairs = out_dir / fname_pairs
    fig_pairs.savefig(out_path_pairs, dpi=200)
    plt.close(fig_pairs)

    print(f"\nSaved overview boxplots (pillar vs interpillar pairs, REPs merged, 6h / 24h) to: {out_path_pairs}")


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


def _testing_generic_depths(
    rows: List[Dict[str, Optional[str]]],
    out_dir: Path,
    alpha: float,
    value_key: str,  # e.g., "avg_dist_pillar_barycenters"
    df_col_name: str,  # e.g., "d_pillars" or "d_inter"
    metric_label_for_print: str,  # e.g., "d_pillars" or "d_inter (interpillar distances)"
    anova_label: str,  # e.g., "d_pillars" or "d_inter"
    latex_caption: str,  # full LaTeX caption string
    latex_filename: str,  # e.g., "anova_pillars_xtable_style.tex"
    csv_filename: str,  # e.g., "anova_time_height_pitch_pillars.csv"
    table_label: str,  # e.g., "tab:anova_pillars"
) -> None:
    """
    Generic ANOVA helper for one distance metric y:

        y ~ C(time) * C(height) * C(pitch)

    Parameters control which column from `rows` is used, how it is named
    in the DataFrame and in outputs, and the filenames/labels for CSV
    and LaTeX exports.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    #  1) Build DataFrame with one row per valid measurement
    data_records = []
    for row in rows:
        t = row.get("time")
        h = row.get("pillar_height")
        p = row.get("pitch")
        if not t or not h or not p:
            continue

        val_str = (row.get(value_key) or "").strip()
        try:
            val = float(val_str)
        except ValueError:
            continue

        data_records.append(
            {
                df_col_name: val,
                "time": str(t),
                "height": str(h),
                "pitch": str(p),
            }
        )

    if not data_records:
        print(f"No valid rows with {df_col_name} and metadata to analyze in ANOVA.")
        return

    df = pd.DataFrame.from_records(data_records)

    # Drop any rows with NaN just in case
    df = df.dropna(subset=[df_col_name, "time", "height", "pitch"])
    if df.empty:
        print(f"All rows became NaN after cleaning; cannot run ANOVA for {df_col_name}.")
        return

    print(f"\n=== Factorial analysis of {metric_label_for_print} ===")
    print(f"Number of observations: {len(df)}")

    # Show basic description
    desc = df[df_col_name].describe()
    print(f"\nSummary of {df_col_name} (all conditions):")
    print(desc.to_string())

    # 2) Fit OLS model with categorical factors and all interactions
    # Formula: y ~ C(time)*C(height)*C(pitch)
    formula = f"{df_col_name} ~ C(time) * C(height) * C(pitch)"
    try:
        model = smf.ols(formula, data=df).fit()
    except Exception as e:
        print(f"Error fitting OLS model for {df_col_name}: {e}")
        return

    # Type II ANOVA
    try:
        anova_table = sm.stats.anova_lm(model, typ=2)
    except Exception as e:
        print(f"Error computing ANOVA table for {df_col_name}: {e}")
        return

    # 3) Format ANOVA table for printing / export
    anova_out = anova_table.copy()

    # Ensure mean_sq exists (statsmodels usually provides it, but be safe)
    if "mean_sq" not in anova_out.columns and {"sum_sq", "df"}.issubset(anova_out.columns):
        anova_out["mean_sq"] = anova_out["sum_sq"] / anova_out["df"]

    # Add significance codes column based on p-values, except for residuals
    signif_codes = []
    for idx, row in anova_out.iterrows():
        p = row.get("PR(>F)", np.nan)
        # Detect residual rows (often named 'Residual' or similar)
        is_resid = isinstance(idx, str) and "resid" in idx.lower()
        if is_resid or pd.isna(p):
            code = ""
        elif p < 0.001:
            code = "***"
        elif p < 0.01:
            code = "**"
        elif p < 0.05:
            code = "*"
        elif p < 0.1:
            code = "."
        else:
            code = " "
        signif_codes.append(code)

    anova_out["Signif"] = signif_codes

    # For residuals: do not show NaN for F / PR(>F); leave them blank
    mask_resid = anova_out.index.to_series().astype(str).str.contains("resid", case=False, na=False)

    if "F" in anova_out.columns:
        # allow empty strings without dtype error
        anova_out["F"] = anova_out["F"].astype(object)
        anova_out.loc[mask_resid, "F"] = ""

    if "PR(>F)" in anova_out.columns:
        anova_out["PR(>F)"] = anova_out["PR(>F)"].astype(object)
        anova_out.loc[mask_resid, "PR(>F)"] = ""

        # Format p-values in scientific notation (e.g. 1.23e-04)
        def _fmt_p(val):
            if val == "" or pd.isna(val):
                return val
            try:
                return f"{float(val):.2e}"
            except Exception:
                return val

        anova_out["PR(>F)"] = anova_out["PR(>F)"].map(_fmt_p)

    # Reorder columns: Df Sum Sq Mean Sq F value Pr(>F) Signif
    col_order = []

    # Reorder columns: Df Sum Sq Mean Sq F value Pr(>F) Signif
    col_order = []
    for c in ["df", "sum_sq", "mean_sq", "F", "PR(>F)", "Signif"]:
        if c in anova_out.columns:
            col_order.append(c)
    anova_out = anova_out[col_order]

    # 3) Print ANOVA table (formatted)
    print(f"\nANOVA table (Type II) for {formula}:")
    print(anova_out.to_string())
    print("\n## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1")

    # Mark significant effects at the chosen alpha
    if "PR(>F)" in anova_table.columns:
        sig_mask = anova_table["PR(>F)"] < alpha
        significant_effects = anova_table.index[sig_mask].tolist()

        if significant_effects:
            print(f"\nEffects on {anova_label} significant at alpha = {alpha:.3f}:")
            for eff in significant_effects:
                p_val = anova_table.loc[eff, "PR(>F)"]
                print(f"  {eff}: p = {p_val:.4g}")
        else:
            print(f"\nNo effects on {anova_label} significant at alpha = {alpha:.3f}.")
    else:
        print(f"\nWarning: ANOVA table for {anova_label} does not contain column 'PR(>F)'.")

    # 5) Prepare a cleaner version for LaTeX (xtable-like)
    table_for_latex = anova_out.copy()

    col_rename = {}
    if "df" in table_for_latex.columns:
        col_rename["df"] = "Df"
    if "sum_sq" in table_for_latex.columns:
        col_rename["sum_sq"] = "Sum Sq"
    if "mean_sq" in table_for_latex.columns:
        col_rename["mean_sq"] = "Mean Sq"
    if "F" in table_for_latex.columns:
        col_rename["F"] = "F value"
    if "PR(>F)" in table_for_latex.columns:
        col_rename["PR(>F)"] = "Pr(>F)"

    table_for_latex = table_for_latex.rename(columns=col_rename)

    from pandas.api.types import is_numeric_dtype

    for col in table_for_latex.columns:
        if is_numeric_dtype(table_for_latex[col]):
            table_for_latex[col] = table_for_latex[col].astype(float).round(4)

    # Build LaTeX string
    latex_str = table_for_latex.to_latex(
        index=True,
        float_format="%.4f",
        caption=latex_caption,
        label=table_label,
        escape=False,
        column_format=None,
    )

    # Append the significance codes line below the table
    latex_str += "\n\n## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n"

    latex_path = out_dir / latex_filename
    latex_path.write_text(latex_str)
    print(f"\nSaved LaTeX (xtable-style) ANOVA table for {df_col_name} to: {latex_path}")

    # 6) Save ANOVA table to CSV
    csv_path = out_dir / csv_filename
    try:
        anova_out.to_csv(csv_path)
        print(f"\nSaved ANOVA table for {df_col_name} to: {csv_path}")
    except Exception as e:
        print(f"Error saving ANOVA CSV for {df_col_name} to {csv_path}: {e}")


def testing_indentation_depths(
    rows: List[Dict[str, Optional[str]]],
    out_dir: Path,
    alpha: float = 0.05,
) -> None:
    """
    Wrapper around _testing_generic_depths for d_pillars
    (avg_dist_pillar_barycenters).
    """
    latex_caption = (
        "ANOVA table for indentation depth "
        "$d_{\\text{pillars}} \\sim "
        "C(\\text{time}) * C(\\text{height}) * C(\\text{pitch})$"
    )

    _testing_generic_depths(
        rows=rows,
        out_dir=out_dir,
        alpha=alpha,
        value_key="avg_dist_pillar_barycenters",
        df_col_name="d_pillars",
        metric_label_for_print="d_pillars",
        anova_label="d_pillars",
        latex_caption=latex_caption,
        latex_filename="anova_pillars_xtable_style.tex",
        csv_filename="anova_time_height_pitch_pillars.csv",
        table_label="tab:anova_pillars",
    )


def testing_interpillar_depths(
    rows: List[Dict[str, Optional[str]]],
    out_dir: Path,
    alpha: float = 0.05,
) -> None:
    """
    Wrapper around _testing_generic_depths for d_inter
    (avg_dist_inter_pillars).
    """
    latex_caption = (
        "ANOVA table for interpillar distance "
        "$d_{\\text{inter}} \\sim "
        "C(\\text{time}) * C(\\text{height}) * C(\\text{pitch})$"
    )

    _testing_generic_depths(
        rows=rows,
        out_dir=out_dir,
        alpha=alpha,
        value_key="avg_dist_inter_pillars",
        df_col_name="d_inter",
        metric_label_for_print="d_inter (interpillar distances)",
        anova_label="d_inter",
        latex_caption=latex_caption,
        latex_filename="anova_interpillars_xtable_style.tex",
        csv_filename="anova_time_height_pitch_interpillars.csv",
        table_label="tab:anova_interpillars",
    )
