from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from analysis.helpers import basics, layout

# ---Global style ---

fontsize = 6

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "axes.labelsize": fontsize,
        "legend.fontsize": fontsize,
        "xtick.labelsize": fontsize,
        "ytick.labelsize": fontsize,
        "axes.titlesize": fontsize,
        "legend.handlelength": 1.5,
    }
)

pd.set_option("display.max_rows", None, "display.max_columns", None)
pd.set_option("display.max_colwidth", None)


# --- Custom annotation function – two one-sided tests per pair ---


def add_mw_annotations(
    ax: plt.Axes,
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    order: List[str],
    pairs: List[Tuple[str, str]],
    correction: str = "fdr_bh",
    line_height: float = 0.03,
    line_offset: float = 0.01,
    text_offset: float = 0.005,
    fontsize: float = 6,
    line_width: float = 0.7,
    color_greater: str = "blue",
    color_less: str = "red",
) -> None:
    """
    Draw Mann–Whitney U annotations (lines + stars) for given pairs.

    For each pair, perform *both* one-sided tests:
      - alternative="less"
      - alternative="greater"

    Multiple-testing correction is applied separately to the two sets of p-values (less and greater), so this behaves
    like running the function twice: once with "less", once with "greater".

    Coloring:
      - If only "greater" is significant (adj p < 0.05) -> blue
      - If only "less"    is significant (adj p < 0.05) -> red
      - If both significant ⇒ pick the smaller adjusted p, but print a message so this can be discussed.
      - If neither significant ⇒ no line / no stars.
    """

    # Collect raw p-values for both directions
    less_pvals: List[float] = []
    greater_pvals: List[float] = []
    valid_pairs: List[Tuple[str, str]] = []

    for g1, g2 in pairs:
        vals1 = data.loc[data[x_col] == g1, y_col].dropna()
        vals2 = data.loc[data[x_col] == g2, y_col].dropna()
        if len(vals1) == 0 or len(vals2) == 0:
            continue

        # less / greater are defined as vals1 vs vals2
        stat_less, p_less = mannwhitneyu(vals1, vals2, alternative="less")
        stat_greater, p_greater = mannwhitneyu(vals1, vals2, alternative="greater")
        less_pvals.append(p_less)
        greater_pvals.append(p_greater)
        valid_pairs.append((g1, g2))

    if not valid_pairs:
        return

    # Multiple testing correction, done separately for 'less' and 'greater'
    if correction is None or len(less_pvals) == 1:
        less_p_adj = less_pvals
        greater_p_adj = greater_pvals
    else:
        _, less_p_adj, _, _ = multipletests(less_pvals, method=correction)
        _, greater_p_adj, _, _ = multipletests(greater_pvals, method=correction)

    # Use axis coordinates for y (0..1), data coords for x
    trans = ax.get_xaxis_transform()  # x in data, y in axes fraction
    base_y = 1.0

    for i, ((g1, g2), p_less_adj, p_greater_adj) in enumerate(zip(valid_pairs, less_p_adj, greater_p_adj)):
        sig_less = p_less_adj < 0.05
        sig_greater = p_greater_adj < 0.05

        if not sig_less and not sig_greater:
            continue

        if sig_less and not sig_greater:
            chosen_dir = "less"
            chosen_p = p_less_adj
            chosen_color = color_less
        elif sig_greater and not sig_less:
            chosen_dir = "greater"
            chosen_p = p_greater_adj
            chosen_color = color_greater
        else:
            # Both significant: choose the smaller p-value but print a message
            if p_less_adj <= p_greater_adj:
                chosen_dir = "less"
                chosen_p = p_less_adj
                chosen_color = color_less
            else:
                chosen_dir = "greater"
                chosen_p = p_greater_adj
                chosen_color = color_greater
            print(
                f"*** WARNING: {y_col} | {g1} vs {g2} | "
                f"both directions significant after correction: "
                f"p_less_adj={p_less_adj:.3g}, p_greater_adj={p_greater_adj:.3g}. "
                f"Using '{chosen_dir}' (p_adj={chosen_p:.3g}) for coloring."
            )

        star_text = basics.p_to_stars(chosen_p)
        if not star_text:
            continue

        x1 = order.index(g1)
        x2 = order.index(g2)

        # vertical position for this pair (stack them)
        y = base_y + line_offset + i * line_height
        y_text = y + text_offset

        # draw horizontal line (in axis coordinates for y)
        ax.plot(
            [x1, x2],
            [y, y],
            color=chosen_color,
            linewidth=line_width,
            transform=trans,
            clip_on=False,
        )

        # ticks at ends
        tick = 0.01  # in axis-fraction units
        ax.plot(
            [x1, x1],
            [y, y - tick],
            color=chosen_color,
            linewidth=line_width,
            transform=trans,
            clip_on=False,
        )
        ax.plot(
            [x2, x2],
            [y, y - tick],
            color=chosen_color,
            linewidth=line_width,
            transform=trans,
            clip_on=False,
        )

        # stars
        ax.text(
            (x1 + x2) / 2,
            y_text,
            star_text,
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=chosen_color,
            transform=trans,
            clip_on=False,
        )


def filter_intensity_outliers_per_condition(
    df_sub: pd.DataFrame,
    prop_name: str,
    cond_col: str = "condition_merged",
) -> pd.DataFrame:
    """
    Remove outliers per condition based on IQR (1.5 * IQR rule).
    """
    filtered_groups = []
    for cond in df_sub[cond_col].unique():
        g = df_sub[df_sub[cond_col] == cond]
        vals = g[prop_name].dropna()
        if len(vals) < 4:
            filtered_groups.append(g)
            continue
        q1 = vals.quantile(0.25)
        q3 = vals.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        keep = (g[prop_name] >= lower) & (g[prop_name] <= upper)
        filtered_groups.append(g[keep])

    if filtered_groups:
        return pd.concat(filtered_groups, ignore_index=True)
    return df_sub


def plot_violin_per_condition_with_time(
    df: pd.DataFrame,
    prop: str,
    what: str,  # "nuclei" or "condensates"
    out_dir: Path,
    separate_figures: bool = False,
) -> None:
    """
    Create two side-by-side violin plots (6h and 24h) with:
      - same colors
      - same x/y labels
      - Mann–Whitney stars vs control using custom code
      - titles "Time = 6 hours" and "Time = 24 hours"
    """

    # Subsets for 6h and 24h
    df_use = basics.prepare_for_condition_time(df)
    df_6h, df_24h = basics.split_by_time_6h_24h(df_use)

    # --- Remove outliers for INTENSITY-like properties ---
    if "intensity" in prop.lower():
        df_6h = filter_intensity_outliers_per_condition(df_6h, prop)
        df_24h = filter_intensity_outliers_per_condition(df_24h, prop)

    shared_colors = layout.get_shared_colors()
    x_order, xticks = layout.get_condition_order_and_labels()
    palette = {cond: shared_colors[i] for i, cond in enumerate(x_order)}

    # Pairs of comparison vs Control
    manual_pairs = [("Control", cond) for cond in x_order[1:]]

    png_dir = out_dir / "PNG" / what
    svg_dir = out_dir / "SVG" / what

    if not separate_figures:
        # --- Hard-coded figure layout and styling ---
        fig_width_mm = 210
        fig_height_mm = 50
        fig_width_inches = fig_width_mm / 25.4
        fig_height_inches = fig_height_mm / 25.4

        fig, (ax1, ax2) = plt.subplots(
            1,
            2,
            figsize=(fig_width_inches, fig_height_inches),
            sharey=True,
            dpi=300,
        )

        # --- 6 hours ---
        sns.violinplot(
            data=df_6h,
            x="condition_merged",
            y=prop,
            hue="condition_merged",
            order=x_order,
            palette=palette,
            width=0.7,
            linewidth=0.7,
            cut=0,
            inner="box",
            linecolor="black",
            dodge=False,
            legend=False,
            ax=ax1,
        )

        add_mw_annotations(
            ax=ax1,
            data=df_6h,
            x_col="condition_merged",
            y_col=prop,
            order=x_order,
            pairs=manual_pairs,
            correction="fdr_bh",
            line_height=0.06,
            line_offset=0.001,
            text_offset=-0.03,
            fontsize=fontsize,
            line_width=0.7,
            color_greater="blue",
            color_less="red",
        )

        # --- 24 hours ---
        sns.violinplot(
            data=df_24h,
            x="condition_merged",
            y=prop,
            hue="condition_merged",
            order=x_order,
            palette=palette,
            width=0.7,
            linewidth=0.7,
            cut=0,
            inner="box",
            linecolor="black",
            dodge=False,
            legend=False,
            ax=ax2,
        )

        add_mw_annotations(
            ax=ax2,
            data=df_24h,
            x_col="condition_merged",
            y_col=prop,
            order=x_order,
            pairs=manual_pairs,
            correction="fdr_bh",
            line_height=0.06,
            line_offset=0.001,
            text_offset=-0.03,
            fontsize=fontsize,
            line_width=0.7,
            color_greater="blue",
            color_less="red",
        )

        # --- Brackets and final layout ---
        bottom_bracket_lw = 0.7

        for ax in (ax1, ax2):
            ax.set_xticks(range(len(xticks)))
            ax.set_xticklabels(xticks)
            ax.set_xlabel(None)
            sns.despine(ax=ax)

            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_minor_locator(AutoMinorLocator(n=5))
            ax.grid(axis="y", which="major", linestyle="--", linewidth=0.7, alpha=0.7)
            ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.5, alpha=0.5)
            ax.tick_params(axis="y", which="minor", length=0)

            # Force y-axis range for mean_intensity_corrected only
            if prop == "mean_intensity_corrected":
                ax.set_ylim(0, 500)

            layout.add_height_brackets(ax, fontsize=fontsize, lw=bottom_bracket_lw)

        ax2.set_ylabel(None)

        # Optional titles
        # ax1.set_title("Time = 6 hours", pad=10)
        # ax2.set_title("Time = 24 hours", pad=10)

        # --- Legend for annotation colors ---
        legend_handles = [
            Patch(color="blue", label="Control > Condition (greater)"),
            Patch(color="red", label="Control < Condition (less)"),
        ]

        # Place legend at bottom center outside axes
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            frameon=False,
        )

        plt.subplots_adjust(bottom=0.3)

        # Save into figures/PNG/<what>/ and figures/SVG/<what>/
        png_path = png_dir / f"{prop}_violin_6h_24h.png"
        svg_path = svg_dir / f"{prop}_violin_6h_24h.svg"

        plt.savefig(png_path, bbox_inches="tight", dpi=300)
        plt.savefig(svg_path, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved figures to:\n  {png_path}\n  {svg_path}")

    else:
        # --- Same plot, but 6h and 24h saved as separate standalone figures ---
        bottom_bracket_lw = 0.7

        for df_time, time_tag in [(df_6h, "6h"), (df_24h, "24h")]:
            fig, ax = plt.subplots(figsize=(110 / 25.4, 50 / 25.4), dpi=300)

            sns.violinplot(
                data=df_time,
                x="condition_merged",
                y=prop,
                hue="condition_merged",
                order=x_order,
                palette=palette,
                width=0.7,
                linewidth=0.7,
                cut=0,
                inner="box",
                linecolor="black",
                dodge=False,
                legend=False,
                ax=ax,
            )

            add_mw_annotations(
                ax=ax,
                data=df_time,
                x_col="condition_merged",
                y_col=prop,
                order=x_order,
                pairs=manual_pairs,
                correction="fdr_bh",
                line_height=0.06,
                line_offset=0.001,
                text_offset=-0.03,
                fontsize=fontsize,
                line_width=0.7,
                color_greater="blue",
                color_less="red",
            )

            ax.set_xticks(range(len(xticks)))
            ax.set_xticklabels(xticks)
            ax.set_xlabel(None)
            sns.despine(ax=ax)

            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_minor_locator(AutoMinorLocator(n=5))
            ax.grid(axis="y", which="major", linestyle="--", linewidth=0.7, alpha=0.7)
            ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.5, alpha=0.5)
            ax.tick_params(axis="y", which="minor", length=0)

            if prop == "mean_intensity_corrected":
                ax.set_ylim(0, 500)

            layout.add_height_brackets(ax, fontsize=fontsize, lw=bottom_bracket_lw)

            legend_handles = [
                Patch(color="blue", label="Control > Condition (greater)"),
                Patch(color="red", label="Control < Condition (less)"),
            ]
            fig.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=2,
                frameon=False,
            )

            plt.subplots_adjust(bottom=0.35)

            png_path = png_dir / f"{prop}_violin_{time_tag}.png"
            svg_path = svg_dir / f"{prop}_violin_{time_tag}.svg"

            plt.savefig(png_path, bbox_inches="tight", dpi=300)
            plt.savefig(svg_path, bbox_inches="tight")
            plt.close(fig)

            print(f"Saved figure to:\n  {png_path}\n  {svg_path}")


def plot_counts_per_condition_replicate_with_time(
    df: pd.DataFrame,
    what: str,  # "nuclei" or "condensates"
    out_dir: Path,
) -> None:
    """
    Bar plots of the number of nuclei/condensates per condition and replicate,
    for 6 h (left) and 24 h (right).

    - x-axis: conditions, same structure as plot_violin_per_condition_with_time:
        Control,
        2um/3um/4um x 1000nm,
        2um/3um/4um x 1600nm
    - For each condition: one bar per replicate (REP1, REP2, REP3),
      all sharing the same condition color.
    - Left panel: 6 hours
    - Right panel: 24 hours
    """

    df_use = basics.prepare_for_condition_time(df)

    x_order, xticks = layout.get_condition_order_and_labels()
    shared_colors = layout.get_shared_colors()
    cond_color = {cond: shared_colors[i] for i, cond in enumerate(x_order)}

    # Count rows per (time, condition, replicate)
    counts_per_rep, _ = basics.compute_counts_per_rep_and_total(df_use)

    # Replicate order
    rep_order = ["REP1", "REP2", "REP3"]
    existing_reps = [r for r in rep_order if r in counts_per_rep["replicate"].unique()]
    if not existing_reps:
        existing_reps = sorted(counts_per_rep["replicate"].unique())

    # Figure layout
    fig_width_mm = 210
    fig_height_mm = 50
    fig_width_inches = fig_width_mm / 25.4
    fig_height_inches = fig_height_mm / 25.4

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(fig_width_inches, fig_height_inches),
        sharey=False,
        dpi=300,
    )

    # Helper to plot one time point
    def _plot_one_time(ax, time_label, title):
        sub = counts_per_rep[counts_per_rep["time_norm"] == time_label].copy()

        # Ensure all combinations of condition x replicate exist
        full_index = pd.MultiIndex.from_product(
            [x_order, existing_reps],
            names=["condition_merged", "replicate"],
        )

        sub = sub.set_index(["condition_merged", "replicate"]).reindex(full_index).reset_index()

        # Only 'count' should be filled with 0; keep strings as NaN for unused combos
        if "count" in sub.columns:
            sub["count"] = sub["count"].fillna(0).astype(int)
        else:
            sub["count"] = 0

        sns.barplot(
            data=sub,
            x="condition_merged",
            y="count",
            hue="replicate",
            order=x_order,
            hue_order=existing_reps,
            dodge=True,
            width=0.7,
            edgecolor="black",
            linewidth=0.7,
            ax=ax,
            legend=False,
        )

        # Make bar edges light gray
        for patch in ax.patches:
            patch.set_edgecolor("#737373")
            patch.set_linewidth(0.5)

        # Overwrite bar colors so each condition has the same color
        for patch in ax.patches:
            x_center = patch.get_x() + patch.get_width() / 2.0
            cond_idx = int(round(x_center))
            if 0 <= cond_idx < len(x_order):
                cond = x_order[cond_idx]
                patch.set_facecolor(cond_color[cond])

        # Mean across replicates for each condition
        mean_counts = sub.groupby("condition_merged")["count"].mean().reindex(x_order)

        # Group bar patches by condition (using x-position)
        bars_by_cond = {cond: [] for cond in x_order}
        for patch in ax.patches:
            x = patch.get_x()
            w = patch.get_width()
            x_center = x + w / 2.0
            cond_idx = int(round(x_center))
            if 0 <= cond_idx < len(x_order):
                cond = x_order[cond_idx]
                bars_by_cond[cond].append(patch)

        # Draw a horizontal line at the mean, from leftmost to rightmost bar
        for cond in x_order:
            bars = bars_by_cond.get(cond, [])
            if not bars:
                continue
            m = mean_counts.loc[cond]
            xmin = min(p.get_x() for p in bars)
            xmax = max(p.get_x() + p.get_width() for p in bars)

            ax.hlines(
                y=m,
                xmin=xmin - 0.1,
                xmax=xmax + 0.1,
                colors="black",
                linewidth=1.0,
                linestyles="--",
                zorder=5,
            )

        ax.set_xticks(range(len(xticks)))
        ax.set_xticklabels(xticks)
        ax.set_xlabel(None)
        ax.set_title(title, pad=6, fontsize=fontsize)
        sns.despine(ax=ax)

        # Y-axis ticks & grid similar to violin plots
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_minor_locator(AutoMinorLocator(n=5))
        ax.grid(axis="y", which="major", linestyle="--", linewidth=0.7, alpha=0.7)
        ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.tick_params(axis="y", which="minor", length=0)

        # Bottom brackets (same structure as in plot_violin_per_condition_with_time)
        bottom_bracket_lw = 0.7

        # Bottom brackets (same structure as in plot_violin_per_condition_with_time)
        layout.add_height_brackets(ax, fontsize=fontsize, lw=bottom_bracket_lw)

    _plot_one_time(ax1, "6 hours", "time = 6 hours")
    _plot_one_time(ax2, "24 hours", "time = 24 hours")

    ylabel = "Number of nuclei" if what == "nuclei" else "Number of condensates"
    ax1.set_ylabel(ylabel, fontsize=fontsize)
    ax2.set_ylabel(ylabel, fontsize=fontsize)
    plt.subplots_adjust(bottom=0.3)

    # Save into figures/PNG/<what>/ and figures/SVG/<what>/
    png_dir = out_dir / "PNG" / what
    svg_dir = out_dir / "SVG" / what

    png_path = png_dir / f"{what}_counts_per_condition_replicate_6h_24h.png"
    svg_path = svg_dir / f"{what}_counts_per_condition_replicate_6h_24h.svg"

    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved replicate-condition count figures to:\n  {png_path}\n  {svg_path}")
