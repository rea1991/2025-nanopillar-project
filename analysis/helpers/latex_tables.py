import math
from typing import List, Optional, Tuple

import pandas as pd


def _fmt_median(x) -> str:
    return "" if pd.isna(x) else f"{x:.3f}"


def _fmt_count(x) -> str:
    if pd.isna(x):
        return ""
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}"


def _fmt_median_mean_sd(med, mean, sd) -> str:
    if pd.isna(med):
        return ""
    s = _fmt_count(med)
    if pd.isna(mean):
        return s
    if pd.isna(sd):
        return rf"{s} ({mean:.3f})"
    return rf"{s} ({mean:.3f} $\pm$ {sd:.3f})"


def _latex_escape(s: object) -> str:
    """Minimal escaping for LaTeX tables."""
    if s is None:
        return ""
    text = str(s)
    # Escape characters that are common in these tables
    # Order matters: escape backslash first
    text = text.replace("\\", r"\textbackslash ")
    for char, repl in [
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("$", r"\$"),
    ]:
        text = text.replace(char, repl)
    return text


def _choose_winner(
    p_less: float | pd.NA,
    stars_less: str,
    p_greater: float | pd.NA,
    stars_greater: str,
) -> Tuple[str, str, bool, bool]:
    """
    Decide which alternative ('less' or 'greater') is the 'winner' based on significance and p-values.

    Returns:
        winner_side: 'less', 'greater', or '' if no winner
        winner_stars: significance stars for the winner ('' if none)
        sig_less: bool, was 'less' significant at all?
        sig_greater: bool, was 'greater' significant at all?
    """
    sig_less = bool(stars_less)
    sig_greater = bool(stars_greater)

    if not (sig_less or sig_greater):
        return "", "", sig_less, sig_greater

    if sig_less and not sig_greater:
        return "less", stars_less, sig_less, sig_greater
    if sig_greater and not sig_less:
        return "greater", stars_greater, sig_less, sig_greater

    # Both significant: choose smaller p-value, or fall back to whichever is present
    if pd.notna(p_less) and pd.notna(p_greater):
        if p_less <= p_greater:
            return "less", stars_less, sig_less, sig_greater
        return "greater", stars_greater, sig_less, sig_greater

    if pd.notna(p_less):
        return "less", stars_less, sig_less, sig_greater
    if pd.notna(p_greater):
        return "greater", stars_greater, sig_less, sig_greater

    # Shouldn't really get here, but keep it safe
    return "", "", sig_less, sig_greater


# --- Formatting helpers for pitch/height ---
def _pitch_label(p: object) -> str:
    mapping = {
        "2um": r"2",
        "3um": r"3",
        "4um": r"4",
        "control": "Control",
    }
    p_str = str(p)
    return mapping.get(p_str, _latex_escape(p_str))


def _height_value(h: object) -> str:
    mapping = {
        "1000nm": "1.0",
        "1600nm": "1.6",
    }
    h_str = str(h)
    return mapping.get(h_str, _latex_escape(h_str))


def build_combined_mwu_latex_table(
    prop: str,
    res_less: pd.DataFrame,
    res_greater: pd.DataFrame,
) -> Optional[str]:
    """
    Given MWU results for one property (`less` and `greater`), build a combined 6h / 24h LaTeX table.
    Returns None if there is no data.
    """
    res_less = res_less.copy()
    res_greater = res_greater.copy()

    # --- Round numeric columns except p-values ---
    for df_dir in (res_less, res_greater):
        num_cols = df_dir.select_dtypes(include="number").columns
        p_cols = [c for c in num_cols if c in ("p_value", "p_adj_fdr_bh")]
        cols_to_round = [c for c in num_cols if c not in p_cols]
        df_dir[cols_to_round] = df_dir[cols_to_round].round(3)

    # --- Choose p columns ---
    p_col_less = "p_adj_fdr_bh" if "p_adj_fdr_bh" in res_less.columns else "p_value"
    p_col_greater = "p_adj_fdr_bh" if "p_adj_fdr_bh" in res_greater.columns else "p_value"

    key_cols = ["time_norm", "pitch", "height"]

    merge_cols_less = key_cols + ["U_stat", p_col_less, "signif_stars"]
    merge_cols_greater = key_cols + [p_col_greater, "signif_stars"]

    res_less_m = res_less[merge_cols_less].rename(
        columns={
            "U_stat": "U",
            p_col_less: "p_less",
            "signif_stars": "stars_less",
        }
    )
    res_greater_m = res_greater[merge_cols_greater].rename(
        columns={
            p_col_greater: "p_greater",
            "signif_stars": "stars_greater",
        }
    )

    merged = res_less_m.merge(res_greater_m, on=key_cols, how="inner")
    if merged.empty:
        return None

    prop_label = _latex_escape(prop)

    sub_6 = merged[merged["time_norm"] == "6 hours"].copy()
    sub_24 = merged[merged["time_norm"] == "24 hours"].copy()

    rename_6 = {
        "U": "U_6h",
        "p_less": "p_less_6h",
        "stars_less": "stars_less_6h",
        "p_greater": "p_greater_6h",
        "stars_greater": "stars_greater_6h",
    }
    rename_24 = {
        "U": "U_24h",
        "p_less": "p_less_24h",
        "stars_less": "stars_less_24h",
        "p_greater": "p_greater_24h",
        "stars_greater": "stars_greater_24h",
    }

    sub_6 = sub_6.rename(columns=rename_6)
    sub_24 = sub_24.rename(columns=rename_24)

    key_cols_ph = ["pitch", "height"]
    combined = sub_6[key_cols_ph + list(rename_6.values())].merge(
        sub_24[key_cols_ph + list(rename_24.values())],
        on=key_cols_ph,
        how="outer",
    )
    if combined.empty:
        return None

    rows = []
    for _, r in combined.iterrows():
        pitch_str = _pitch_label(r["pitch"])
        height_str = _height_value(r["height"])

        # 6h values
        U_6h = r.get("U_6h", pd.NA)
        p_less_6h = r.get("p_less_6h", pd.NA)
        stars_less_6h = r.get("stars_less_6h", "")
        p_greater_6h = r.get("p_greater_6h", pd.NA)
        stars_greater_6h = r.get("stars_greater_6h", "")

        U_6h_str = f"{U_6h:.3f}" if pd.notna(U_6h) else ""
        p_less_6h_str = f"{p_less_6h:.2e}" if pd.notna(p_less_6h) else ""
        p_greater_6h_str = f"{p_greater_6h:.2e}" if pd.notna(p_greater_6h) else ""

        winner_6h, winner_stars_6h, _, _ = _choose_winner(p_less_6h, stars_less_6h, p_greater_6h, stars_greater_6h)
        signif_6h = winner_stars_6h

        if winner_6h == "less" and p_less_6h_str:
            p_less_6h_str = rf"\textbf{{{p_less_6h_str}}}"
        elif winner_6h == "greater" and p_greater_6h_str:
            p_greater_6h_str = rf"\textbf{{{p_greater_6h_str}}}"

        # 24h values
        U_24h = r.get("U_24h", pd.NA)
        p_less_24h = r.get("p_less_24h", pd.NA)
        stars_less_24h = r.get("stars_less_24h", "")
        p_greater_24h = r.get("p_greater_24h", pd.NA)
        stars_greater_24h = r.get("stars_greater_24h", "")

        U_24h_str = f"{U_24h:.3f}" if pd.notna(U_24h) else ""
        p_less_24h_str = f"{p_less_24h:.2e}" if pd.notna(p_less_24h) else ""
        p_greater_24h_str = f"{p_greater_24h:.2e}" if pd.notna(p_greater_24h) else ""

        winner_24h, winner_stars_24h, _, _ = _choose_winner(
            p_less_24h, stars_less_24h, p_greater_24h, stars_greater_24h
        )
        signif_24h = winner_stars_24h

        if winner_24h == "less" and p_less_24h_str:
            p_less_24h_str = rf"\textbf{{{p_less_24h_str}}}"
        elif winner_24h == "greater" and p_greater_24h_str:
            p_greater_24h_str = rf"\textbf{{{p_greater_24h_str}}}"

        rows.append(
            {
                "pitch": pitch_str,
                "height": height_str,
                "U_6h": U_6h_str,
                "p_less_6h": p_less_6h_str,
                "p_greater_6h": p_greater_6h_str,
                "signif_6h": signif_6h,
                "U_24h": U_24h_str,
                "p_less_24h": p_less_24h_str,
                "p_greater_24h": p_greater_24h_str,
                "signif_24h": signif_24h,
            }
        )

    if not rows:
        return None

    n_rows = len(rows)

    tex_lines: List[str] = []
    tex_lines.append(r"\begin{table*}")
    tex_lines.append(r"\renewcommand{\arraystretch}{1.2}")
    tex_lines.append(r"\begin{tabular}{|c|c|c|c|c|c|c|c|c|c|c|}")
    tex_lines.append(r"\cline{4-11}")

    tex_lines.append(r"\multicolumn{3}{c}{} & " r"\multicolumn{4}{|c|}{6 h} & " r"\multicolumn{4}{|c|}{24 h} \\")
    tex_lines.append(r"\cline{4-11}")

    tex_lines.append(
        r"Property & "
        r"\makecell{Pitch\\(\micro{}m)} & "
        r"\makecell{Height\\(\micro{}m)} & "
        r"U & \makecell{Pr(>F)\\(less)} & "
        r"\makecell{Pr(>F)\\(greater)} & "
        r"\makecell{Signif\\(overall)} & "
        r"U & \makecell{Pr(>F)\\(less)} & "
        r"\makecell{Pr(>F)\\(greater)} & "
        r"\makecell{Signif\\(overall)} \\"
    )
    tex_lines.append(r"\hline")

    first = True
    for row in rows:
        pitch_str = row["pitch"]
        height_str = row["height"]

        U_6h = row["U_6h"]
        p_less_6h = row["p_less_6h"]
        p_greater_6h = row["p_greater_6h"]
        signif_6h = row["signif_6h"]

        U_24h = row["U_24h"]
        p_less_24h = row["p_less_24h"]
        p_greater_24h = row["p_greater_24h"]
        signif_24h = row["signif_24h"]

        if first:
            prop_cell = rf"\multirow{{{n_rows}}}{{*}}{{\rotatebox{{90}}{{{prop_label}}}}}"
            first = False
        else:
            prop_cell = ""

        line = (
            f"{prop_cell} & {pitch_str} & {height_str} & "
            f"{U_6h} & {p_less_6h} & {p_greater_6h} & {signif_6h} & "
            f"{U_24h} & {p_less_24h} & {p_greater_24h} & {signif_24h} \\\\"
        )
        tex_lines.append(line)

    tex_lines.append(r"\hline")
    tex_lines.append(r"\end{tabular}")
    tex_lines.append(r"\end{table*}")

    return "\n".join(tex_lines)


def build_median_latex_table(median_df, properties, what, mean_props: List[str] = None) -> str:
    """
    Build a single wide LaTeX table: rows = (time, pitch, height), columns = properties.
    Property names are rotated 90 degrees as headers, and the whole table is wrapped in
    \\resizebox so it still fits the page width even with many properties (e.g. condensates).

    NB: Despite its name, the table can also add means of a subset of properties in parentheses. This was necessary,
    for example, for the total number of condensates (for which median is not that representative).
    """
    mean_props = mean_props or []

    # TODO This should be adopted for plots too
    _HEADER_LABELS = {
        "volume_nucleus_um3": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Volume\\($\micro{}$m${}^3$)}",
        "major_axis_nucleus": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Major\\axis ($\micro{}$m${}$)}",
        "intermediate_axis_nucleus": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Intermediate\\axis ($\micro{}$m${}$)}",
        "minor_axis_nucleus": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Minor\\axis ($\micro{}$m${}$)}",
        "sphericity": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Sphericity}",
        "flatness": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Flatness}",
        "Distance_nuc_centroid_actin_plane": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Actin to\\nucleus centroid\\distance ($\micro{}$m)}",
        "tot_num_condensates": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Total number\\of HP1$\alpha$\\condensates}",
        "total_volume_condensates_scaled": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Total volume\\of HP1$\alpha$\\cond. scaled}",
        "p_minimal_distance_condensates_scaled": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Peripherical\\distance of HP1$\alpha$\\cond. scaled}",
        "mean_intensity_corrected": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Mean\\corrected\\intensity}",
        "volume_condensates_um3": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Volume\\of HP1$\alpha$ cond.\\($\micro{}$m${}^3$)}",
        "major_axis_HP1": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Major\\axis ($\micro{}$m)}",
        "intermediate_axis_HP1": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Intermediate\\axis ($\micro{}$m)}",
        "minor_axis_HP1": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Minor\\axis ($\micro{}$m)}",
        "r_dist_condensates_scaled": r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Radial distance\\of HP1$\alpha$\\cond. scaled}",
    }

    n_props = len(properties)
    col_spec = "|c|c|c|" + "c|" * n_props

    lines: List[str] = []
    lines.append(r"\begin{table*}")
    lines.append(r"\renewcommand{\arraystretch}{1.2}")
    lines.append(r"\centering")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\hline")

    prop_headers = " & ".join(
        _HEADER_LABELS.get(p, rf"\cellcolor{{ForestGreen!15}}\rotatebox{{90}}{{{_latex_escape(p)}}}")
        for p in properties
    )
    lines.append(
        r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Time} & "
        r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Pitch\\(\micro{}m)} & "
        r"\cellcolor{ForestGreen!15}\shortstack{\rule{0pt}{2.5ex}Height\\(\micro{}m)} & " + prop_headers + r" \\"
    )
    lines.append(r"\hline")

    for _, r in median_df.iterrows():
        time_str = "6h" if r["time_norm"] == "6 hours" else "24h"

        if r["pitch"] == "control":
            pitch_str = "Control"
            height_str = "--"
        else:
            pitch_str = _pitch_label(r["pitch"])
            height_str = _height_value(r["height"])

        # This chunk formats median values and, optionally, some mean values (in parentheses)
        val_strs = []
        for p in properties:
            if p in mean_props:
                val_strs.append(_fmt_median_mean_sd(r[p], r.get(f"{p}_mean", pd.NA), r.get(f"{p}_sd", pd.NA)))
            else:
                val_strs.append(_fmt_median(r[p]))

        line = f"{time_str} & {pitch_str} & {height_str} & " + " & ".join(val_strs) + r" \\"
        lines.append(line)

    lines.append(r"\hline")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    if mean_props:
        mean_props_labels = ", ".join(_latex_escape(p) for p in mean_props)  # or nicer display names if you have them
        caption = (
            rf"Median values of {what} properties per condition and time point, pooling all replicates. "
            rf"For {mean_props_labels}, the mean is additionally reported in parentheses."
        )
    else:
        caption = rf"Median values of {what} properties per condition and time point, pooling all replicates."

    lines.append(rf"\caption{{{caption}}}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)
