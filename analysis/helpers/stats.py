from typing import Any, Dict, List

import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from analysis.helpers import basics

VALID_ALTERNATIVES = {"less", "greater", "two-sided"}

CONDENSATES_PROPERTIES = [
    "tot_num_condensates",
    "total_volume_condensates_scaled",
    "p_minimal_distance_condensates_scaled",
    "mean_intensity_corrected",
    "volume_condensates_um3",
    "major_axis_HP1",
    "intermediate_axis_HP1",
    "minor_axis_HP1",
    "r_dist_condensates_scaled",
]


def run_mw_tests_for_property(
    df: pd.DataFrame,
    prop: str,
    test_type: str = "less",  # 'less', 'greater', 'two-sided'
) -> pd.DataFrame:
    """
    Run Mann–Whitney tests for one property, comparing each (pitch, height) to control, separately for each time point
    ('6 hours', '24 hours').

    Multiple testing:
        Benjamini–Hochberg correction (fdr_bh) across all (time_norm, pitch, height) combinations for the given property
        and test_type.

    Returns:
        DataFrame with columns: property, time_norm, pitch, height, n_cond, n_control, U_stat, p_value, alternative,
        p_adj_fdr_bh, significant_fdr_0.05, signif_stars
    """
    if test_type not in VALID_ALTERNATIVES:
        raise ValueError(f"Invalid test_type {test_type!r}. Expected one of {sorted(VALID_ALTERNATIVES)}.")

    df_use = basics.prepare_for_condition_time(df)
    results: List[Dict[str, Any]] = []

    pitches = ["2um", "3um", "4um"]
    heights = ["1000nm", "1600nm"]
    time_labels = ["6 hours", "24 hours"]

    for time_label in time_labels:
        df_t = df_use.loc[df_use["time_norm"] == time_label]
        if df_t.empty:
            continue

        control_vals = df_t.loc[
            df_t["pitch"] == "control", prop
        ].dropna()  # Not all rows have measurements, because of the experiment
        if control_vals.empty:
            # No control at this time point -> skip
            continue

        for pitch in pitches:
            for height in heights:
                cond_mask = (df_t["pitch"] == pitch) & (df_t["pillar_height"] == height)
                cond_vals = df_t.loc[
                    cond_mask, prop
                ].dropna()  # Not all rows have measurements, because of the experiment
                if cond_vals.empty:
                    continue

                stat, p_val = mannwhitneyu(
                    cond_vals,
                    control_vals,
                    alternative=test_type,
                )

                results.append(
                    {
                        "property": prop,
                        "time_norm": time_label,
                        "pitch": pitch,
                        "height": height,
                        "n_cond": int(cond_vals.shape[0]),
                        "n_control": int(control_vals.shape[0]),
                        "U_stat": float(stat),
                        "p_value": float(p_val),
                        "alternative": test_type,
                    }
                )

    res = pd.DataFrame(results)
    if res.empty:
        # Return empty DataFrame with the expected columns for consistency
        return res

    # Multiple-testing correction across all time/condition combos for this property
    rej, p_adj, _, _ = multipletests(res["p_value"].values, method="fdr_bh")
    res["p_adj_fdr_bh"] = p_adj
    res["significant_fdr_0.05"] = rej
    res["signif_stars"] = res["p_adj_fdr_bh"].apply(basics.p_to_stars)

    return res


def compute_median_table(df: pd.DataFrame, properties: List[str], mean_props: List[str] = None) -> pd.DataFrame:
    """
    Compute, for each (time, pitch, height) condition, the median of each property, pooling all replicates together
    (i.e. the median is taken over all rows matching that condition/time, regardless of which replicate they came from).

    Returns a "long-ish" DataFrame with one row per (time_norm, pitch, height) and one column per property.

    NB: Despite its name, the table can also add means of a subset of properties in parentheses. This was necessary,
    for example, for the total number of condensates (for which median is not that representative).
    """
    mean_props = mean_props or []

    # (pitch, height) combos to report, in the order they should appear in the table.
    # height=None marks the control condition, which has no pillar height.
    _CONDITION_COMBOS = [("control", None)] + [
        (pitch, height) for pitch in ("2um", "3um", "4um") for height in ("1000nm", "1600nm")
    ]

    _TIME_LABELS = ["6 hours", "24 hours"]

    df_use = basics.prepare_for_condition_time(df)

    rows = []
    for time_label in _TIME_LABELS:
        df_t = df_use.loc[df_use["time_norm"] == time_label]

        for pitch, height in _CONDITION_COMBOS:
            if pitch == "control":
                mask = df_t["pitch"] == "control"
            else:
                mask = (df_t["pitch"] == pitch) & (df_t["pillar_height"] == height)

            sub = df_t.loc[mask]

            row = {
                "time_norm": time_label,
                "pitch": pitch,
                "height": height if height is not None else "",
            }
            for prop in properties:
                vals = sub[prop].dropna()
                row[prop] = float(vals.median()) if not vals.empty else float("nan")
                if prop in mean_props:
                    row[f"{prop}_mean"] = float(vals.mean()) if not vals.empty else float("nan")

            rows.append(row)

    return pd.DataFrame(rows)
