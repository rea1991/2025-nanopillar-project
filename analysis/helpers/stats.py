from typing import Any, Dict, List

import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from analysis.helpers import basics

VALID_ALTERNATIVES = {"less", "greater", "two-sided"}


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
