from typing import Tuple

import pandas as pd

from analysis.helpers import basics


def _summary_for_time(
    counts_per_rep: pd.DataFrame,
    counts_merged: pd.DataFrame,
    time_label: str,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """
    Return ((min_rep, max_rep, median_rep), (min_tot, max_tot, median_tot)) for a given normalized time label, e.g.,
    "6 hours" or "24 hours".
    """
    rep_mask = counts_per_rep["time_norm"] == time_label
    tot_mask = counts_merged["time_norm"] == time_label

    rep_counts = counts_per_rep.loc[rep_mask, "count"]
    tot_counts = counts_merged.loc[tot_mask, "count_total"]

    # If there are no counts for this time, return NaNs / zeros or raise – here we use NaN
    if rep_counts.empty or tot_counts.empty:
        return ((float("nan"), float("nan"), float("nan")), (float("nan"), float("nan"), float("nan")))

    rep_summary = basics.summary_from_series(rep_counts)
    tot_summary = basics.summary_from_series(tot_counts)

    return rep_summary, tot_summary


def print_object_count_summary(df: pd.DataFrame, label: str) -> None:
    """
    Shared summary for nuclei / condensates:

    (1) Across all conditions and replicates: min, max, median of per-condition/per-replicate counts.
    (2) Across all conditions, with replicates merged: min, max, median of per-condition total counts.
    """

    # df is assumed prepared: already filtered and has experiment/replicate
    df_use = df.copy()
    df_use["condition_merged"] = df_use.apply(basics.to_condition, axis=1)

    time_col = basics.detect_time_column(df_use)
    df_use["time_norm"] = df_use[time_col].apply(basics.normalize_time)

    counts_per_rep, counts_merged = basics.compute_counts_per_rep_and_total(df_use)

    (min_6_rep, max_6_rep, med_6_rep), (min_6_tot, max_6_tot, med_6_tot) = _summary_for_time(
        counts_per_rep, counts_merged, "6 hours"
    )
    (min_24_rep, max_24_rep, med_24_rep), (min_24_tot, max_24_tot, med_24_tot) = _summary_for_time(
        counts_per_rep, counts_merged, "24 hours"
    )

    print(
        f"Across all conditions and replicates, the number of {label} ranges from "
        f"{min_6_rep:.0f} to {max_6_rep:.0f} at 6 h and from {min_24_rep:.0f} to {max_24_rep:.0f} at 24 h, "
        f"with median values around {med_6_rep:.0f} and {med_24_rep:.0f}, respectively."
    )
    print(
        f"When merging the three replicates per condition, the total number of {label} ranges from "
        f"{min_6_tot:.0f} to {max_6_tot:.0f} at 6 h and from {min_24_tot:.0f} to {max_24_tot:.0f} at 24 h, "
        f"with median values around {med_6_tot:.0f} and {med_24_tot:.0f}, respectively."
    )
