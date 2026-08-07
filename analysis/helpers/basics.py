from typing import Iterable, List, Tuple

import pandas as pd


def p_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def to_condition(row: pd.Series) -> str:
    """
    Shared condition label builder.

    Expected columns:
        - pitch (e.g. 'control', '2um', '3um', '4um')
        - pillar_height (e.g. '1000nm', '1600nm')
    """
    pitch = row["pitch"]
    if pitch == "control":
        return "Control"

    h = str(row["pillar_height"])

    # Only special-case known values; otherwise fall back to the string as-is
    if h not in {"1000nm", "1600nm"}:
        h_str = h
    else:
        h_str = h

    return f"{pitch}\n{h_str}"


def normalize_time(v: object) -> str | None:

    s = str(v).strip().lower()

    # Avoid classifying e.g. '16 h' as '6 hours' by requiring whole-word or token matches
    tokens = s.replace("h", " ").replace("hours", " ").split()
    if any(tok == "6" for tok in tokens):
        return "6 hours"
    if any(tok == "24" for tok in tokens):
        return "24 hours"

    return s


def detect_time_column(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if "time" in c.lower()]
    return candidates[0]


def require_experiment_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure 'experiment' column exists and provide a 'replicate' column mirroring it. Returns a copy.
    """
    if "experiment" not in df.columns:
        raise ValueError("Expected a column 'experiment' indicating replicates (e.g. REP1, REP2, REP3).")
    df_out = df.copy()
    df_out["replicate"] = df_out["experiment"].astype(str)
    return df_out


def split_by_time_6h_24h(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_6h = df[df["time_norm"] == "6 hours"].copy()
    df_24h = df[df["time_norm"] == "24 hours"].copy()
    return df_6h, df_24h


def filter_conditions_and_heights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Discard all but:
        - pitch in {control, 2um, 3um, 4um}
        - pillar_height in {1000nm, 1600nm}

    Returns a copy of the filtered dataframe.
    """
    allowed_pitches: Iterable[str] = ("control", "2um", "3um", "4um")
    allowed_heights: Iterable[str] = ("1000nm", "1600nm")

    df_use = df.copy()
    df_use["pitch"] = df_use["pitch"].fillna("control")

    mask = df_use["pitch"].isin(allowed_pitches) & df_use["pillar_height"].isin(allowed_heights)
    return df_use.loc[mask].copy()


def summary_from_series(s: pd.Series) -> Tuple[int, int, float]:
    """
    Compute (min, max, median) summary for a numeric series.

    Raises:
        ValueError if the series is empty.
    """
    if s.empty:
        raise ValueError("Cannot summarize an empty series.")
    return int(s.min()), int(s.max()), float(s.median())


def compute_counts_per_rep_and_total(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Given a filtered df with columns: time_norm, condition_merged, replicate,
    return:
        counts_per_rep:
            grouped by (time_norm, condition_merged, replicate) with column 'count'
        counts_merged:
            grouped by (time_norm, condition_merged) with column 'count_total'
    """
    counts_per_rep = df.groupby(["time_norm", "condition_merged", "replicate"]).size().reset_index(name="count")

    counts_merged = df.groupby(["time_norm", "condition_merged"]).size().reset_index(name="count_total")

    return counts_per_rep, counts_merged


def add_derived_properties(df: pd.DataFrame, what: str) -> pd.DataFrame:
    """
    Add derived columns needed for analysis, in-place, and return df.

    For 'condensates', it (now) computes:
        - total_volume_condensates_scaled
    'nuclei' currently has no extra derived properties
    """
    if what == "condensates":
        scaled = df["total_volume_condensates_um3"] / df["volume_nucleus_um3"]
        df["total_volume_condensates_scaled"] = scaled.replace(
            [float("inf"), -float("inf")],
            pd.NA,
        )
    return df


def get_properties_to_analyse(what: str) -> List[str]:
    """
    Return list of properties to analyse for 'nuclei' or 'condensates'.
    """
    if what == "nuclei":
        return [
            "volume_nucleus_um3",
            "major_axis_nucleus",
            "intermediate_axis_nucleus",
            "minor_axis_nucleus",
            "sphericity",
            # "elongation",
            "flatness",
            "Distance_nuc_centroid_actin_plane",
        ]

    if what == "condensates":
        return [
            "tot_num_condensates",
            "volume_condensates_um3",
            "volume_condensates_scaled",
            "total_volume_condensates_um3",
            "major_axis_HP1",
            "intermediate_axis_HP1",
            "minor_axis_HP1",
            "r_dist_random_points",
            "r_dist_random_points_scaled",
            "r_dist_condensates",
            "r_dist_condensates_scaled",
            "p_minimal_distance_random_points",
            "p_minimal_distance_random_points_scaled",
            "p_minimal_distance_condensates",
            "p_minimal_distance_condensates_scaled",
            "mean_intensity_raw",
            "mean_intensity_corrected",
            "median_intensity_raw",
            "median_intensity_corrected",
            "max_intensity",
            "min_intensity",
            "total_volume_condensates_scaled",
        ]

    raise ValueError(f"Unknown 'what' value: {what!r}")


def prepare_for_condition_time(
    df: pd.DataFrame,
    *,
    condition_col: str = "condition_merged",
) -> pd.DataFrame:
    df_use = df.copy()
    df_use[condition_col] = df_use.apply(to_condition, axis=1)

    time_col = detect_time_column(df_use)
    df_use["time_norm"] = df_use[time_col].apply(normalize_time)

    return df_use
