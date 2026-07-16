from typing import List, Tuple

import pandas as pd

from analysis.helpers import basics
from analysis.pipelines.analyse_pillar_effects_on_nuclear_meshes import (
    parse_filename_tokens,
)


def augment_with_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each row, parse the image_file and add metadata columns directly to the DataFrame.
    """

    def _parse_row(row: pd.Series) -> pd.Series:
        image_file = row.get("image_file", None)
        try:
            meta = parse_filename_tokens(image_file)
        except Exception as e:
            print(f"Warning: could not parse metadata from image_file={image_file!r}: {e}")
            meta = {
                "date": None,
                "sample_name": None,
                "sample_code": None,
                "experiment": None,
                "time": None,
                "pillar_height": None,
                "pitch": None,
                "image_number": None,
                "nucleus_number": None,
                "filename": None,
            }

        for key in (
            "date",
            "sample_name",
            "sample_code",
            "experiment",
            "time",
            "pillar_height",
            "pitch",
            "image_number",
            "nucleus_number",
        ):
            row[key] = meta.get(key)

        return row

    return df.apply(_parse_row, axis=1)


def prepare_dataframe_for_analysis(
    df: pd.DataFrame,
    what: str,  # "nuclei" or "condensates"
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Full preprocessing pipeline for nuclei/condensates. It returns a DataFrame that:
      - has metadata columns (experiment, time, pillar_height, pitch, ...),
      - is filtered to relevant conditions/heights,
      - includes derived properties.
    """

    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = augment_with_metadata(df)
    df["pitch"] = df["pitch"].fillna("control")
    df = basics.require_experiment_column(df)
    df = basics.filter_conditions_and_heights(df)
    df = basics.add_derived_properties(df, what)
    properties = basics.get_properties_to_analyse(what)

    return df, properties
