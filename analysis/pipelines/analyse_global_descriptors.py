import argparse
import sys
from pathlib import Path

import pandas as pd

# Determine this script's directory in a cross-platform way
try:
    THIS_DIR = Path(__file__).resolve().parent
except NameError:
    # __file__ may not exist in interactive sessions; fall back to CWD
    THIS_DIR = Path.cwd()

# Repository base: one level up from this script
BASE_DIR = THIS_DIR.parents[1].resolve()

# Common directories (relative to BASE_DIR)
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
TABLES_CSV_DIR = RESULTS_DIR / "tables" / "CSV"
TABLES_TEX_DIR = RESULTS_DIR / "tables" / "LaTeX"
FIGURES_DIR = RESULTS_DIR / "figures"

# Make sure BASE_DIR is on sys.path so that we can import functions
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from analysis.helpers import latex_tables, plotting, preprocessing, printing, stats


def main() -> None:
    #########################
    # 1) PARSE INPUT
    #########################

    parser = argparse.ArgumentParser(
        "This script runs the full analysis pipeline for pillar effects on nuclei or condensates. It requires a CSV file "
        "with the results of the quantification step: HeLa_nuclei_all_parameters_REP1_REP2_REP3.csv or "
        "HeLa_condensates_all_parameters_REP1_REP2_REP3.csv."
    )
    parser.add_argument(
        "--what",
        choices=["nuclei", "condensates"],
        required=True,
        help="Object type to analyze.",
    )
    parser.add_argument(
        "--separate-figures",
        action="store_true",
        help="Save violin plots as separate 6h/24h figures instead of one combined figure.",
    )
    args = parser.parse_args()
    what = args.what

    #########################
    # 2) LOAD DATAFRAME
    #########################

    csv_path = DATA_PROCESSED_DIR / f"HeLa_{what}_all_parameters_REP1_REP2_REP3.csv"
    try:
        df = pd.read_csv(csv_path, sep="\t")
    except FileNotFoundError:
        raise SystemExit(f"Input CSV not found: {csv_path}")

    #########################
    # 3) PREPROCESSING
    #########################

    df, properties = preprocessing.prepare_dataframe_for_analysis(df, what)

    #########################
    # 4) ANALYSIS
    #########################

    # Ensure output directories exist
    (TABLES_CSV_DIR / what).mkdir(parents=True, exist_ok=True)
    (TABLES_TEX_DIR / what).mkdir(parents=True, exist_ok=True)
    (FIGURES_DIR / "PNG" / what).mkdir(parents=True, exist_ok=True)
    (FIGURES_DIR / "SVG" / what).mkdir(parents=True, exist_ok=True)

    # Print some statistics
    print("\n=== Summary ===")
    printing.print_object_count_summary(df, label=what)

    print("\n=== Median values ===")
    if what == "nuclei":
        median_df = stats.compute_median_table(df, properties)

        median_csv_path = TABLES_CSV_DIR / what / f"{what}_median_values.csv"
        median_df.to_csv(median_csv_path, index=False)
        print(f"Saved median values CSV to: {median_csv_path}")

        median_tex = latex_tables.build_median_latex_table(median_df, properties, what)
        median_tex_path = TABLES_TEX_DIR / what / f"{what}_median_values.tex"
        with open(median_tex_path, "w") as f:
            f.write(median_tex)
        print(f"Saved median values LaTeX table to: {median_tex_path}")

    if what == "condensates":

        all_props = stats.CONDENSATES_PROPERTIES

        # We also want, for the total number of condensates, the mean values
        median_df = stats.compute_median_table(df, all_props, mean_props=["tot_num_condensates"])

        median_csv_path = TABLES_CSV_DIR / what / f"{what}_median_values_all.csv"
        median_df.to_csv(median_csv_path, index=False)
        print(f"Saved median values CSV to: {median_csv_path}")

        median_tex_all = latex_tables.build_median_latex_table(
            median_df, all_props, what, mean_props=["tot_num_condensates"]
        )
        median_tex_path = TABLES_TEX_DIR / what / f"{what}_median_values_all.tex"
        with open(median_tex_path, "w") as f:
            f.write(median_tex_all)
        print(f"Saved median values LaTeX table to: {median_tex_path}")

    for prop in properties:
        print(f"\n=== Property: {prop} ===")

        results_by_type = {}
        for test_type in ["less", "greater"]:
            out_csv_path = TABLES_CSV_DIR / what / f"{prop}_MWU_{test_type}.csv"
            res_tests = stats.run_mw_tests_for_property(df, prop, test_type=test_type)
            res_tests.to_csv(out_csv_path, index=False)
            results_by_type[test_type] = res_tests

        res_less = results_by_type["less"]
        res_greater = results_by_type["greater"]

        tex_content = latex_tables.build_combined_mwu_latex_table(prop, res_less, res_greater)
        tex_path = TABLES_TEX_DIR / what / f"{prop}_MWU_6h_24h_combined.tex"
        with open(tex_path, "w") as f:
            f.write(tex_content)
        print(f"Saved combined 6h/24h LaTeX stats table to: {tex_path}")

        # plots
        plotting.plot_violin_per_condition_with_time(
            df, prop, what, FIGURES_DIR, separate_figures=args.separate_figures
        )

    # Plot counts per replicate (one bar per REP, 6 h vs 24 h)
    plotting.plot_counts_per_condition_replicate_with_time(df, what=what, out_dir=FIGURES_DIR)


if __name__ == "__main__":
    main()
