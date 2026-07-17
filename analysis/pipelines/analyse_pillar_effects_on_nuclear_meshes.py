import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
BASE_DIR = THIS_DIR.parents[1].resolve()

if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

from analysis.helpers import pillar_depths_analysis, plot_projections


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Analyze curvature invagination metrics from a distances_summary.csv file.")
    )

    parser.add_argument(
        "--distances",
        type=Path,
        default=DATA_DIR / "processed" / "curvatures" / "all_distances.csv",
        help="Path to distances_summary.csv produced by run_pillar_vs_interpillar_curvature_projections_from_csv.py.",
    )

    parser.add_argument(
        "--classifications",
        type=Path,
        default=DATA_DIR / "processed" / "classification" / "all_classifications.csv",
        help="Path to classification.csv produced by run_quantify_pillar_nucleus_proximity_from_csv.py.",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="If set, print further information (e.g., warnings).",
    )

    return parser.parse_args()


def parse_filename_tokens(name: str) -> Dict[str, Optional[str]]:
    """
    Extract fields from a filename (basename or full path).

    Returns a dict with keys:
      date, sample_name, sample_code, experiment, time, pillar_height, pitch, image_number, nucleus_number, filename

    image_number is like 'stack1', 'stack2', etc.
    nucleus_number is like 'nuc1', 'nuc2', etc.
    Values are strings or None.
    """
    result: Dict[str, Optional[str]] = {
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

    # Regex components for the "front" of the filename
    _RE_DATE = r"(?P<date>\d{6,8})"  # e.g., 260219 or 20250219
    _RE_SAMPLE_NAME = r"(?P<sample_name>[A-Za-z0-9\-]+)"
    _RE_SAMPLE_CODE = r"(?P<sample_code>[A-Za-z0-9\-]+)"
    _RE_EXPERIMENT = r"(?P<experiment>[A-Za-z0-9\-]+)"  # e.g., REP3
    _RE_TIME = r"(?P<time>[A-Za-z0-9\-]+)"  # e.g., 6h
    _RE_HEIGHT = r"(?P<pillar_height>[A-Za-z0-9\-]+)"  # e.g., 1000nm

    # This pattern parses the leading tokens only (up to pillar_height).
    _FRONT_PATTERN = re.compile(
        rf"^{_RE_DATE}"
        rf"[_-]+{_RE_SAMPLE_NAME}"
        rf"[_-]+{_RE_SAMPLE_CODE}"
        rf"(?:[_-]+{_RE_EXPERIMENT})?"
        rf"(?:[_-]+{_RE_TIME})?"
        rf"(?:[_-]+{_RE_HEIGHT})?",
        re.IGNORECASE,
    )

    p = Path(name)
    basename = p.name
    stem = p.stem  # without extension

    result["filename"] = basename

    # 1) Match the front of the pattern (date, sample, experiment, time, pillar_height)
    m = _FRONT_PATTERN.match(stem)
    if not m:
        raise ValueError(f"Filename {basename} does not match expected front pattern.")

    groups = m.groupdict()
    for k in ("date", "sample_name", "sample_code", "experiment", "time", "pillar_height"):
        if k in groups and groups[k] is not None:
            result[k] = groups[k]

    # 2) Search for pitch from tokens like '2umpitch'
    #    Look in both the stem and the full path.
    full_str = str(p)
    m_pitch = re.search(r"([0-9]+(?:\.[0-9]+)?um)\s*pitch", full_str, re.IGNORECASE)
    if m_pitch:
        # normalize to the exact token as found (e.g. '2um')
        result["pitch"] = m_pitch.group(1)

    # 3) Independently search for image_number: stack*
    m_stack = re.search(r"(stack[0-9]+)", stem, re.IGNORECASE)
    if m_stack:
        result["image_number"] = m_stack.group(1)

    # 4) Independently search for nucleus_number: nuc*
    m_nuc = re.search(r"(nuc[0-9]+)", stem, re.IGNORECASE)
    if m_nuc:
        result["nucleus_number"] = m_nuc.group(1)

    return result


def load_distances_csv(csv_path: Path) -> List[Dict[str, Optional[str]]]:
    """
    Load distances_summary.csv and return a list of dicts with the raw columns:
        mesh_path, curvature_path, pillar_path, avg_dist_pillar_barycenters, avg_dist_inter_pillars

    Distances are stored as strings (possibly empty); we parse them later.
    """

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    rows: List[Dict[str, Optional[str]]] = []

    with csv_path.open() as f:
        reader = csv.DictReader(f)
        required_cols = {
            "mesh_path",
            "curvature_path",
            "pillar_path",
            "avg_dist_pillar_barycenters",
            "avg_dist_inter_pillars",
        }
        if not required_cols.issubset(reader.fieldnames or []):
            raise ValueError(
                f"CSV must contain columns: {', '.join(sorted(required_cols))}; " f"found: {reader.fieldnames}"
            )

        for row in reader:
            rows.append(row)

    return rows


def load_summary_csv(summary_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load all_distances_summary.csv and return a mapping:
        mesh_path (string) -> {"PPR": float | None, "classification": int | None}
    """
    mapping: Dict[str, Dict[str, Any]] = {}

    with summary_path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        # Expect columns: "mesh_path", "PPR", "classification"
        for row in reader:
            mesh_path = row.get("mesh_path")
            if not mesh_path:
                continue

            # Handle PPR (float, possibly NaN)
            ppr_raw = row.get("PPR", "")
            ppr: float | None
            try:
                ppr_val = float(ppr_raw)
                ppr = None if math.isnan(ppr_val) else ppr_val
            except (TypeError, ValueError):
                ppr = None

            # Handle classification (int 0/1, possibly NaN)
            cls_raw = row.get("classification", "")
            classification: int | None
            try:
                cls_val = float(cls_raw)
                if math.isnan(cls_val):
                    classification = None
                else:
                    classification = int(cls_val)
            except (TypeError, ValueError):
                classification = None

            mapping[mesh_path] = {
                "PPR": ppr,
                "classification": classification,
            }

    return mapping


def augment_with_metadata(rows: List[Dict[str, Optional[str]]]) -> List[Dict[str, Optional[str]]]:
    """
    For each row, parse the pillar_path and add metadata columns:
      date, sample_name, sample_code, experiment, pillar_height, pitch, image_number, nucleus_number
    """
    augmented: List[Dict[str, Optional[str]]] = []

    for row in rows:
        pillar_path = row["pillar_path"]
        try:
            meta = parse_filename_tokens(pillar_path)
        except ValueError as e:
            # If parsing fails, keep metadata as None
            meta = {
                "date": None,
                "sample_name": None,
                "sample_code": None,
                "experiment": None,
                "pillar_height": None,
                "pitch": None,
                "image_number": None,
                "nucleus_number": None,
                "filename": None,
            }
            print(f"Warning: could not parse metadata from pillar_path={pillar_path!r}: {e}")

        # Merge row and meta (but keep original pillar_path, etc.)
        new_row = dict(row)  # copy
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
            new_row[key] = meta.get(key)
        augmented.append(new_row)

    return augmented


def add_projection_paths(
    rows: List[Dict[str, Optional[str]]],
    base_dir: Path,
    debug: bool = False,
) -> List[Dict[str, Optional[str]]]:
    """
    For each row (triplet), add columns with the expected paths to:
      - mean_of_projs_around_pillars.npy
      - mean_of_projs_away_pillars.npy
    """
    out: List[Dict[str, Optional[str]]] = []

    for row in rows:
        new_row = dict(row)

        pillar_path_str = row.get("pillar_path")
        nucleus_number = row.get("nucleus_number")
        rep_number = row.get("experiment")

        around_path = None
        away_path = None

        if pillar_path_str and nucleus_number:
            p = Path(pillar_path_str)
            group_name = p.stem.split("_nuc")[0]

            proj_dir = base_dir / rep_number / group_name / nucleus_number
            around = proj_dir / "mean_of_projs_around_pillars.npy"
            away = proj_dir / "mean_of_projs_away_pillars.npy"

            around_path = str(around)
            away_path = str(away)

            # Optional existence check (just prints warnings)
            if debug:
                if not around.is_file():
                    print(f"Warning: missing file {around}")
                if not away.is_file():
                    print(f"Warning: missing file {away}")

        new_row["projs_around_path"] = around_path
        new_row["projs_away_path"] = away_path

        out.append(new_row)

    return out


def augment_with_summary(
    rows: List[Dict[str, Any]],
    summary_mapping: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    For each row (dict) with key 'mesh_path', attach:
        row["PPR"] and row["classification"]
    if present in summary_mapping. If not present or NaN, set to None.
    """
    for r in rows:
        mesh_path = r.get("mesh_path")
        summary = summary_mapping.get(mesh_path)
        if summary is not None:
            r["PPR"] = summary["PPR"]
            r["classification"] = summary["classification"]
        else:
            # Ensure keys exist, even if missing in CSV
            r.setdefault("PPR", None)
            r.setdefault("classification", None)

    return rows


def main() -> None:
    args = parse_cli()

    csv_path_distances_summary: Path = args.distances
    print("\n=== Data loading... ===")
    print(f"\nLoading distances from: {csv_path_distances_summary}")

    try:
        raw_rows = load_distances_csv(csv_path_distances_summary)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        return
    print(f"Loaded {len(raw_rows)} entries from {csv_path_distances_summary}.")

    # Augment with metadata from pillar_path
    rows_with_meta = augment_with_metadata(raw_rows)
    base_dir = csv_path_distances_summary.parent
    rows_with_meta_and_paths = add_projection_paths(rows_with_meta, base_dir, debug=args.debug)

    # Load PPRs and classification values
    csv_path_classification: Path = args.classifications
    print(f"\nLoading summary data from: {csv_path_classification}")
    summary_mapping = load_summary_csv(csv_path_classification)
    rows_with_meta_and_paths = augment_with_summary(rows_with_meta_and_paths, summary_mapping)

    # Keep only rows with classification == 1
    before = len(rows_with_meta_and_paths)
    rows_with_meta_and_paths = [
        r for r in rows_with_meta_and_paths if r.get("classification") is not None and int(r["classification"]) == 1
    ]
    after = len(rows_with_meta_and_paths)
    print(f"Filtered rows by classification==1: kept {after} of {before}")

    # Quick overview of counts
    n_with_both = sum(
        1
        for r in rows_with_meta_and_paths
        if (r.get("avg_dist_pillar_barycenters") or "").strip() and (r.get("avg_dist_inter_pillars") or "").strip()
    )
    n_with_pillar_only = sum(
        1
        for r in rows_with_meta_and_paths
        if (r.get("avg_dist_pillar_barycenters") or "").strip() and not (r.get("avg_dist_inter_pillars") or "").strip()
    )
    n_with_none = sum(
        1
        for r in rows_with_meta_and_paths
        if not (r.get("avg_dist_pillar_barycenters") or "").strip()
        and not (r.get("avg_dist_inter_pillars") or "").strip()
    )

    print("\nSummary:")
    print(f"*) Entries with both distances: {n_with_both}")
    print(f"*) Entries with only pillar distance: {n_with_pillar_only}")
    print(f"*) Entries with no distances: {n_with_none}")

    # --- Plots ---
    # Root folder for figures
    figures_svg_root = FIGURES_DIR / "SVG" / "nuclei" / "local_shape_analysis"
    figures_svg_root.mkdir(parents=True, exist_ok=True)

    print("\n=== Plotting mean projections... ===")
    for plot_mode in ["meshlab", "auto_range", "fixed_by_height", "standardize"]:
        print(f"Plotting with plot_mode={plot_mode}...")
        plot_projections.plot_mean_projections(
            rows_with_meta_and_paths,
            out_dir=figures_svg_root,
            plot_mode=plot_mode,
            debug=args.debug,
        )

    # Statistical analysis grouped by (pillar_height, pitch)
    print("\n=== Statistical analysis: comparing neighborhoods... ===")
    pillar_depths_analysis.compare_pillar_vs_interpillar_depths(
        rows_with_meta_and_paths,
        out_dir=figures_svg_root,
    )

    print("\n=== Statistical analysis: comparing pillar vs interpillar... ===")
    pillar_depths_analysis.compare_pillar_vs_interpillar_overview(
        rows_with_meta_and_paths,
        out_dir=figures_svg_root,
    )

    print("\n=== Statistical analysis: comparing pillar vs interpillar via hypothesis testing... ===")
    pillar_depths_analysis.testing_indentation_depths(
        rows_with_meta_and_paths,
        out_dir=TABLES_DIR,
        alpha=0.05,
    )

    pillar_depths_analysis.testing_interpillar_depths(
        rows_with_meta_and_paths,
        out_dir=TABLES_DIR,
        alpha=0.05,
    )


if __name__ == "__main__":
    main()
