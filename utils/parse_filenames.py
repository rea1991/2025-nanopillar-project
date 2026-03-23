import argparse
import pathlib
import re
from typing import Dict, Optional

import pandas as pd

# Build a pattern that allows underscores between tokens.
# Common ordering: date_sample_sampleNum_experiment_height_pitch_image.czi

# Regex components for elements we expect in the filename
_RE_DATE = r"(?P<date>\d{6,8})"  # e.g., 250910 (YYMMDD) or 20250910 (YYYYMMDD)
_RE_SAMPLE_NAME = r"(?P<sample_name>[A-Za-z0-9\-]+)"  # letters, numbers and dash/underscore possible
_RE_SAMPLE_CODE = r"(?P<sample_code>[A-Za-z0-9\-]+)"  # e.g., s2
_RE_EXPERIMENT = r"(?P<experiment>[A-Za-z0-9\-]+)"  # e.g., p4
_RE_HEIGHT = r"(?P<pillar_height>[A-Za-z0-9\-]+)"  # e.g., 1600nm
_RE_PITCH = r"(?P<pitch>[A-Za-z0-9\-]+)"  # e.g., 4nm, control
_RE_IMAGE_NUM = r"(?P<image_number>\d+)"  # image index
_RE_NUCLEUS_NUM = r"(?P<nucleus_number>nuc[0-9]+)"  # e.g., nuc1, nuc2, nuc10
_FULL_PATTERN = re.compile(
    rf"^{_RE_DATE}"
    rf"[_-]+{_RE_SAMPLE_NAME}"
    rf"[_-]+{_RE_SAMPLE_CODE}"
    rf"(?:[_-]+{_RE_EXPERIMENT})?"
    rf"(?:[_-]+{_RE_HEIGHT})?"
    rf"(?:[_-]+{_RE_PITCH})?"
    rf"(?:[_-]+{_RE_IMAGE_NUM})?"
    rf"(?:[_-]+{_RE_NUCLEUS_NUM})?",  # e.g., _nuc1, -nuc10
    re.IGNORECASE,
)


def make_cli() -> argparse.ArgumentParser:

    def existing_folder(arg: str) -> pathlib.Path:
        """
        Validate that the input is an existing folder.
        """
        folder = pathlib.Path(arg)
        if not folder.exists():
            raise argparse.ArgumentTypeError(f"Folder '{arg}' does not exist.")
        if not folder.is_dir():
            raise argparse.ArgumentTypeError(f"Path '{arg}' is not a directory.")
        return folder

    def valid_extension(arg: str) -> str:
        """
        Validate/normalise the file extension. Return with leading dot and lowercase.
        Accepts values like 'czi' or '.CZI' and returns '.czi'.
        """
        if not arg:
            raise argparse.ArgumentTypeError("Extension must not be empty.")
        ext = arg if arg.startswith(".") else f".{arg}"
        ext = ext.lower()
        if len(ext) < 2:
            raise argparse.ArgumentTypeError(f"Extension '{arg}' is invalid.")
        return ext

    def optional_output(arg: str) -> pathlib.Path:
        """
        Validate an output file path (parent must exist and be writable). This function is used only when an explicit
        value is passed.
        """
        out = pathlib.Path(arg)
        parent = out.parent or pathlib.Path.cwd()
        if not parent.exists():
            raise argparse.ArgumentTypeError(f"Output folder '{parent}' does not exist.")
        if not parent.is_dir():
            raise argparse.ArgumentTypeError(f"Output folder '{parent}' is not a directory.")

        return out

    cli = argparse.ArgumentParser(
        description=(
            "Collect and parse filenames into a structured table.\n\n"
            "Assumption 1: file is named as date_sample_sampleNum_experiment_height_pitch_image.*\n"
            "Assumption 2: if not specified, format is '.czi'\n"
        )
    )

    cli.add_argument(
        "folder",
        type=existing_folder,
        help="Folder containing files to scan (default extension is .czi).",
    )

    cli.add_argument(
        "--recursive",
        action="store_true",
        help="Search recursively in subfolders.",
    )

    cli.add_argument(
        "--ext",
        type=valid_extension,
        default=".czi",
        help="File extension to look for (default: %(default)s). Accepts 'czi' or '.czi'.",
    )

    cli.add_argument(
        "--out",
        type=optional_output,
        default=None,
        help="Optional CSV path to save results. If omitted, results are printed to stdout.",
    )

    return cli


def parse_filename_tokens(name: str) -> Dict[str, Optional[str]]:
    """
    Try to extract fields from a filename (without path).
    Returns a dict with keys:
      date, sample_name, sample_code, experiment, pillar_height, pitch, image_number
    Values are strings or None.
    """
    result: Dict[str, Optional[str]] = {
        "date": None,
        "sample_name": None,
        "sample_code": None,
        "experiment": None,
        "pillar_height": None,
        "pitch": None,
        "image_number": None,
        "nucleus_number": None,
        "filename": name,
    }

    # Remove extension if present
    stem = pathlib.Path(name).stem

    # Attempt full pattern match
    m = _FULL_PATTERN.match(stem + ".")  # pattern expects trailing dot before extension
    if m:
        groups = m.groupdict()
        # copy relevant groups
        for k in result.keys():
            if k in groups:
                result[k] = groups[k]
        return result
    else:
        raise ValueError(f"Filename {name} does not match expected pattern.")


def collect_and_parse(
    folder: pathlib.Path,
    recursive: bool = False,
    ext: str = ".czi",
) -> pd.DataFrame:
    """
    Collect filenames in folder (optionally recursively) and parse them.
    Returns a pandas DataFrame with one row per file.
    """
    if recursive:
        files = list(folder.rglob(f"*{ext}"))  # like calling "glob" with “**/” added in front of the pattern
    else:
        files = list(folder.glob(f"*{ext}"))

    parsed = []
    for f in files:
        info = parse_filename_tokens(f.name)
        info["path"] = str(f.resolve())
        parsed.append(info)

    # Create DataFrame
    df = pd.DataFrame(parsed)

    # Convert numeric string columns to numeric dtype where appropriate
    for col in ["image_number"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


if __name__ == "__main__":

    args = vars(make_cli().parse_args())

    # Parse file names and create a structured table
    df = collect_and_parse(args["folder"], recursive=args["recursive"], ext=args["ext"])

    # Output the table
    if args["out"]:
        df.to_csv(args.out, index=False)
        print(f"Saved to {args.out}")
    else:
        print(df.to_string(index=False))
