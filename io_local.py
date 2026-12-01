"""Shared local I/O for pretest / posttest scripts (no Google Colab / Sheets)."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

COLABS_DIR = Path(__file__).resolve().parent
PRETEST_DIR = COLABS_DIR / "Pre-test"
POSTTEST_DIR = COLABS_DIR / "Post-test"
INPUTS_DIR = POSTTEST_DIR / "inputs"

FOLDER_PRIMER = INPUTS_DIR / "Primer Data"
FOLDER_TABLEAU = INPUTS_DIR / "Tableau Data"
FOLDER_FRAUD = INPUTS_DIR / "Fraud Cases"
FOLDER_CB = INPUTS_DIR / "CB"
FOLDER_ALERTS = INPUTS_DIR / "CB Alerts"

PRETEST_DATASETS = PRETEST_DIR / "Datasets"
PRETEST_RESULTS = PRETEST_DIR / "Results"
PRETEST_DATASETS_HARMONIZED = PRETEST_DIR / "Datasets_harmonized"
PRETEST_RESULTS_HARMONIZED = PRETEST_DIR / "Results_harmonized"
PRETEST_MODELS = PRETEST_DIR / "Models"

POSTTEST_DATASETS = POSTTEST_DIR / "outputs" / "Data"
POSTTEST_RESULTS = POSTTEST_DIR / "results"
POSTTEST_MODELS = POSTTEST_DIR / "model"

ENCODINGS = ["utf-8-sig", "utf-16", "utf-8", "cp1252", "latin1"]

CB_FRAUD_VALUES = ("Fraud (Suspected)", "Fraud (Confirmed)")
ALERT_FRAUD_VALUES = ("Fraud (Suspected)", "Fraud (Confirmed)")


def detect_sep(file: str, encoding: str) -> str:
    try:
        with open(file, encoding=encoding) as f:
            first_line = f.readline()
        return "\t" if first_line.count("\t") > first_line.count(",") else ","
    except Exception:
        return ","


def load_folder_files(folder_path: Path | str, label: str = "") -> pd.DataFrame:
    folder_path = Path(folder_path)
    csv_files = glob.glob(str(folder_path / "*.csv"))
    excel_files = glob.glob(str(folder_path / "*.xlsx"))
    all_files = csv_files + excel_files
    name = label or folder_path.name
    print(f"  {name}: {len(all_files)} file(s)")

    df_list = []
    for file in all_files:
        basename = os.path.basename(file)
        try:
            if file.endswith(".xlsx"):
                df = pd.read_excel(file)
                print(f"     [xlsx] {basename}")
            else:
                df = None
                for enc in ENCODINGS:
                    try:
                        sep = detect_sep(file, enc)
                        df = pd.read_csv(
                            file, encoding=enc, sep=sep, on_bad_lines="warn", low_memory=False
                        )
                        print(f"     [{enc}] {basename}")
                        break
                    except (UnicodeDecodeError, UnicodeError):
                        continue
                if df is None:
                    sep = detect_sep(file, "latin1")
                    df = pd.read_csv(
                        file, encoding="latin1", sep=sep, errors="replace", on_bad_lines="warn"
                    )
                    print(f"     [fallback] {basename}")
            df["source_file"] = basename
            df_list.append(df)
        except Exception as exc:
            print(f"     ERROR {basename}: {exc}")

    if not df_list:
        print(f"     WARNING: nothing loaded from {name}")
        return pd.DataFrame()
    return pd.concat(df_list, ignore_index=True)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    return df


def clean_key_set(series, lowercase: bool = False) -> set:
    if series is None:
        return set()
    cleaned = (
        pd.Series(series)
        .dropna()
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
    )
    if lowercase:
        cleaned = cleaned.str.lower()
    return {x for x in cleaned if x.lower() not in {"", "nan", "none", "na", "<na>"}}


def col_or_empty(df: pd.DataFrame, *names) -> pd.Series:
    for name in names:
        if name in df.columns:
            return df[name]
    return pd.Series(dtype=str)


def require_dir(path: Path, what: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {what}: {path}")
