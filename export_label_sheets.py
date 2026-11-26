# -*- coding: utf-8 -*-
"""Copy label sheets into article/labels with only the columns the audit needs.

Reads the system inputs. Does not modify them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "colabs"))

from io_local import (  # noqa: E402
    FOLDER_ALERTS,
    FOLDER_CB,
    FOLDER_FRAUD,
    load_folder_files,
    standardize_columns,
)

OUT = Path(__file__).resolve().parents[1] / "labels"
OUT.mkdir(parents=True, exist_ok=True)

ORDER_CANDIDATES = (
    "order_number",
    "order_id",
    "order_id_det",
    "ordernumber",
    "order",
)
DATE_PREFERENCE = (
    "chargeback_received_date",
    "reported_at",
    "report_date",
    "date_reported",
    "alert_date",
    "case_date",
    "created_at",
    "arrival_date",
    "date",
)


def pick(columns, candidates):
    for name in candidates:
        if name in columns:
            return name
    return None


def export_one(folder: Path, dest_name: str, filter_col: str | None):
    raw = load_folder_files(folder, folder.name)
    df = standardize_columns(raw)
    print(f"\n{folder.name}: rows={len(df):,} cols={list(df.columns)}")
    order_col = pick(df.columns, ORDER_CANDIDATES)
    date_cols = [c for c in df.columns if "date" in c or c.endswith("_at")]
    date_col = pick(df.columns, DATE_PREFERENCE) or (date_cols[0] if date_cols else None)
    print(f"  order={order_col} date={date_col} date_like={date_cols} filter={filter_col if filter_col in df.columns else None}")
    if order_col is None:
        print("  SKIP: no order column")
        return
    keep = [order_col]
    rename = {order_col: "order_number"}
    if date_col:
        keep.append(date_col)
        rename[date_col] = "date"
        parsed = pd.to_datetime(df[date_col], utc=True, errors="coerce")
        print(f"  date non-null={parsed.notna().sum():,} min={parsed.min()} max={parsed.max()}")
    if filter_col and filter_col in df.columns:
        keep.append(filter_col)
        print(f"  {filter_col} values={df[filter_col].astype(str).value_counts().head(8).to_dict()}")
    out = df[keep].rename(columns=rename)
    path = OUT / dest_name
    out.to_csv(path, index=False)
    print(f"  wrote {path.name} ({len(out):,} rows)")


if __name__ == "__main__":
    export_one(FOLDER_CB, "chargebacks.csv", "name_of_mistake")
    export_one(FOLDER_ALERTS, "alerts.csv", "trigger")
    export_one(FOLDER_FRAUD, "fraud_cases.csv", None)
