from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

import build_dataset as bd

DATA = CODE.parent / "data"

def run(name: str, out: Path, start: str, end: str, *, window: float, email: bool, asof: bool, full_name: str | None):
    out.mkdir(parents=True, exist_ok=True)
    bd.HISTORY_WINDOW_DAYS = window
    bd.LABEL_EMAIL_MATCH = email
    bd.HISTORY_ASOF = asof
    bd.POSTTEST_START = start
    bd.POSTTEST_END = end
    bd.POSTTEST_DATASETS = out
    os.environ["POSTTEST_SKIP_FULL"] = "0" if full_name else "1"
    print(f"\n===== {name} -> {out}  {start}..{end}  window={window} email={email} asof={asof} =====", flush=True)
    bd.main()
    if full_name:
        src = out / "prepared_dataset_posttest.csv"
        dest = DATA / full_name
        shutil.move(src, dest)
        print(f"Moved training file to {dest}", flush=True)
    else:
        probe = out / "prepared_dataset_july_probe.csv"
        if probe.exists():
            probe.unlink()
            print(f"Removed probe file {probe.name}", flush=True)

def main() -> None:
    run(
        "V4 train through holdout",
        DATA / "_v4_train_window30",
        "2026-06-10",
        "2026-06-10",
        window=30,
        email=True,
        asof=True,
        full_name="train_window30_asof.csv",
    )
    run(
        "V4 June",
        DATA / "Data_junio_window30_asof",
        "2026-06-01",
        "2026-06-30",
        window=30,
        email=True,
        asof=True,
        full_name=None,
    )
    run(
        "V4 August",
        DATA / "Data_agosto_window30_asof",
        "2026-08-01",
        "2026-08-30",
        window=30,
        email=True,
        asof=True,
        full_name=None,
    )
    run(
        "V5 train through holdout",
        DATA / "_v5_train_no_email",
        "2026-06-10",
        "2026-06-10",
        window=0,
        email=False,
        asof=True,
        full_name="train_no_email_label.csv",
    )
    run(
        "V5 June",
        DATA / "Data_junio_no_email",
        "2026-06-01",
        "2026-06-30",
        window=0,
        email=False,
        asof=True,
        full_name=None,
    )
    run(
        "V5 August",
        DATA / "Data_agosto_no_email",
        "2026-08-01",
        "2026-08-30",
        window=0,
        email=False,
        asof=True,
        full_name=None,
    )
    print("\nALL V4 BUILDS FINISHED", flush=True)

if __name__ == "__main__":
    main()
