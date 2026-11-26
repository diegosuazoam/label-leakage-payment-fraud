# -*- coding: utf-8 -*-
"""Build June daily datasets with the full post-test pipeline.

Writes only to article/data/Data_junio_full. Does not change the system outputs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "colabs"))
sys.path.insert(0, str(ROOT / "colabs" / "Post-test"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["POSTTEST_START"] = "2026-06-01"
os.environ["POSTTEST_END"] = "2026-06-30"
os.environ["POSTTEST_SKIP_FULL"] = "1"

# v2: con HISTORY_ASOF=1 escribe en otra carpeta para no pisar los datasets de v1
_ASOF = os.environ.get("HISTORY_ASOF", "0") == "1"
OUT = Path(__file__).resolve().parents[1] / "data" / ("Data_junio_full_asof" if _ASOF else "Data_junio_full")
OUT.mkdir(parents=True, exist_ok=True)

import build_dataset  # noqa: E402

build_dataset.POSTTEST_START = "2026-06-01"
build_dataset.POSTTEST_END = "2026-06-30"
build_dataset.POSTTEST_DATASETS = OUT

if __name__ == "__main__":
    build_dataset.main()
