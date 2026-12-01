# -*- coding: utf-8 -*-
"""v2: construye los datasets diarios de agosto con el historial de etiquetas as-of.

Uso (desde article/code):
    set HISTORY_ASOF=1            (Windows)   |   export HISTORY_ASOF=1   (Linux/Mac)
    python build_august_asof.py

Escribe solo en article/data/Data_agosto_asof. No cambia los datasets del sistema.
Luego, en el notebook: DAILY_ASOF = {'junio': '.../Data_junio_full_asof', 'agosto': '.../Data_agosto_asof'}
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "colabs"))
sys.path.insert(0, str(ROOT / "colabs" / "Post-test"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["HISTORY_ASOF"] = "1"
os.environ["POSTTEST_START"] = "2026-08-01"
os.environ["POSTTEST_END"] = "2026-08-30"
os.environ["POSTTEST_SKIP_FULL"] = "1"

OUT = Path(__file__).resolve().parents[1] / "data" / "Data_agosto_asof"
OUT.mkdir(parents=True, exist_ok=True)

import build_dataset  # noqa: E402

build_dataset.HISTORY_ASOF = True
build_dataset.POSTTEST_START = "2026-08-01"
build_dataset.POSTTEST_END = "2026-08-30"
build_dataset.POSTTEST_DATASETS = OUT

if __name__ == "__main__":
    build_dataset.main()
