# -*- coding: utf-8 -*-
"""Pruebas de audit_utils con datos sinteticos (no usan datos de la empresa).

Ejecutar desde la carpeta de codigo:  python -m pytest -q tests
o sin pytest:                          python tests/test_audit_utils.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audit_utils import (asof_count, brier_skill, calibration_in_the_large,  # noqa: E402
                             export_scores, impute_known_at, psi, topk_tie_aware)


def test_brier_skill_constante_es_cero():
    y = np.array([0] * 99 + [1])
    r = brier_skill(y, np.full(100, 0.01))
    assert abs(r["BSS"]) < 1e-12
    assert abs(r["Brier"] - r["Brier referencia"]) < 1e-12


def test_brier_skill_negativo_si_sobreestima():
    y = np.array([0] * 99 + [1])
    assert brier_skill(y, np.full(100, 0.5))["BSS"] < 0


def test_calibration_in_the_large():
    r = calibration_in_the_large([0, 0, 0, 1], [0.1, 0.1, 0.1, 0.1])
    assert abs(r["O/E"] - 2.5) < 1e-12


def test_topk_sin_empates():
    s = np.array([0.9, 0.8, 0.7, 0.1])
    y = np.array([1, 0, 1, 0])
    r = topk_tie_aware(s, y, 2)
    assert r["n_empatados"] == 1 and r["cupos_en_empate"] == 1
    assert r["VP_primero"] == 1 and r["VP_esperado"] == 1.0


def test_topk_con_empates_desempate_por_orden_sesga():
    # 10 pagos empatados en 0.5; el unico fraude esta al final del archivo.
    s = np.full(10, 0.5)
    y = np.zeros(10, int)
    y[-1] = 1
    r = topk_tie_aware(s, y, 2, rng=np.random.default_rng(0))
    assert r["n_empatados"] == 10 and r["cupos_en_empate"] == 2
    assert r["VP_primero"] == 0                 # lo que hacia nlargest(keep='first')
    assert abs(r["VP_esperado"] - 0.2) < 1e-12  # 2 cupos * 1/10


def test_topk_coincide_con_nlargest():
    rng = np.random.default_rng(1)
    s = np.round(rng.random(500), 2)            # redondeo fuerza empates
    y = (rng.random(500) < 0.05).astype(int)
    k = 25
    r = topk_tie_aware(s, y, k)
    ref = pd.Series(s).nlargest(k).index
    assert r["VP_primero"] == int(y[ref].sum())


def test_psi():
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.02
    assert psi(a, rng.normal(1.0, 1, size=5000)) > 0.25


def test_asof_count_solo_cuenta_lo_reportado_antes():
    keys = ["a", "a", "a", "b"]
    t = pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-20", "2026-01-21"], utc=True)
    flag = [1, 0, 0, 1]
    known = pd.to_datetime(["2026-01-10", None, None, "2026-01-22"], utc=True)
    out = asof_count(keys, t, flag, known)
    # el fraude del dia 1 se reporta el dia 10: el pago del dia 5 no lo conoce, el del 20 si
    assert out.tolist() == [0, 0, 1, 0]


def test_asof_count_fraude_sin_fecha_no_cuenta():
    keys = ["a", "a"]
    t = pd.to_datetime(["2026-01-01", "2026-03-01"], utc=True)
    out = asof_count(keys, t, [1, 0], [None, None])
    assert out.tolist() == [0, 0]


def test_impute_known_at():
    t = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"], utc=True)
    known = pd.to_datetime([None, "2026-01-05", None], utc=True)
    out = impute_known_at(known, t, [1, 1, 0], 10)
    assert out[0] == pd.Timestamp("2026-01-11", tz="UTC")
    assert out[1] == pd.Timestamp("2026-01-05", tz="UTC")
    assert pd.isna(out[2])


def test_export_scores_decimales_y_sin_order_id():
    df = pd.DataFrame({"order_id": ["2237340.0", None], "day": ["2026-06-01", "2026-06-02"],
                       "y": [0, 1], "s_baseline": [0.0197720080614089, 0.5],
                       "s_final": [7.3e-06, 0.03]})
    with tempfile.TemporaryDirectory() as d:
        px, pc = os.path.join(d, "p.xlsx"), os.path.join(d, "p.csv")
        export_scores(df, px, pc)
        back = pd.read_excel(px)
        assert "order_id" not in back.columns
        assert back["fila"].tolist() == ["fila_1", "fila_2"]
        assert np.allclose(back["s_baseline"], df["s_baseline"])
        assert np.allclose(back["s_final"], df["s_final"])
        assert np.allclose(pd.read_csv(pc)["s_final"], df["s_final"])


def test_export_scores_rechaza_puntajes_fuera_de_rango():
    df = pd.DataFrame({"day": ["2026-06-01"], "y": [0], "s_baseline": [1.97e16], "s_final": [0.1]})
    try:
        export_scores(df)
    except ValueError:
        return
    raise AssertionError("debio rechazar un puntaje > 1")


def test_asof_count_reporte_anterior_al_pago_se_corrige():
    # fecha de reporte mal cargada (antes del propio pago): no debe contar para pagos anteriores
    keys = ["a", "a"]
    t = pd.to_datetime(["2026-01-05", "2026-01-12"], utc=True)
    out = asof_count(keys, t, [0, 1], [None, "2026-01-02"])
    assert out.tolist() == [0, 0]


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
    print(f"{len(fns)} pruebas OK")
