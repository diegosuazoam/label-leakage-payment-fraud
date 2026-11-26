# -*- coding: utf-8 -*-
"""Funciones auxiliares de la auditoria (v2).

Las usa el notebook paired_evaluation_and_leakage_audit.ipynb y las
prueban los tests de tests/test_audit_utils.py. No leen ni escriben datos
de la empresa: solo reciben arreglos o DataFrames.

Cambios frente a v1 (todo el detalle en CHANGES_v2.md):
- brier_skill: Brier skill score frente a predecir la prevalencia.
- topk_tie_aware: top-k diario con informe de empates en el punto de corte.
- psi: indice de estabilidad poblacional para comparar variables entre meses.
- impute_known_at: sensibilidad para fraudes sin fecha de reporte.
- export_scores: exporta puntajes con decimales correctos y sin order_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "to_utc", "ts_seconds", "brier_skill", "calibration_in_the_large",
    "topk_tie_aware", "psi", "asof_count", "impute_known_at", "export_scores",
]


def to_utc(s):
    return pd.to_datetime(s, utc=True, errors="coerce")


def ts_seconds(s):
    """Fecha -> segundos desde 1970 (float; NaN si falta)."""
    s = to_utc(pd.Series(s))
    return (s - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=float)


# --------------------------------------------------------------------------- calibracion
def brier_skill(y, p):
    """Brier, Brier de referencia (predecir la prevalencia) y Brier skill score.

    BSS = 1 - Brier / (prev * (1 - prev)). BSS <= 0 significa que el modelo no
    mejora a un puntaje constante igual a la tasa de fraude.
    """
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    brier = float(np.mean((p - y) ** 2))
    prev = float(y.mean())
    ref = prev * (1 - prev)
    bss = 1 - brier / ref if ref > 0 else np.nan
    return {"Brier": brier, "Brier referencia": ref, "BSS": bss}


def calibration_in_the_large(y, p):
    """Media predicha, tasa observada y razon observado/esperado (O/E)."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    e = float(p.mean())
    o = float(y.mean())
    return {"media predicha": e, "tasa observada": o, "O/E": o / e if e > 0 else np.nan}


# --------------------------------------------------------------------------- top-k
def topk_tie_aware(scores, y, k, rng=None):
    """Top-k de un dia informando los empates en el punto de corte.

    Devuelve:
      corte            puntaje del k-esimo pago
      n_sobre_corte    pagos con puntaje estrictamente mayor que el corte
      n_empatados      pagos con puntaje igual al corte
      cupos_en_empate  cuantos de los empatados entran en el top-k
      VP_primero       VP con desempate por orden de fila (lo que hacia nlargest)
      VP_esperado      VP esperado con desempate al azar (exacto, sin simular)
      VP_azar          VP de un desempate al azar (si se pasa rng)
      hit_primero      mascara booleana del top-k con desempate por orden de fila
    """
    s = np.asarray(scores, float)
    y = np.asarray(y).astype(int)
    n = len(s)
    k = int(min(max(k, 0), n))
    out = {"k": k, "corte": np.nan, "n_sobre_corte": 0, "n_empatados": 0, "cupos_en_empate": 0,
           "VP_primero": 0, "VP_esperado": 0.0, "VP_azar": np.nan, "hit_primero": np.zeros(n, bool)}
    if k == 0:
        return out
    order = np.argsort(-s, kind="mergesort")          # estable: empates por orden de fila
    cut = s[order[k - 1]]
    above = s > cut
    tied = s == cut
    n_above = int(above.sum())
    n_tied = int(tied.sum())
    slots = k - n_above
    hit_first = np.zeros(n, bool)
    hit_first[order[:k]] = True
    tp_above = int((above & (y == 1)).sum())
    fraud_tied = int((tied & (y == 1)).sum())
    out.update({"corte": float(cut), "n_sobre_corte": n_above, "n_empatados": n_tied,
                "cupos_en_empate": slots, "VP_primero": int((hit_first & (y == 1)).sum()),
                "VP_esperado": tp_above + (slots * fraud_tied / n_tied if n_tied else 0.0),
                "hit_primero": hit_first})
    if rng is not None:
        tied_idx = np.flatnonzero(tied)
        pick = rng.choice(tied_idx, size=slots, replace=False) if slots > 0 else np.array([], int)
        out["VP_azar"] = tp_above + int((y[pick] == 1).sum())
    return out


# --------------------------------------------------------------------------- deriva
def psi(expected, actual, bins=10):
    """Indice de estabilidad poblacional (PSI) con cortes por cuantiles de 'expected'.

    Convencion habitual: < 0,10 estable; 0,10-0,25 cambio moderado; > 0,25 cambio fuerte.
    """
    e = pd.to_numeric(pd.Series(expected), errors="coerce").dropna().to_numpy(float)
    a = pd.to_numeric(pd.Series(actual), errors="coerce").dropna().to_numpy(float)
    if len(e) == 0 or len(a) == 0:
        return np.nan
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:                                 # variable constante en 'expected'
        return 0.0 if np.all(a == e[0]) else np.inf
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    eps = 1e-6
    pe = np.clip(pe, eps, None)
    pa = np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


# --------------------------------------------------------------------------- as-of
def asof_count(keys, txn_time, flag, known_at):
    """Para cada pago, cuantos pagos de la misma clave con flag=1 ya estaban
    reportados ANTES de la hora del pago (known_at < txn_time).

    keys, txn_time, flag y known_at son arreglos alineados del mismo largo.
    Un fraude sin fecha de reporte (NaN) nunca cuenta como conocido.
    """
    keys = pd.Series(keys).astype(str).to_numpy()
    t = ts_seconds(txn_time)
    kn = ts_seconds(known_at)
    kn = np.where(np.isnan(kn), np.nan, np.maximum(kn, t))   # nunca antes de su propio pago
    flag = np.asarray(flag)
    out = np.zeros(len(keys))
    ev = pd.DataFrame({"k": keys, "kn": kn})[(flag == 1) & ~np.isnan(kn)]
    if ev.empty:
        return out
    known_by_key = {k: np.sort(g["kn"].to_numpy()) for k, g in ev.groupby("k")}
    idx_by_key = pd.Series(keys).groupby(keys).indices
    for k, arr in known_by_key.items():
        ix = idx_by_key.get(k)
        if ix is not None:
            out[ix] = np.searchsorted(arr, t[ix], side="left")
    return out


def impute_known_at(known_at, txn_time, is_fraud, lag_days):
    """Sensibilidad: a los fraudes SIN fecha de reporte se les asigna
    fecha = fecha del pago + lag_days (por ejemplo, la mediana observada).
    Los pagos no fraudulentos y los fraudes con fecha no cambian."""
    kn = to_utc(pd.Series(known_at)).reset_index(drop=True)
    t = to_utc(pd.Series(txn_time)).reset_index(drop=True)
    f = pd.Series(np.asarray(is_fraud)).reset_index(drop=True) == 1
    fill = f & kn.isna() & t.notna()
    kn = kn.copy()
    kn[fill] = t[fill] + pd.Timedelta(days=float(lag_days))
    return kn


# --------------------------------------------------------------------------- exportacion
def export_scores(df, path_xlsx=None, path_csv=None, keep_cols=("day", "y", "y_final", "status", "s_baseline", "s_final")):
    """Exporta puntajes sin identificadores de la empresa.

    - Sustituye order_id por un correlativo (fila_1, fila_2, ...).
    - Escribe el xlsx con numeros (no texto), asi Excel no reinterpreta el separador decimal.
    - Escribe el CSV con punto decimal y 10 cifras significativas.
    """
    cols = [c for c in keep_cols if c in df.columns]
    out = df[cols].copy()
    out.insert(0, "fila", [f"fila_{i}" for i in range(1, len(out) + 1)])
    for c in ("s_baseline", "s_final"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
            bad = out[c].notna() & ~out[c].between(0, 1)
            if bad.any():
                raise ValueError(f"{c}: {int(bad.sum())} puntajes fuera de [0, 1]")
    if "day" in out.columns:
        out["day"] = pd.to_datetime(out["day"]).dt.date
    if path_xlsx:
        with pd.ExcelWriter(path_xlsx, engine="openpyxl") as w:
            out.to_excel(w, index=False, sheet_name="puntajes")
            ws = w.sheets["puntajes"]
            for j, c in enumerate(out.columns, start=1):
                if c.startswith("s_"):
                    for cell in ws.iter_cols(min_col=j, max_col=j, min_row=2):
                        for x in cell:
                            x.number_format = "0.000000000"
    if path_csv:
        out.to_csv(path_csv, index=False, float_format="%.10g")
    return out
