"""
Recalcula desde el material suplementario las cifras principales del artículo y
las compara con los valores publicados (tolerancia: el redondeo publicado).
v4: añade las cifras por estado del pago, la superposición de junio con el holdout,
la etiqueta alternativa de junio y el AUC diario ponderado por fraudes.

    python verify_article_figures.py --junio scores_june.xlsx --agosto scores_august.xlsx \
        --auditoria audit_results_suazo.xlsx

Termina con código 1 si alguna cifra no coincide.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

UMBRAL = 0.03

# cifra publicada: (valor, decimales)
PUBLICADO = {
    "June AUC baseline": (0.811, 3), "June AUC final": (0.484, 3), "June z": (-18.73, 2),
    "August AUC baseline": (0.729, 3), "August AUC final": (0.554, 3), "August z": (-12.43, 2),
    "June APR baseline": (0.016, 3), "June APR final": (0.037, 3),
    "August APR baseline": (0.017, 3), "August APR final": (0.021, 3),
    "June alerts baseline": (28562, 0), "June TP baseline": (398, 0),
    "June alerts final": (774, 0), "June TP final": (30, 0),
    "August alerts baseline": (32077, 0), "August TP baseline": (594, 0),
    "August alerts final": (733, 0), "August TP final": (41, 0),
    "June McNemar only baseline": (393, 0), "June McNemar only final": (25, 0),
    "August McNemar only baseline": (593, 0), "August McNemar only final": (40, 0),
    "June budget 0.5% final TP": (28, 0), "June budget 1% final TP": (36, 0), "June budget 2% final TP": (42, 0),
    "June budget 0.5% baseline TP": (0, 0), "June budget 1% baseline TP": (4, 0), "June budget 2% baseline TP": (9, 0),
    "August budget 0.5% final TP": (36, 0), "August budget 1% final TP": (47, 0), "August budget 2% final TP": (58, 0),
    "August budget 0.5% baseline TP": (0, 0), "August budget 1% baseline TP": (0, 0), "August budget 2% baseline TP": (3, 0),
    "June daily AUC baseline": (0.789, 3), "June daily AUC final": (0.537, 3),
    "August daily AUC baseline": (0.701, 3), "August daily AUC final": (0.549, 3),
    "holdout AUC original": (0.956, 3), "holdout AUC history=0": (0.864, 3),
    "holdout APR original": (0.511, 3), "holdout APR history=0": (0.281, 3),
    # v4: payment status (Table 1, Table 2, Table 3, Table 4, Results 3.1-3.4)
    "June % frauds declined": (82.6, 1), "August % frauds declined": (65.6, 1),
    "June AUC declined flag": (0.806, 3), "August AUC declined flag": (0.716, 3),
    "June baseline AUC for declined": (0.971, 3), "August baseline AUC for declined": (0.976, 3),
    "June final AUC for declined": (0.163, 3), "August final AUC for declined": (0.067, 3),
    "June non-declined AUC baseline": (0.685, 3), "June non-declined AUC final": (0.812, 3),
    "June non-declined z": (4.15, 2),
    "August non-declined AUC baseline": (0.630, 3), "August non-declined AUC final": (0.604, 3),
    "August non-declined z": (-0.84, 2),
    "June declined AUC baseline": (0.464, 3), "June declined AUC final": (0.709, 3),
    "August declined AUC baseline": (0.437, 3), "August declined AUC final": (0.916, 3),
    "June non-declined APR final": (0.186, 3), "August non-declined APR final": (0.041, 3),
    "June 1-10 non-declined AUC final": (0.942, 3), "June 11-30 non-declined AUC baseline": (0.670, 3),
    "June 11-30 non-declined AUC final": (0.746, 3), "June 11-30 all AUC final": (0.419, 3),
    "June final-label AUC baseline": (0.753, 3), "June final-label AUC final": (0.651, 3),
    "June non-declined alerts baseline": (10688, 0), "June non-declined TP baseline": (23, 0),
    "August non-declined alerts baseline": (9219, 0), "August non-declined TP baseline": (60, 0),
    "June non-declined budget 0.5% final TP": (28, 0), "June non-declined budget 2% final TP": (40, 0),
    "August non-declined budget 0.5% final TP": (34, 0), "August non-declined budget 1% final TP": (41, 0),
    "August non-declined budget 2% final TP": (54, 0), "August non-declined budget 2% baseline TP": (1, 0),
    "June weighted daily AUC baseline": (0.809, 3), "June weighted daily AUC final": (0.488, 3),
    "August weighted daily AUC baseline": (0.715, 3), "August weighted daily AUC final": (0.560, 3),
}


def delong_pareado(y, a, b):
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()

    def comps(s):
        x, z = s[pos], s[neg]
        r_all = stats.rankdata(np.r_[x, z])
        auc = (r_all[:m].sum() - m * (m + 1) / 2) / (m * n)
        v10 = (r_all[:m] - stats.rankdata(x)) / n
        v01 = 1 - (r_all[m:] - stats.rankdata(z)) / m
        return auc, v10, v01

    A, a10, a01 = comps(np.asarray(a, float))
    B, b10, b01 = comps(np.asarray(b, float))
    s10, s01 = np.cov(a10, b10), np.cov(a01, b01)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    return A, B, (B - A) / np.sqrt(var)


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    r = stats.rankdata(s); m = y.sum(); n = len(y) - m
    return (r[y == 1].sum() - m * (m + 1) / 2) / (m * n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--junio", required=True)
    ap.add_argument("--agosto", required=True)
    ap.add_argument("--auditoria", required=True)
    a = ap.parse_args()
    calc = {}
    for mes, ruta in (("June", a.junio), ("August", a.agosto)):
        d = pd.read_excel(ruta)
        y = d["fraud_label"].to_numpy()
        A, B, z = delong_pareado(y, d["score_baseline"], d["score_final"])
        calc[f"{mes} AUC baseline"], calc[f"{mes} AUC final"], calc[f"{mes} z"] = A, B, z
        for col, nom in (("score_baseline", "baseline"), ("score_final", "final")):
            calc[f"{mes} APR {nom}"] = average_precision_score(y, d[col])
            al = d[col].to_numpy() >= UMBRAL
            calc[f"{mes} alerts {nom}"] = int(al.sum())
            calc[f"{mes} TP {nom}"] = int((al & (y == 1)).sum())
            for cap in (0.005, 0.01, 0.02):
                tp = 0
                for _, g in d.groupby("day"):
                    k = max(1, int(round(cap * len(g))))
                    tp += int(g.sort_values(col, ascending=False, kind="mergesort").head(k)["fraud_label"].sum())
                etiqueta = f"{cap * 100:g}%"
                calc[f"{mes} budget {etiqueta} {nom} TP"] = tp
            calc[f"{mes} daily AUC {nom}"] = float(np.mean([auc(g["fraud_label"], g[col])
                                                            for _, g in d.groupby("day")]))
        fb = (d["score_baseline"] >= UMBRAL).to_numpy() & (y == 1)
        ff = (d["score_final"] >= UMBRAL).to_numpy() & (y == 1)
        calc[f"{mes} McNemar only baseline"] = int((fb & ~ff).sum())
        calc[f"{mes} McNemar only final"] = int((ff & ~fb).sum())
        # ---- v4: payment status
        dec = (d["status"] == "DECLINED").to_numpy().astype(int)
        calc[f"{mes} % frauds declined"] = dec[y == 1].mean() * 100
        calc[f"{mes} AUC declined flag"] = auc(y, dec)
        calc[f"{mes} baseline AUC for declined"] = auc(dec, d["score_baseline"])
        calc[f"{mes} final AUC for declined"] = auc(dec, d["score_final"])
        for nom, m in (("non-declined", dec == 0), ("declined", dec == 1)):
            sub = d[m]
            A, B, z = delong_pareado(sub["fraud_label"].to_numpy(), sub["score_baseline"], sub["score_final"])
            calc[f"{mes} {nom} AUC baseline"], calc[f"{mes} {nom} AUC final"], calc[f"{mes} {nom} z"] = A, B, z
            calc[f"{mes} {nom} APR final"] = average_precision_score(sub["fraud_label"], sub["score_final"])
        nd = d[dec == 0]
        for col, nom in (("score_baseline", "baseline"), ("score_final", "final")):
            al = nd[col].to_numpy() >= UMBRAL
            calc[f"{mes} non-declined alerts {nom}"] = int(al.sum())
            calc[f"{mes} non-declined TP {nom}"] = int((al & (nd["fraud_label"].to_numpy() == 1)).sum())
            for cap in (0.005, 0.01, 0.02):
                tp = 0
                for _, g in nd.groupby("day"):
                    k = max(1, int(round(cap * len(g))))
                    tp += int(g.sort_values(col, ascending=False, kind="mergesort").head(k)["fraud_label"].sum())
                calc[f"{mes} non-declined budget {cap * 100:g}% {nom} TP"] = tp
            num = den = 0.0
            for _, g in d.groupby("day"):
                k = int(g["fraud_label"].sum())
                if 0 < k < len(g):
                    num += k * auc(g["fraud_label"], g[col]); den += k
            calc[f"{mes} weighted daily AUC {nom}"] = num / den
        if mes == "June":
            day = pd.to_datetime(d["day"])
            for part, m in (("1-10", day <= "2026-06-10"), ("11-30", day > "2026-06-10")):
                sub = d[m.to_numpy()]
                for nom, mm in (("all", np.ones(len(sub), bool)), ("non-declined", (sub["status"] != "DECLINED").to_numpy())):
                    s2 = sub[mm]
                    calc[f"June {part} {nom} AUC baseline"] = auc(s2["fraud_label"], s2["score_baseline"])
                    calc[f"June {part} {nom} AUC final"] = auc(s2["fraud_label"], s2["score_final"])
            yf = d["fraud_label_final"].to_numpy()
            calc["June final-label AUC baseline"] = auc(yf, d["score_baseline"])
            calc["June final-label AUC final"] = auc(yf, d["score_final"])
    b1c = pd.read_excel(a.auditoria, sheet_name="B1c_history_ablation").set_index("set")
    calc["holdout AUC original"] = b1c.loc["holdout", "AUC original"]
    calc["holdout AUC history=0"] = b1c.loc["holdout", "AUC with history = 0"]
    calc["holdout APR original"] = b1c.loc["holdout", "APR original"]
    calc["holdout APR history=0"] = b1c.loc["holdout", "APR with history = 0"]
    errores = 0
    for k, (v, dec) in PUBLICADO.items():
        c = calc.get(k)
        ok = c is not None and round(float(c), dec) == round(v, dec)
        errores += not ok
        print(f"{'OK ' if ok else 'ERR'} {k}: publicado {v} | calculado {c if c is None else round(float(c), dec + 1)}")
    print(f"\n{len(PUBLICADO) - errores} de {len(PUBLICADO)} cifras coinciden.")
    return 1 if errores else 0


if __name__ == "__main__":
    sys.exit(main())
