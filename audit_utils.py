from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = [
    "to_utc", "ts_seconds", "brier_skill", "calibration_in_the_large",
    "topk_tie_aware", "psi", "asof_count", "impute_known_at", "export_scores",
    "delong_single", "delong_paired", "delong_independent", "day_bootstrap",
    "mcnemar_exact", "weighted_daily_auc", "compare_models",
]

def to_utc(s):
    return pd.to_datetime(s, utc=True, errors="coerce")

def ts_seconds(s):

    s = to_utc(pd.Series(s))
    return (s - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=float)

def brier_skill(y, p):

    y = np.asarray(y, float)
    p = np.asarray(p, float)
    brier = float(np.mean((p - y) ** 2))
    prev = float(y.mean())
    ref = prev * (1 - prev)
    bss = 1 - brier / ref if ref > 0 else np.nan
    return {"Brier": brier, "Brier referencia": ref, "BSS": bss}

def calibration_in_the_large(y, p):

    y = np.asarray(y, float)
    p = np.asarray(p, float)
    e = float(p.mean())
    o = float(y.mean())
    return {"media predicha": e, "tasa observada": o, "O/E": o / e if e > 0 else np.nan}

def topk_tie_aware(scores, y, k, rng=None):

    s = np.asarray(scores, float)
    y = np.asarray(y).astype(int)
    n = len(s)
    k = int(min(max(k, 0), n))
    out = {"k": k, "corte": np.nan, "n_sobre_corte": 0, "n_empatados": 0, "cupos_en_empate": 0,
           "VP_primero": 0, "VP_esperado": 0.0, "VP_azar": np.nan, "hit_primero": np.zeros(n, bool)}
    if k == 0:
        return out
    order = np.argsort(-s, kind="mergesort")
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

def psi(expected, actual, bins=10):

    e = pd.to_numeric(pd.Series(expected), errors="coerce").dropna().to_numpy(float)
    a = pd.to_numeric(pd.Series(actual), errors="coerce").dropna().to_numpy(float)
    if len(e) == 0 or len(a) == 0:
        return np.nan
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.all(a == e[0]) else np.inf
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    eps = 1e-6
    pe = np.clip(pe, eps, None)
    pa = np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))

def asof_count(keys, txn_time, flag, known_at):

    keys = pd.Series(keys).astype(str).to_numpy()
    t = ts_seconds(txn_time)
    kn = ts_seconds(known_at)
    kn = np.where(np.isnan(kn), np.nan, np.maximum(kn, t))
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

    kn = to_utc(pd.Series(known_at)).reset_index(drop=True)
    t = to_utc(pd.Series(txn_time)).reset_index(drop=True)
    f = pd.Series(np.asarray(is_fraud)).reset_index(drop=True) == 1
    fill = f & kn.isna() & t.notna()
    kn = kn.copy()
    kn[fill] = t[fill] + pd.Timedelta(days=float(lag_days))
    return kn

def export_scores(df, path_xlsx=None, path_csv=None, keep_cols=("day", "y", "y_final", "status", "s_baseline", "s_final")):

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

def _delong_components(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    tx, ty = stats.rankdata(pos), stats.rankdata(neg)
    tz = stats.rankdata(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    return auc, (tz[:m] - tx) / n, 1 - (tz[m:] - ty) / m

def delong_single(y, s):

    y = np.asarray(y).astype(int)
    a, v10, v01 = _delong_components(y, s)
    var = np.var(v10, ddof=1) / y.sum() + np.var(v01, ddof=1) / (1 - y).sum()
    se = float(np.sqrt(var))
    return {"auc": float(a), "var": float(var), "lo": float(a - 1.96 * se), "hi": float(a + 1.96 * se)}

def delong_paired(y, s1, s2):

    y = np.asarray(y).astype(int)
    a1, v10_1, v01_1 = _delong_components(y, s1)
    a2, v10_2, v01_2 = _delong_components(y, s2)
    m, n = int(y.sum()), int((1 - y).sum())
    S = np.cov(np.vstack([v10_1, v10_2])) / m + np.cov(np.vstack([v01_1, v01_2])) / n
    var_d = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a2 - a1) / np.sqrt(var_d) if var_d > 0 else np.nan
    return {"auc_1": float(a1), "auc_2": float(a2), "dif": float(a2 - a1), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan}

def delong_independent(y1, s1, y2, s2):

    r1, r2 = delong_single(y1, s1), delong_single(y2, s2)
    z = (r2["auc"] - r1["auc"]) / np.sqrt(r1["var"] + r2["var"])
    return {"auc_1": r1["auc"], "auc_2": r2["auc"], "dif": r2["auc"] - r1["auc"], "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}

def day_bootstrap(df, fn, day_col="day", n_boot=1000, seed=2026):

    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in df.groupby(day_col)]
    out = np.full(n_boot, np.nan)
    for b in range(n_boot):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        sub = df.loc[ix]
        try:
            out[b] = fn(sub)
        except ValueError:
            pass
    return out

def _boot_summary(reps, observed):
    r = reps[np.isfinite(reps)]
    lo, hi = np.percentile(r, [2.5, 97.5])
    p = float(min(1.0, 2 * min((r <= 0).mean(), (r >= 0).mean())))
    return {"obs": float(observed), "lo": float(lo), "hi": float(hi), "p": p, "n_valid": int(len(r))}

def mcnemar_exact(only_a, only_b):

    n = int(only_a + only_b)
    if n == 0:
        return 1.0
    return float(stats.binomtest(int(min(only_a, only_b)), n, 0.5).pvalue)

def weighted_daily_auc(df, score, y="y", day_col="day"):

    num = den = 0.0
    for _, g in df.groupby(day_col):
        k = int(g[y].sum())
        if 0 < k < len(g):
            num += k * roc_auc_score(g[y], g[score])
            den += k
    return num / den if den else np.nan

def _fast_auc(y, s):

    m = int(y.sum())
    n = len(y) - m
    if m == 0 or n == 0:
        return np.nan
    r = stats.rankdata(s)
    return (r[y == 1].sum() - m * (m + 1) / 2) / (m * n)

def _fast_ap(y, s):

    m = int(y.sum())
    if m == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    tp = np.cumsum(ys)[last]
    fp = (last + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / m
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

def compare_models(df, s1="s_baseline", s2="s_final", y="y", day_col="day", n_boot=1000, seed=2026):

    d = df.reset_index(drop=True)
    yy = d[y].to_numpy().astype(int)
    a1, a2 = d[s1].to_numpy(float), d[s2].to_numpy(float)
    r1, r2 = delong_single(yy, a1), delong_single(yy, a2)
    dl = delong_paired(yy, a1, a2)
    apr1, apr2 = _fast_ap(yy, a1), _fast_ap(yy, a2)
    rng = np.random.default_rng(seed)
    groups = [g for g in d.groupby(day_col).indices.values()]
    auc_reps, apr_reps = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    for b in range(n_boot):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        yb = yy[ix]
        auc_reps[b] = _fast_auc(yb, a2[ix]) - _fast_auc(yb, a1[ix])
        apr_reps[b] = _fast_ap(yb, a2[ix]) - _fast_ap(yb, a1[ix])
    ab, pb = _boot_summary(auc_reps, dl["dif"]), _boot_summary(apr_reps, apr2 - apr1)
    return {"n": len(d), "frauds": int(yy.sum()), "prevalence": float(yy.mean()),
            "AUC 1": r1["auc"], "AUC 1 lo": r1["lo"], "AUC 1 hi": r1["hi"],
            "AUC 2": r2["auc"], "AUC 2 lo": r2["lo"], "AUC 2 hi": r2["hi"],
            "AUC dif": dl["dif"], "DeLong z": dl["z"], "DeLong p": dl["p"],
            "AUC dif boot lo": ab["lo"], "AUC dif boot hi": ab["hi"], "AUC dif boot p": ab["p"],
            "APR 1": float(apr1), "APR 2": float(apr2), "APR dif": float(apr2 - apr1),
            "APR dif boot lo": pb["lo"], "APR dif boot hi": pb["hi"], "APR dif boot p": pb["p"]}
