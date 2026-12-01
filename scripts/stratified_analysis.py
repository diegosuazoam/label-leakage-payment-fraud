"""
v4. Analyses added after the internal Frontiers-style review. They use only the
supplementary score files, so anyone can rerun them.

    python scripts/stratified_analysis.py --junio scores_june.xlsx --agosto scores_august.xlsx \
        --salida stratified_results.xlsx --figura Figure1_auc_by_status.png

Sheets written:
  C1_auc_by_status          paired comparison (DeLong + day bootstrap) for all payments,
                            non-declined payments and declined payments
  C2_declined_proxy         how much of each score is explained by payment status
  C3_threshold_nondeclined  0.03 threshold on non-declined payments, with exact McNemar
  C4_budget_nondeclined     equal daily review budget on non-declined payments
  C5_june_holdout_overlap   June 1-10 (inside the selection holdout window) vs June 11-30
  C6_label_sensitivity      June with the final-file label, by stratum
  C7_daily_auc_weighted     simple and fraud-weighted daily mean AUC
  C8_label_disagreement     June label disagreements by payment status

Convention: differences are final minus baseline.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audit_utils import (compare_models, mcnemar_exact, topk_tie_aware,  # noqa: E402
                         weighted_daily_auc)

THRESHOLD = 0.03
BUDGETS = (0.005, 0.01, 0.02)
OVERLAP_END = pd.Timestamp("2026-06-10")


def load(path):
    d = pd.read_excel(path)
    d = d.rename(columns={"fraud_label": "y", "fraud_label_final": "y_final",
                          "score_baseline": "s_baseline", "score_final": "s_final"})
    d["day"] = pd.to_datetime(d["day"])
    d["declined"] = (d["status"] == "DECLINED").astype(int)
    return d


def strata(d):
    return {"all payments": d, "non-declined": d[d.declined == 0], "declined": d[d.declined == 1]}


def row(month, stratum, r, label="baseline-file label"):
    return {"month": month, "stratum": stratum, "label": label, "payments": r["n"], "frauds": r["frauds"],
            "prevalence": r["prevalence"],
            "AUC baseline": r["AUC 1"], "AUC baseline 95% CI": f'{r["AUC 1 lo"]:.3f}-{r["AUC 1 hi"]:.3f}',
            "AUC final": r["AUC 2"], "AUC final 95% CI": f'{r["AUC 2 lo"]:.3f}-{r["AUC 2 hi"]:.3f}',
            "AUC difference": r["AUC dif"], "DeLong z": r["DeLong z"], "DeLong p": r["DeLong p"],
            "AUC diff, day-bootstrap 95% CI": f'{r["AUC dif boot lo"]:.3f} to {r["AUC dif boot hi"]:.3f}',
            "AUC diff, day-bootstrap p": r["AUC dif boot p"],
            "APR baseline": r["APR 1"], "APR final": r["APR 2"], "APR difference": r["APR dif"],
            "APR diff, day-bootstrap 95% CI": f'{r["APR dif boot lo"]:.4f} to {r["APR dif boot hi"]:.4f}',
            "APR diff, day-bootstrap p": r["APR dif boot p"]}


def threshold_rows(month, d):
    out = []
    y = d.y.to_numpy()
    hits = {}
    for m in ("baseline", "final"):
        a = d[f"s_{m}"].to_numpy() >= THRESHOLD
        hits[m] = a
        tp = int((a & (y == 1)).sum())
        out.append({"month": month, "model": m, "alerts": int(a.sum()), "TP": tp, "FP": int(a.sum()) - tp,
                    "FN": int(y.sum()) - tp, "precision": tp / a.sum() if a.sum() else np.nan,
                    "recall": tp / y.sum()})
    ob = int((hits["baseline"] & ~hits["final"] & (y == 1)).sum())
    of = int((hits["final"] & ~hits["baseline"] & (y == 1)).sum())
    out.append({"month": month, "model": f"McNemar exact: only baseline {ob} | only final {of}",
                "precision": np.nan, "recall": mcnemar_exact(ob, of)})
    return out


def budget_rows(month, d, rng):
    out = []
    for cap in BUDGETS:
        hit = {m: np.zeros(len(d), bool) for m in ("baseline", "final")}
        exp_tp = {"baseline": 0.0, "final": 0.0}
        for _, g in d.groupby("day"):
            k = max(1, int(round(cap * len(g))))
            pos = d.index.get_indexer(g.index)
            for m in hit:
                r = topk_tie_aware(g[f"s_{m}"].to_numpy(), g.y.to_numpy(), k, rng)
                hit[m][pos[r["hit_primero"]]] = True
                exp_tp[m] += r["VP_esperado"]
        y = d.y.to_numpy() == 1
        ob = int((hit["baseline"] & ~hit["final"] & y).sum())
        of = int((hit["final"] & ~hit["baseline"] & y).sum())
        for m in hit:
            tp = int((hit[m] & y).sum())
            out.append({"month": month, "daily capacity": f"{cap:.1%}", "model": m, "alerts": int(hit[m].sum()),
                        "TP (row order)": tp, "TP expected (random ties)": round(exp_tp[m], 2),
                        "precision": tp / hit[m].sum(), "recall": tp / y.sum(),
                        "McNemar exact p": mcnemar_exact(ob, of),
                        "only this model": ob if m == "baseline" else of})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--junio", required=True)
    ap.add_argument("--agosto", required=True)
    ap.add_argument("--salida", default="stratified_results.xlsx")
    ap.add_argument("--figura", default="Figure1_auc_by_status.png")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    months = {"June": load(a.junio), "August": load(a.agosto)}
    rng = np.random.default_rng(2026)
    T = {k: [] for k in ("C1_auc_by_status", "C2_declined_proxy", "C3_threshold_nondeclined",
                         "C4_budget_nondeclined", "C5_june_holdout_overlap", "C6_label_sensitivity",
                         "C7_daily_auc_weighted", "C8_label_disagreement")}

    for month, d in months.items():
        for name, sub in strata(d).items():
            T["C1_auc_by_status"].append(row(month, name, compare_models(sub, n_boot=a.n_boot)))
            print(month, name, "done", flush=True)
        T["C2_declined_proxy"].append({
            "month": month, "% of payments declined": d.declined.mean() * 100,
            "% of frauds declined": d.loc[d.y == 1, "declined"].mean() * 100,
            "fraud rate, declined": d.loc[d.declined == 1, "y"].mean(),
            "fraud rate, non-declined": d.loc[d.declined == 0, "y"].mean(),
            "AUC of DECLINED flag for fraud": roc_auc_score(d.y, d.declined),
            "AUC of baseline score for DECLINED": roc_auc_score(d.declined, d.s_baseline),
            "AUC of final score for DECLINED": roc_auc_score(d.declined, d.s_final),
            "median final score, declined": d.loc[d.declined == 1, "s_final"].median(),
            "median final score, non-declined": d.loc[d.declined == 0, "s_final"].median(),
            "median baseline score, declined": d.loc[d.declined == 1, "s_baseline"].median(),
            "median baseline score, non-declined": d.loc[d.declined == 0, "s_baseline"].median()})
        nd = d[d.declined == 0].reset_index(drop=True)
        T["C3_threshold_nondeclined"] += threshold_rows(month, nd)
        T["C4_budget_nondeclined"] += budget_rows(month, nd, rng)
        for name, sub in strata(d).items():
            if len(sub) and sub.y.sum():
                T["C7_daily_auc_weighted"].append({
                    "month": month, "stratum": name,
                    "days with both classes": int(sub.groupby("day").y.agg(lambda s: 0 < s.sum() < len(s)).sum()),
                    "simple mean daily AUC baseline": sub.groupby("day").apply(
                        lambda g: roc_auc_score(g.y, g.s_baseline) if 0 < g.y.sum() < len(g) else np.nan).mean(),
                    "simple mean daily AUC final": sub.groupby("day").apply(
                        lambda g: roc_auc_score(g.y, g.s_final) if 0 < g.y.sum() < len(g) else np.nan).mean(),
                    "fraud-weighted daily AUC baseline": weighted_daily_auc(sub, "s_baseline"),
                    "fraud-weighted daily AUC final": weighted_daily_auc(sub, "s_final")})

    j = months["June"]
    for part, sub in {"June 1-10 (inside holdout window)": j[j.day <= OVERLAP_END],
                      "June 11-30 (after holdout window)": j[j.day > OVERLAP_END]}.items():
        for name, s2 in strata(sub).items():
            T["C5_june_holdout_overlap"].append(row(part, name, compare_models(s2, n_boot=a.n_boot)))
    jf = j.assign(y=j.y_final)
    for name, sub in strata(jf).items():
        T["C6_label_sensitivity"].append(row("June", name, compare_models(sub, n_boot=a.n_boot), "final-file label"))
    dis = j[j.y != j.y_final]
    for st, g in dis.groupby("status"):
        T["C8_label_disagreement"].append({"status": st, "payments": len(g),
                                           "fraud only in baseline file": int(((g.y == 1) & (g.y_final == 0)).sum()),
                                           "fraud only in final file": int(((g.y == 0) & (g.y_final == 1)).sum())})

    with pd.ExcelWriter(a.salida, engine="openpyxl") as w:
        for k, v in T.items():
            pd.DataFrame(v).to_excel(w, sheet_name=k[:31], index=False)
    print("Workbook:", a.salida)

    # Figure: AUC with 95% CI by stratum and model
    c1 = pd.DataFrame(T["C1_auc_by_status"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    colors = {"baseline": "#4C72B0", "final": "#DD8452"}
    for i, month in enumerate(("June", "August")):
        sub = c1[c1.month == month].reset_index(drop=True)
        for k, (m, col) in enumerate((("baseline", "AUC baseline"), ("final", "AUC final"))):
            ci = sub[f"{col} 95% CI"].str.split("-", expand=True).astype(float)
            x = np.arange(len(sub)) + (k - 0.5) * 0.25
            ax[i].errorbar(x, sub[col], yerr=[sub[col] - ci[0], ci[1] - sub[col]], fmt="o", capsize=4,
                           color=colors[m], label="Baseline" if m == "baseline" else "Final model")
        ax[i].axhline(0.5, color="k", ls="--", lw=1)
        ax[i].set_xticks(range(len(sub)))
        ax[i].set_xticklabels([f"{s}\n({f} frauds)" for s, f in zip(sub.stratum, sub.frauds)])
        ax[i].set_title(f"{month} 2026")
        ax[i].set_ylim(0.3, 1.0)
    ax[0].set_ylabel("AUC (95% CI)")
    ax[0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(a.figura, dpi=300)
    print("Figure:", a.figura)


if __name__ == "__main__":
    main()
