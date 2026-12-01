"""
Figure 2 of the article (daily paired measures) from the supplementary score files.

    python figure2_paired_daily.py --junio scores_june.xlsx --agosto scores_august.xlsx \
        --salida Figure2_paired_daily.png

v4: point area is proportional to the number of frauds of the day, so days whose AUC
rests on one to five frauds are visibly small. The weighted means are printed.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

THRESHOLD = 0.03


def daily(d):
    rows = []
    for day, g in d.groupby("day"):
        y = g["fraud_label"]
        if not 0 < y.sum() < len(g):
            continue
        r = {"day": day, "frauds": int(y.sum())}
        for m in ("baseline", "final"):
            s = g[f"score_{m}"]
            a = s >= THRESHOLD
            r[f"AUC_{m}"] = roc_auc_score(y, s)
            r[f"APR_{m}"] = average_precision_score(y, s)
            r[f"Prec_{m}"] = (a & (y == 1)).sum() / a.sum() if a.sum() else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--junio", required=True)
    ap.add_argument("--agosto", required=True)
    ap.add_argument("--salida", default="Figure2_paired_daily.png")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    months = {"June 2026": (daily(pd.read_excel(a.junio)), "#DD8452"),
              "August 2026": (daily(pd.read_excel(a.agosto)), "#4C72B0")}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, (key, title) in enumerate((("AUC", "AUC"), ("APR", "APR"), ("Prec", "Precision at 0.03"))):
        mx = 1.0 if key == "AUC" else max(0.05, max(d[[f"{key}_baseline", f"{key}_final"]].max().max()
                                                    for d, _ in months.values()) * 1.05)
        for name, (d, col) in months.items():
            ax[k].scatter(d[f"{key}_baseline"], d[f"{key}_final"], s=d["frauds"] * 4, alpha=.6, color=col,
                          edgecolor="white", linewidth=.5, label=name)
            if key == "AUC":
                w = d["frauds"]
                print(f"{name}: fraud-weighted daily AUC baseline {np.average(d.AUC_baseline, weights=w):.3f}, "
                      f"final {np.average(d.AUC_final, weights=w):.3f}")
        ax[k].plot([0, mx], [0, mx], "k--", lw=1)
        ax[k].set_xlim(0, mx)
        ax[k].set_ylim(0, mx)
        ax[k].set_title(title)
        ax[k].set_xlabel(f"Daily {title}, baseline")
        ax[k].set_ylabel(f"Daily {title}, final model")
    for f in (5, 20, 60):
        ax[0].scatter([], [], s=f * 4, color="grey", alpha=.5, label=f"{f} frauds")
    ax[0].legend(loc="lower left", fontsize=8, ncol=2)
    fig.suptitle("Each point is one day; point area is proportional to the day's frauds; "
                 "above the diagonal, the final model did better that day")
    fig.tight_layout()
    fig.savefig(a.salida, dpi=a.dpi)
    print("Figure:", a.salida)


if __name__ == "__main__":
    main()
