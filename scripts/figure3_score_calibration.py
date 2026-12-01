import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

UMBRAL = 0.03
NOMBRES = {"score_baseline": "Baseline", "score_final": "Final model"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--junio", required=True)
    ap.add_argument("--agosto", required=True)
    ap.add_argument("--salida", default="Figure3_score_calibration.png")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    meses = {"June 2026": pd.read_excel(a.junio), "August 2026": pd.read_excel(a.agosto)}
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for i, (mes, d) in enumerate(meses.items()):
        y = d["fraud_label"].to_numpy()
        lo = np.floor(np.log10(max(d[list(NOMBRES)].min().min(), 1e-12)))
        bins = np.linspace(lo, 0, 90)
        for col, nom in NOMBRES.items():
            s = d[col].clip(1e-12, 1 - 1e-12).to_numpy()
            ax[i, 0].hist(np.log10(s), bins=bins, alpha=.5, label=nom)
            frac, mean = calibration_curve(y, s, n_bins=10, strategy="quantile")
            ok = frac > 0
            ax[i, 1].plot(mean[ok], frac[ok], "o-", label=nom)
        ax[i, 0].axvline(np.log10(UMBRAL), color="k", ls="--", lw=1)
        ax[i, 0].set_title(f"{mes}: score distribution")
        ax[i, 0].set_xlabel("log10(score)")
        ax[i, 0].set_ylabel("Payments")
        ax[i, 0].legend()
        ax[i, 1].plot([1e-8, 1], [1e-8, 1], "k--", lw=1, label="Perfect calibration")
        ax[i, 1].axhline(y.mean(), color="grey", ls=":", lw=1, label="Observed fraud rate")
        ax[i, 1].set_xscale("log")
        ax[i, 1].set_yscale("log")
        ax[i, 1].set_xlim(1e-7, 1)
        ax[i, 1].set_ylim(1e-4, 1)
        ax[i, 1].set_title(f"{mes}: reliability, 10 quantile bins (log-log)")
        ax[i, 1].set_xlabel("Mean predicted probability")
        ax[i, 1].set_ylabel("Observed fraud fraction")
        ax[i, 1].legend()
    fig.tight_layout()
    fig.savefig(a.salida, dpi=a.dpi)
    print("Figura:", a.salida)

if __name__ == "__main__":
    main()
