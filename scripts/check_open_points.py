"""
Three checks that the article states as limitations. They need the confidential files.

    python scripts/check_open_points.py \
        --train data/train.csv \
        --month junio=data/june_paired.csv --month agosto=data/august_paired.csv \
        --model colabs/Post-test/model/final_model.pkl --config colabs/Post-test/model/final_feature_config.json \
        --scored scores_august.xlsx --scored-data data/august_paired.csv

1. Fraud by payment status in training, holdout, and each month (does the label change?).
2. Refunded amount of the current payment as a fraud signal among non-declined payments
   (how much of the baseline's ranking can come from refunds recorded later?).
3. Rescore the saved model on up to 100 rows and compare with the stored score column.

Each CSV needs: fraud_label, status, transaction_datetime; check 2 also needs amountrefunded.
For check 3, --scored-data must hold the model's input columns in the same row order as --scored.
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SPLIT_DATE = pd.Timestamp("2026-04-28", tz="UTC")


def by_status(df, name):
    d = df.assign(declined=(df["status"].astype(str).str.strip() == "DECLINED"))
    y = d["fraud_label"].astype(int)
    return {"set": name, "payments": len(d), "frauds": int(y.sum()),
            "% payments declined": 100 * d["declined"].mean(),
            "% frauds declined": 100 * d.loc[y == 1, "declined"].mean() if y.sum() else np.nan,
            "fraud rate declined": y[d["declined"]].mean(), "fraud rate non-declined": y[~d["declined"]].mean()}


def refund_signal(df, name):
    d = df[df["status"].astype(str).str.strip() != "DECLINED"]
    y = d["fraud_label"].astype(int)
    r = (pd.to_numeric(d["amountrefunded"], errors="coerce").fillna(0) > 0).astype(int)
    if y.nunique() < 2:
        return {"set": name, "note": "one class only"}
    return {"set": name, "non-declined payments": len(d), "frauds": int(y.sum()),
            "% frauds refunded": 100 * r[y == 1].mean(), "% legitimate refunded": 100 * r[y == 0].mean(),
            "AUC of refunded flag": roc_auc_score(y, r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train")
    ap.add_argument("--month", action="append", default=[], help="name=path.csv")
    ap.add_argument("--model")
    ap.add_argument("--config")
    ap.add_argument("--scored")
    ap.add_argument("--scored-data")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()

    sets = {}
    if a.train:
        t = pd.read_csv(a.train, low_memory=False)
        ts = pd.to_datetime(t["transaction_datetime"], utc=True, errors="coerce")
        sets["training"], sets["holdout"] = t[ts < SPLIT_DATE], t[ts >= SPLIT_DATE]
    for m in a.month:
        k, p = m.split("=", 1)
        sets[k] = pd.read_csv(p, low_memory=False)

    if sets:
        print("\n1. Fraud by payment status")
        print(pd.DataFrame([by_status(v, k) for k, v in sets.items()]).round(4).to_string(index=False))
        rows = [refund_signal(v, k) for k, v in sets.items() if "amountrefunded" in v.columns]
        if rows:
            print("\n2. Refund of the current payment, non-declined payments")
            print(pd.DataFrame(rows).round(4).to_string(index=False))

    if a.model and a.config and a.scored and a.scored_data:
        with open(a.model, "rb") as f:
            model = pickle.load(f)
        cfg = json.load(open(a.config))
        cols = cfg.get("numeric_features", []) + cfg.get("categorical_features", [])
        X = pd.read_csv(a.scored_data, low_memory=False)
        s = pd.read_excel(a.scored)
        rng = np.random.default_rng(2026)
        ix = rng.choice(len(s), size=min(a.n, len(s)), replace=False)
        p = model.predict_proba(X.iloc[ix][cols])[:, 1]
        diff = np.abs(p - s["score_final"].to_numpy()[ix])
        print(f"\n3. Rescored {len(ix)} rows: max |difference| = {diff.max():.3g}, "
              f"median = {np.median(diff):.3g}; identical (< 1e-6): {(diff < 1e-6).mean():.0%}")


if __name__ == "__main__":
    main()
