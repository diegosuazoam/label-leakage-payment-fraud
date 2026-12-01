# Payment status and label leakage in payment fraud detection

Code for the article "Payment status, label leakage, and production performance in payment fraud
detection: a paired evaluation of a deployed XGBoost model against the previous model" (Suazo Amado
and Rodriguez Baca). Version 4; see `CHANGES_v4.md`.

The payment records, trained models, and label sheets are confidential and are not in this
repository. The notebook and the dataset builders point to those local files and will not run from
the repository alone. Every table and figure of the Results can be recomputed from the
supplementary files.

## What can be checked from the supplementary files

```
pip install -r requirements.txt

# 82 published figures, compared with the article
python scripts/verify_article_figures.py --junio scores_june.xlsx --agosto scores_august.xlsx \
    --auditoria audit_results_suazo_v4.xlsx

# analyses by payment status, June holdout overlap, label sensitivity (sheets C1-C8, Figure 1);
# about 5 minutes for 1,000 day-bootstrap replicates; results are seeded and identical to the supplementary workbook
python scripts/stratified_analysis.py --junio scores_june.xlsx --agosto scores_august.xlsx \
    --salida stratified_results.xlsx --figura Figure1_auc_by_status.png

# Figures 2 and 3
python scripts/figure2_paired_daily.py --junio scores_june.xlsx --agosto scores_august.xlsx --salida Figure2_paired_daily.png
python scripts/figure3_score_calibration.py --junio scores_june.xlsx --agosto scores_august.xlsx --salida Figure3_score_calibration.png
```

Open the workbooks from a copy. Saving scores_june.xlsx or scores_august.xlsx in Excel with a
Spanish decimal setting removes the decimal point and turns probabilities such as 0.97 into integers.

## Rebuilding the datasets (requires the confidential files)

`build_dataset.py` reads its options from environment variables. Without options it reproduces
versions 1-3.

| Variable | Effect |
|---|---|
| `HISTORY_ASOF=1` | label history counts only frauds reported before the payment |
| `ASOF_IMPUTE_LAG_DAYS=N` | with as-of history, frauds without a report date are known N days after the payment |
| `HISTORY_WINDOW_DAYS=N` | label history counts only the last N days (not a cumulative sum from the file start) |
| `LABEL_EMAIL_MATCH=0` | a fraud case labels only the payment it names, not every payment of the same email |

Each run writes `label_sources.csv` (labeled payments of the evaluated month by source, match route, and status) and `label_sources_full_history.csv` (the same counts from the start of the data to the end of the month).

## Open points (requires the confidential files)

`scripts/check_open_points.py` tabulates fraud by payment status in training, holdout, and each month, measures the refund of the current payment as a fraud signal among non-declined payments, and rescores the saved model against the stored score column. See the docstring for arguments.

## Tests

```
python tests/test_audit_utils.py
python tests/test_build_dataset_asof.py
```
