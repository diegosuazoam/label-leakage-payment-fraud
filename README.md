# Label leakage in payment fraud detection

Paired evaluation of a deployed fraud detector and an audit of label history built from frauds that were not yet reported at the time of the payment.

The payment records, trained models, and label sheets are confidential and are not in this repository. The notebook paths point to those local files and will not run from the repository alone.

## What can be checked from the supplementary files

`scripts/verify_article_figures.py` recomputes the main figures from the score workbooks and the audit workbook. `scripts/figure2_from_scores.py` redraws Figure 2.

```bash
pip install -r requirements.txt
python scripts/verify_article_figures.py --junio scores_june.xlsx --agosto scores_august.xlsx --auditoria audit_results_suazo.xlsx
```

Open the workbooks from a copy. Saving `scores_june.xlsx` or `scores_august.xlsx` in Excel with a Spanish decimal setting removes the decimal point and turns probabilities such as 0.97 into integers.

## Tests

```bash
python tests/test_audit_utils.py
python tests/test_build_dataset_asof.py
```
