"""Post-test: build Phase-3 feature datasets for August (decline is a feature, not a label).

v4 options (environment variables, defaults reproduce v1-v3):
  LABEL_EMAIL_MATCH=0      a fraud case labels only the payment it names (order or primer id),
                           not every payment of the same email.
  HISTORY_WINDOW_DAYS=30   label-history counts use only frauds in the last N days, instead of a
                           cumulative sum from the start of the file (which grows with time by
                           construction). Combined with HISTORY_ASOF=1, the window is applied on
                           the report date.
  The builder always writes label_sources.csv with the number of labeled payments per source and
  per fraud-case match route (order, primer id, email).
"""

from __future__ import annotations

import ast
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from user_agents import parse as ua_parse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "colabs"))
from io_local import (
    ALERT_FRAUD_VALUES,
    CB_FRAUD_VALUES,
    FOLDER_ALERTS,
    FOLDER_CB,
    FOLDER_FRAUD,
    FOLDER_PRIMER,
    FOLDER_TABLEAU,
    POSTTEST_DATASETS,
    clean_key_set,
    col_or_empty,
    load_folder_files,
    require_dir,
    standardize_columns,
)

warnings.filterwarnings("ignore")

LABEL_EMAIL_MATCH = os.environ.get("LABEL_EMAIL_MATCH", "1").strip() != "0"
HISTORY_WINDOW_DAYS = float(os.environ.get("HISTORY_WINDOW_DAYS", "0") or 0)

POSTTEST_START = os.environ.get("POSTTEST_START", "2026-08-01")
POSTTEST_END = os.environ.get("POSTTEST_END", "2026-08-30")

FRAUD_DECLINE_REASONS = (
    "SUSPECTED_FRAUD",
    "LOST_OR_STOLEN_CARD",
    "FRAUDULENT",
    "FRAUD",
    "STOLEN_CARD",
    "LOST_CARD",
)
FRAUD_RESULT_CODES = ("59", "83")
FRAUD_MESSAGES = ("FRAUD",)

META_RENAME = {
    "meta_browser": "browser",
    "meta_deviceid": "device_id",
    "meta_devicetype": "device_type",
    "meta_ipaddress": "ip_address",
    "meta_nationality": "nationality",
    "meta_source": "source",
    "meta_ivu_pseudo_id": "ivu_pseudo_id",
}

DECLINE_FIELDS = [
    "decline_reason",
    "advised_action",
    "payment_method_result_code",
    "payment_method_result_message",
    "transaction_lifecycle_event",
    "transaction_type",
]

FINAL_COLUMNS = [
    "id", "date", "amount", "amountrefunded", "currencycode",
    "metadata", "processor", "status", "amountauthorized", "amountcaptured",
    "statementdescriptor", "paymentinstrumenttype",
    "paymentinstrumentlast4digits", "paymentinstrumentfirst6digits",
    "paymentinstrumentdatacvvavailable", "paymentinstrumentisnetworktokenized",
    "paymentinstrumentcardholdername", "paymentinstrumentnetwork",
    "paymentinstrumentexpirationmonth", "paymentinstrumentexpirationyear",
    "paymentinstrumentbindataprepaidreloadableindicator",
    "paymentinstrumentbindataissuercountrycode",
    "paymentinstrumentbindataaccountfundingtype",
    "paymentinstrumentbindataregionalrestriction",
    "paymentinstrumentbindataproductusagetype",
    "paymentinstrumentbindataaccountnumbertype",
    "paymentinstrumentbindataproductcode", "paymentinstrumentbindataproductname",
    "paymentinstrumentbindatanetwork", "paymentinstrumentbindataissuername",
    "paymentinstrumentthreedsecureauthenticationprotocolversion",
    "paymentinstrumentthreedsecureauthenticationreasoncode",
    "paymentinstrumentthreedsecureauthenticationreasontext",
    "paymentinstrumentthreedsecureauthenticationresponsecode",
    "paymentinstrumentthreedsecureauthenticationchallengeissued",
    "vaultedpaymentinstrument",
    "customeremailaddress", "customerphonenumber",
    "customerbillingaddressfirstname", "customerbillingaddresslastname",
    "customerbillingaddresspostalcode", "customerbillingaddressline1",
    "customerbillingaddressline2", "customerbillingaddresscountrycode",
    "customerbillingaddresscity",
    "declinereasons", "order_id",
    "fraud_label", "fraud_source", "fraud_case_route",
    "has_fraud_case", "has_chargeback_fraud", "has_alert_fraud",
    "browser", "device_id", "device_type", "ip_address",
    "nationality", "source", "ivu_pseudo_id",
    "decline_count", "has_fraud_decline", "worst_decline_reason", "worst_result_code",
    "decline_reason", "advised_action",
    "payment_method_result_code", "payment_method_result_message",
    "transaction_lifecycle_event", "transaction_type",
    "is_fraud_decline", "is_insufficient_funds", "retry_later_flag",
    "browser_family", "operating_system", "is_mobile_browser",
    "transaction_datetime", "transaction_hour", "transaction_weekday",
    "transaction_month", "is_weekend", "night_transaction",
    "year_month", "transaction_week",
    "email_previous_chargebacks", "email_previous_alerts",
    "email_previous_fraud", "email_previous_transactions",
    "email_decline_rate", "email_refund_rate",
    "ip_previous_chargebacks", "ip_previous_alerts",
    "ip_previous_fraud", "ip_previous_transactions",
    "ip_decline_rate", "ip_shared_accounts",
    "bin_previous_chargebacks", "bin_previous_alerts",
    "bin_previous_fraud", "bin_decline_rate", "bin_refund_rate",
    "device_previous_chargebacks", "device_previous_alerts",
    "device_previous_fraud", "device_shared_accounts",
    "transactions_last_1h", "transactions_last_24h", "transactions_last_7d",
    "unique_cards_last_24h", "unique_ips_last_24h", "retries_last_24h",
    "country_mismatch",
    "nationality_previous_fraud", "nationality_decline_rate",
    "amount_zscore", "amount_vs_user_avg", "amount_percentile",
    "has_previous_refunds", "has_previous_declines",
    "prior_chargeback_flag", "prior_alert_flag",
]


def parse_metadata(raw) -> dict:
    if pd.isna(raw) or raw == "":
        return {}
    try:
        return json.loads(raw) if isinstance(raw, str) else (raw if isinstance(raw, dict) else {})
    except (json.JSONDecodeError, TypeError):
        return {}


def parse_decline_list(raw) -> list:
    if pd.isna(raw) or raw == "":
        return []
    if isinstance(raw, list):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        pass
    try:
        return ast.literal_eval(raw)
    except Exception:
        return []


def extract_decline_features(events: list) -> dict:
    if not events:
        return {
            "decline_count": 0,
            "has_fraud_decline": False,
            "worst_decline_reason": None,
            "worst_result_code": None,
        }
    reasons, codes = [], []
    has_fraud = False
    reason_set = set(FRAUD_DECLINE_REASONS)
    code_set = set(FRAUD_RESULT_CODES)
    msg_set = set(FRAUD_MESSAGES)
    for e in events:
        reason = e.get("decline_reason")
        code = e.get("payment_method_result_code")
        message = (e.get("message") or "").upper()
        if reason in reason_set or code in code_set or message in msg_set:
            has_fraud = True
        if reason:
            reasons.append(reason)
        if code:
            codes.append(code)
    worst_reason = next((r for r in reasons if r in reason_set), reasons[0] if reasons else None)
    worst_code = next((c for c in codes if c in code_set), codes[0] if codes else None)
    return {
        "decline_count": len(events),
        "has_fraud_decline": has_fraud,
        "worst_decline_reason": worst_reason,
        "worst_result_code": worst_code,
    }


def parse_first_decline(raw) -> dict:
    if pd.isna(raw) or raw in ("", "[]"):
        return {}
    if isinstance(raw, list):
        events = raw
    else:
        try:
            events = json.loads(raw.replace("'", '"'))
        except Exception:
            try:
                events = ast.literal_eval(raw)
            except Exception:
                return {}
    if not events or not isinstance(events, list):
        return {}
    return events[0] if isinstance(events[0], dict) else {}


def parse_ua(ua_string):
    if pd.isna(ua_string) or ua_string == "":
        return np.nan, np.nan, np.nan
    ua = ua_parse(str(ua_string).title())
    return ua.browser.family, ua.os.family, int(ua.is_mobile)


def compute_shared_accounts(df_input, group_col, identity_col):
    df_s = df_input[[group_col, identity_col, "transaction_datetime"]].copy()
    df_s = df_s.sort_values([group_col, "transaction_datetime"]).reset_index()
    df_s["_rank"] = df_s.groupby([group_col, identity_col]).cumcount()
    df_s["_is_new"] = (df_s["_rank"] == 0).astype(int)
    df_s["_shared"] = df_s.groupby(group_col)["_is_new"].cumsum() - df_s["_is_new"]
    result = pd.Series(0, index=df_input.index, dtype=int)
    result.iloc[df_s["index"].values] = df_s["_shared"].values
    return result


def rolling_count_backward(df_sorted, group_col, window):
    result = pd.Series(0, index=df_sorted.index, dtype=int)
    for _, grp in df_sorted.groupby(group_col):
        ts = pd.to_datetime(grp["transaction_datetime"], utc=True)
        val = grp["_anchor"].astype(float).values
        temp = pd.Series(val, index=ts).sort_index()
        result.loc[grp.index] = temp.rolling(window=window, closed="left").count().fillna(0).astype(int).values
    return result


def rolling_distinct_backward(df_sorted, group_col, value_col, window_hours):
    result = pd.Series(0, index=df_sorted.index, dtype=int)
    window = pd.Timedelta(hours=window_hours)
    for _, grp in df_sorted.groupby(group_col):
        grp = grp.sort_values("transaction_datetime").reset_index()
        times = grp["transaction_datetime"].values
        values = grp[value_col].astype(str).values
        orig_idx = grp["index"].values
        counts = [
            len(set(values[(times < times[i]) & (times >= times[i] - window)]))
            for i in range(len(grp))
        ]
        result.loc[orig_idx] = counts
    return result


def rolling_sum_backward(df_sorted, group_col, value_col, window):
    result = pd.Series(0, index=df_sorted.index, dtype=int)
    for _, grp in df_sorted.groupby(group_col):
        ts = pd.to_datetime(grp["transaction_datetime"], utc=True)
        val = grp[value_col].astype(float).values
        temp = pd.Series(val, index=ts).sort_index()
        result.loc[grp.index] = temp.rolling(window=window, closed="left").sum().fillna(0).astype(int).values
    return result


def assign_fraud_label(row) -> tuple:
    if row["has_fraud_case"] == 1:
        return 1, "fraud_case"
    if row["has_chargeback_fraud"] == 1:
        return 1, "chargeback"
    if row["has_alert_fraud"] == 1:
        return 1, "cb_alert"
    return 0, "clean"


# ----------------------------------------------------------------------------- v2: historial as-of
# HISTORY_ASOF=1 recalcula las variables de historial de etiquetas contando solo los fraudes
# cuya fecha de reporte es ANTERIOR al pago (sin fuga). Las fechas salen de las hojas que
# exporta export_label_sheets.py (order_number, date). Un fraude sin fecha no cuenta como conocido,
# salvo que ASOF_IMPUTE_LAG_DAYS indique una demora a imputar (sensibilidad).
HISTORY_ASOF = os.environ.get("HISTORY_ASOF", "0") == "1"
ASOF_LABELS_DIR = Path(os.environ.get("ASOF_LABELS_DIR", str(Path(__file__).resolve().parents[2] / "article" / "labels")))
ASOF_IMPUTE_LAG_DAYS = os.environ.get("ASOF_IMPUTE_LAG_DAYS", "").strip()


def _asof_count(keys, t_sec, flag, known_sec):
    out = np.zeros(len(keys))
    # un fraude no puede conocerse antes de su propio pago (protege contra fechas mal cargadas)
    known_sec = np.where(np.isnan(known_sec), np.nan, np.maximum(known_sec, t_sec))
    ev = pd.DataFrame({"k": keys, "kn": known_sec})[(flag == 1) & ~np.isnan(known_sec)]
    if ev.empty:
        return out
    known_by_key = {k: np.sort(g["kn"].to_numpy()) for k, g in ev.groupby("k")}
    idx_by_key = pd.Series(keys).groupby(keys).indices
    for k, arr in known_by_key.items():
        ix = idx_by_key.get(k)
        if ix is not None:
            out[ix] = np.searchsorted(arr, t_sec[ix], side="left")
    return out


def _report_dates(order_str):
    """Fecha minima de reporte por orden, por fuente (chargeback, alert, fraud_case)."""
    out = {}
    for src, fname in (("chargeback", "chargebacks.csv"), ("alert", "alerts.csv"), ("fraud_case", "fraud_cases.csv")):
        path = ASOF_LABELS_DIR / fname
        if not path.exists():
            print(f"  as-of: no existe {path}; la fuente {src} queda sin fechas")
            out[src] = pd.Series(pd.NaT, index=order_str.index, dtype="datetime64[ns, UTC]")
            continue
        t = pd.read_csv(path, low_memory=False, dtype={"order_number": str})
        t["order_number"] = t["order_number"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        t["date"] = pd.to_datetime(t["date"], utc=True, errors="coerce")
        first = t.dropna(subset=["date"]).groupby("order_number")["date"].min()
        mapped = pd.Series(pd.NaT, index=order_str.index, dtype="datetime64[ns, UTC]")
        hit = order_str.isin(first.index)
        if hit.any():
            mapped[hit] = order_str[hit].map(first.to_dict()).astype("datetime64[ns, UTC]")
        out[src] = mapped
    return out


def apply_history_asof(df):
    t = pd.to_datetime(df["transaction_datetime"], utc=True)
    t_sec = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(float)
    order_str = df["order_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    rd = _report_dates(order_str)
    known = {"has_chargeback_fraud": rd["chargeback"], "has_alert_fraud": rd["alert"],
             "fraud_label": pd.concat([rd["chargeback"], rd["alert"], rd["fraud_case"]], axis=1).min(axis=1)}
    if ASOF_IMPUTE_LAG_DAYS:
        lag = pd.Timedelta(days=float(ASOF_IMPUTE_LAG_DAYS))
        for flag, kn in known.items():
            miss = (df[flag] == 1) & kn.isna()
            known[flag] = kn.where(~miss, t + lag)
            print(f"  as-of: {int(miss.sum()):,} {flag} sin fecha imputados a +{ASOF_IMPUTE_LAG_DAYS} dias")
    ksec = {f: ((k - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).to_numpy(float) for f, k in known.items()}
    groups = {"email": "_identity_key", "ip": "ip_address", "bin": "paymentinstrumentfirst6digits", "device": "device_id"}
    for prefix, col in groups.items():
        if col not in df.columns:
            continue
        keys = df[col].astype(str).to_numpy()
        for suffix, flag in (("chargebacks", "has_chargeback_fraud"), ("alerts", "has_alert_fraud"), ("fraud", "fraud_label")):
            df[f"{prefix}_previous_{suffix}"] = _asof_count(keys, t_sec, df[flag].to_numpy(), ksec[flag]).astype(int)
    if "nationality" in df.columns:
        df["nationality_previous_fraud"] = _asof_count(df["nationality"].astype(str).to_numpy(), t_sec,
                                                       df["fraud_label"].to_numpy(), ksec["fraud_label"]).astype(int)
    df["prior_chargeback_flag"] = (df["email_previous_chargebacks"] > 0).astype(int)
    df["prior_alert_flag"] = (df["email_previous_alerts"] > 0).astype(int)
    print("  as-of: historial de etiquetas recalculado solo con fraudes ya reportados")
    return df


def windowed_count(keys, t_sec, flag, event_sec, window_sec):
    """Per payment: events of the same key with flag=1 and event time in [t - window, t).

    event_sec is the payment time (plain history) or the report time (as-of history). An event
    with NaN time never counts. The payment's own event is excluded because the interval is open
    at t (as in the cumulative version, which uses shift(1)).
    """
    keys = pd.Series(keys).astype(str).to_numpy()
    flag = np.asarray(flag)
    ev_ok = (flag == 1) & ~np.isnan(event_sec)
    out = np.zeros(len(keys))
    if not ev_ok.any():
        return out
    ev = pd.DataFrame({"k": keys[ev_ok], "e": event_sec[ev_ok]})
    by_key = {k: np.sort(g["e"].to_numpy()) for k, g in ev.groupby("k")}
    idx_by_key = pd.Series(keys).groupby(keys).indices
    for k, arr in by_key.items():
        ix = idx_by_key.get(k)
        if ix is None:
            continue
        t = t_sec[ix]
        out[ix] = np.searchsorted(arr, t, side="left") - np.searchsorted(arr, t - window_sec, side="left")
    return out


def apply_history_window(df, days, asof=False):
    """v4: label-history counts over a trailing window of `days` (stationary by construction)."""
    t = pd.to_datetime(df["transaction_datetime"], utc=True)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    t_sec = (t - epoch).dt.total_seconds().to_numpy(float)
    if asof:
        order_str = df["order_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        rd = _report_dates(order_str)
        known = {"has_chargeback_fraud": rd["chargeback"], "has_alert_fraud": rd["alert"],
                 "fraud_label": pd.concat([rd["chargeback"], rd["alert"], rd["fraud_case"]], axis=1).min(axis=1)}
        ev = {f: np.maximum((k - epoch).dt.total_seconds().to_numpy(float), t_sec) for f, k in known.items()}
    else:
        ev = {f: t_sec for f in ("has_chargeback_fraud", "has_alert_fraud", "fraud_label")}
    w = float(days) * 86400.0
    groups = {"email": "_identity_key", "ip": "ip_address", "bin": "paymentinstrumentfirst6digits", "device": "device_id"}
    for prefix, col in groups.items():
        if col not in df.columns:
            continue
        keys = df[col].astype(str).to_numpy()
        for suffix, flag in (("chargebacks", "has_chargeback_fraud"), ("alerts", "has_alert_fraud"), ("fraud", "fraud_label")):
            df[f"{prefix}_previous_{suffix}"] = windowed_count(keys, t_sec, df[flag].to_numpy(), ev[flag], w).astype(int)
    if "nationality" in df.columns:
        df["nationality_previous_fraud"] = windowed_count(df["nationality"].astype(str).to_numpy(), t_sec,
                                                          df["fraud_label"].to_numpy(), ev["fraud_label"], w).astype(int)
    df["prior_chargeback_flag"] = (df["email_previous_chargebacks"] > 0).astype(int)
    df["prior_alert_flag"] = (df["email_previous_alerts"] > 0).astype(int)
    print(f"  v4: label history recomputed over a {days:g}-day window" + (" (as-of)" if asof else ""))
    return df


def write_label_sources(df, path):
    """v4: labeled payments by source and by fraud-case match route, with payment status."""
    cols = [c for c in ("fraud_source", "fraud_case_route", "status") if c in df.columns]
    if "fraud_label" not in df.columns or not cols:
        return None
    t = (df[df["fraud_label"] == 1].groupby(cols, dropna=False).size().rename("payments").reset_index())
    t.to_csv(path, index=False)
    print(f"Wrote {Path(path).name}")
    return t


def main() -> None:
    require_dir(FOLDER_PRIMER, "Primer Data")
    require_dir(FOLDER_TABLEAU, "Tableau Data")
    require_dir(FOLDER_FRAUD, "Fraud Cases")
    require_dir(FOLDER_CB, "CB")
    require_dir(FOLDER_ALERTS, "CB Alerts")
    POSTTEST_DATASETS.mkdir(parents=True, exist_ok=True)

    print("Loading local files...", flush=True)
    df_tableau = load_folder_files(FOLDER_TABLEAU, "Tableau Data")
    df_primer = load_folder_files(FOLDER_PRIMER, "Primer Data")
    df_fraud_cases = load_folder_files(FOLDER_FRAUD, "Fraud Cases")
    df_cb = load_folder_files(FOLDER_CB, "CB")
    df_alerts = load_folder_files(FOLDER_ALERTS, "CB Alerts")

    df_primer, df_tableau, df_fraud_cases, df_cb, df_alerts = [
        standardize_columns(df)
        for df in [df_primer, df_tableau, df_fraud_cases, df_cb, df_alerts]
    ]

    if "customeremailaddress" not in df_primer.columns:
        for alt in ("email", "customer_email", "emailaddress"):
            if alt in df_primer.columns:
                df_primer["customeremailaddress"] = df_primer[alt]
                break

    df_tableau = df_tableau[
        ~df_tableau["payment_id"].astype(str).str.lower().isin(["grand total", "total"])
    ].copy()
    if "transaction_type" in df_tableau.columns:
        df_tableau = df_tableau[df_tableau["transaction_type"].str.lower() == "initial"].copy()

    df_primer = df_primer.merge(
        df_tableau[["payment_source_id", "order_id"]],
        left_on="id",
        right_on="payment_source_id",
        how="left",
    )
    df_primer.drop(columns=["payment_source_id"], inplace=True, errors="ignore")
    print(f"order_id match: {df_primer['order_id'].notna().mean() * 100:.1f}%")

    metadata_df = pd.json_normalize(df_primer["metadata"].apply(parse_metadata))
    metadata_df.columns = (
        metadata_df.columns.str.strip().str.lower().str.replace(r"[\s.]+", "_", regex=True).map(lambda c: f"meta_{c}")
    )
    metadata_df = metadata_df.dropna(axis=1, how="all")
    df_primer = pd.concat([df_primer, metadata_df], axis=1)

    df_primer["_decline_list"] = df_primer["declinereasons"].apply(parse_decline_list)
    decline_df = pd.DataFrame(
        df_primer["_decline_list"].apply(extract_decline_features).tolist(),
        index=df_primer.index,
    )
    df_primer = pd.concat([df_primer, decline_df], axis=1)
    df_primer.drop(columns=["_decline_list"], inplace=True)

    fraud_cases_orders = clean_key_set(col_or_empty(df_fraud_cases, "order_number"))
    fraud_cases_primer = clean_key_set(col_or_empty(df_fraud_cases, "primer_id"))
    fraud_cases_emails = clean_key_set(col_or_empty(df_fraud_cases, "email"), lowercase=True)
    df_cb_fraud = (
        df_cb[df_cb["name_of_mistake"].isin(CB_FRAUD_VALUES)].copy()
        if "name_of_mistake" in df_cb.columns
        else df_cb.head(0)
    )
    df_alerts_fraud = (
        df_alerts[df_alerts["trigger"].isin(ALERT_FRAUD_VALUES)].copy()
        if "trigger" in df_alerts.columns
        else df_alerts.head(0)
    )
    cb_fraud_orders = clean_key_set(col_or_empty(df_cb_fraud, "order_number"))
    alert_fraud_orders = clean_key_set(col_or_empty(df_alerts_fraud, "order_number"))

    print(f"Fraud Cases order/primer/email: {len(fraud_cases_orders):,} / {len(fraud_cases_primer):,} / {len(fraud_cases_emails):,}")
    print(f"CB / alert fraud orders: {len(cb_fraud_orders):,} / {len(alert_fraud_orders):,}")

    order_id_str = df_primer["order_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    primer_id_str = df_primer["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    email_col = "customeremailaddress" if "customeremailaddress" in df_primer.columns else None
    if email_col:
        email_str = df_primer[email_col].astype(str).str.strip().str.lower()
        email_hit = email_str.isin(fraud_cases_emails)
    else:
        email_hit = pd.Series(False, index=df_primer.index)

    order_hit = order_id_str.isin(fraud_cases_orders)
    primer_hit = primer_id_str.isin(fraud_cases_primer)
    if not LABEL_EMAIL_MATCH:
        email_hit = pd.Series(False, index=df_primer.index)
        print("v4: LABEL_EMAIL_MATCH=0 -> fraud cases match only by order or primer id")
    fraud_case_hit = order_hit | ((~order_hit) & primer_hit) | ((~order_hit) & (~primer_hit) & email_hit)
    df_primer["fraud_case_route"] = np.select(
        [order_hit, (~order_hit) & primer_hit, (~order_hit) & (~primer_hit) & email_hit],
        ["order", "primer_id", "email"], default="")

    df_primer["has_fraud_case"] = fraud_case_hit.astype(int)
    df_primer["has_chargeback_fraud"] = order_id_str.isin(cb_fraud_orders).astype(int)
    df_primer["has_alert_fraud"] = order_id_str.isin(alert_fraud_orders).astype(int)

    result = df_primer.apply(assign_fraud_label, axis=1, result_type="expand")
    df_primer[["fraud_label", "fraud_source"]] = result
    print(df_primer["fraud_source"].value_counts().to_string())

    df = df_primer.rename(columns={k: v for k, v in META_RENAME.items() if k in df_primer.columns}).copy()
    df.drop(columns=["orderid"], inplace=True, errors="ignore")
    df["transaction_datetime"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.sort_values("transaction_datetime").reset_index(drop=True)
    end = pd.Timestamp(POSTTEST_END, tz="UTC") + pd.Timedelta(days=1)
    df = df[df["transaction_datetime"] < end].copy()
    history_start = os.environ.get("POSTTEST_HISTORY_START", "").strip()
    if history_start:
        hist_ts = pd.Timestamp(history_start, tz="UTC")
        df = df[df["transaction_datetime"] >= hist_ts].copy()
        print(f"History window {history_start} -> {POSTTEST_END}: {len(df):,} rows")
    df = df.reset_index(drop=True)

    decline_parsed = df["declinereasons"].apply(parse_first_decline)
    for field_name in DECLINE_FIELDS:
        df[field_name] = decline_parsed.apply(lambda d, k=field_name: d.get(k, np.nan))

    reason_set = set(FRAUD_DECLINE_REASONS)
    df["is_fraud_decline"] = df["decline_reason"].isin(reason_set).astype("Int8")
    df["is_insufficient_funds"] = (df["decline_reason"] == "INSUFFICIENT_FUNDS").astype("Int8")
    df["retry_later_flag"] = (df["advised_action"] == "RETRY_LATER").astype("Int8")
    mask_no_decline = df["decline_reason"].isna()
    for col in ["is_fraud_decline", "is_insufficient_funds", "retry_later_flag"]:
        df.loc[mask_no_decline, col] = np.nan

    ua_results = df["browser"].apply(parse_ua) if "browser" in df.columns else None
    if ua_results is not None:
        df["browser_family"] = ua_results.apply(lambda x: x[0])
        df["operating_system"] = ua_results.apply(lambda x: x[1])
        df["is_mobile_browser"] = ua_results.apply(lambda x: x[2])
    else:
        df["browser_family"] = np.nan
        df["operating_system"] = np.nan
        df["is_mobile_browser"] = np.nan

    dt = df["transaction_datetime"].dt
    df["transaction_hour"] = dt.hour
    df["transaction_weekday"] = dt.day_name()
    df["transaction_month"] = dt.month
    df["is_weekend"] = dt.dayofweek.isin([5, 6]).astype(int)
    df["night_transaction"] = dt.hour.between(0, 5).astype(int)
    df["year_month"] = dt.to_period("M").astype(str)
    df["transaction_week"] = dt.isocalendar().week.astype(int)

    df["_identity_key"] = df["customeremailaddress"].str.lower().str.strip() if "customeremailaddress" in df.columns else ""
    mask_no_email = df["_identity_key"].isna() | (df["_identity_key"] == "")
    if "device_id" in df.columns:
        df.loc[mask_no_email, "_identity_key"] = df.loc[mask_no_email, "device_id"].astype(str)
    df["_is_declined"] = (df["status"] == "DECLINED").astype(int)
    df["_has_refund"] = (df["amountrefunded"].fillna(0) > 0).astype(int)

    print("Historical entity features...", flush=True)
    df["email_previous_chargebacks"] = (
        df.groupby("_identity_key")["has_chargeback_fraud"].transform(lambda s: s.expanding().sum().shift(1)).fillna(0).astype(int)
    )
    df["email_previous_alerts"] = (
        df.groupby("_identity_key")["has_alert_fraud"].transform(lambda s: s.expanding().sum().shift(1)).fillna(0).astype(int)
    )
    df["email_previous_fraud"] = (
        df.groupby("_identity_key")["fraud_label"].transform(lambda s: s.expanding().sum().shift(1)).fillna(0).astype(int)
    )
    df["email_previous_transactions"] = df.groupby("_identity_key").cumcount()
    df["email_decline_rate"] = (
        df.groupby("_identity_key")["_is_declined"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)
    )
    df["email_refund_rate"] = (
        df.groupby("_identity_key")["_has_refund"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)
    )

    for prefix, group_col, extra in [
        ("ip", "ip_address", True),
        ("bin", "paymentinstrumentfirst6digits", False),
        ("device", "device_id", False),
    ]:
        if group_col not in df.columns:
            continue
        df[f"{prefix}_previous_chargebacks"] = (
            df.groupby(group_col)["has_chargeback_fraud"].transform(lambda s: s.expanding().sum().shift(1)).fillna(0).astype(int)
        )
        df[f"{prefix}_previous_alerts"] = (
            df.groupby(group_col)["has_alert_fraud"].transform(lambda s: s.expanding().sum().shift(1)).fillna(0).astype(int)
        )
        df[f"{prefix}_previous_fraud"] = (
            df.groupby(group_col)["fraud_label"].transform(lambda s: s.expanding().sum().shift(1)).fillna(0).astype(int)
        )
        if prefix == "ip":
            df["ip_previous_transactions"] = df.groupby(group_col).cumcount()
            df["ip_decline_rate"] = df.groupby(group_col)["_is_declined"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)
        if prefix == "bin":
            df["bin_decline_rate"] = df.groupby(group_col)["_is_declined"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)
            df["bin_refund_rate"] = df.groupby(group_col)["_has_refund"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)

    print("Shared accounts...")
    if "ip_address" in df.columns:
        df["ip_shared_accounts"] = compute_shared_accounts(df, "ip_address", "_identity_key")
    if "device_id" in df.columns:
        df["device_shared_accounts"] = compute_shared_accounts(df, "device_id", "_identity_key")

    print("Velocity features (slow)...", flush=True)
    df = df.sort_values("transaction_datetime").reset_index(drop=True)
    df["_anchor"] = df["amount"].fillna(0)
    print("  rolling 1h...", flush=True)
    df["transactions_last_1h"] = rolling_count_backward(df, "_identity_key", "1h")
    print("  rolling 24h...", flush=True)
    df["transactions_last_24h"] = rolling_count_backward(df, "_identity_key", "24h")
    print("  rolling 7d...", flush=True)
    df["transactions_last_7d"] = rolling_count_backward(df, "_identity_key", "7D")
    df["_last4"] = df["paymentinstrumentlast4digits"].astype(str) if "paymentinstrumentlast4digits" in df.columns else ""
    df["_ip_str"] = df["ip_address"].astype(str) if "ip_address" in df.columns else ""
    if os.environ.get("POSTTEST_SKIP_DISTINCT") == "1":
        print("Skipping unique_cards/ips rolling (O(n^2)); using 0 for overlay only.", flush=True)
        df["unique_cards_last_24h"] = 0
        df["unique_ips_last_24h"] = 0
    else:
        df["unique_cards_last_24h"] = rolling_distinct_backward(df, "_identity_key", "_last4", 24)
        df["unique_ips_last_24h"] = rolling_distinct_backward(df, "_identity_key", "_ip_str", 24)
    df["retries_last_24h"] = rolling_sum_backward(df, "_identity_key", "_is_declined", "24h")

    df["country_mismatch"] = (
        df["customerbillingaddresscountrycode"].str.upper().str.strip()
        != df["paymentinstrumentbindataissuercountrycode"].str.upper().str.strip()
    ).astype("Int8") if "customerbillingaddresscountrycode" in df.columns else 0
    df["nationality_previous_fraud"] = (
        df.groupby("nationality")["fraud_label"].transform(lambda s: s.shift(1).expanding().sum()).fillna(0).astype(int)
        if "nationality" in df.columns
        else 0
    )
    df["nationality_decline_rate"] = (
        df.groupby("nationality")["_is_declined"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)
        if "nationality" in df.columns
        else 0
    )

    amt = df["amount"].fillna(0)
    # NOTA v2: amount_zscore y amount_percentile usan media, desviacion y rango de TODA la ventana,
    # incluidos pagos posteriores. Se dejan igual para reproducir el modelo desplegado; en un
    # reentrenamiento deben calcularse solo con datos anteriores (expanding) o con los del entrenamiento.
    df["amount_zscore"] = (amt - amt.mean()) / amt.std()
    df["_user_avg_amount"] = df.groupby("_identity_key")["amount"].transform(lambda s: s.shift(1).expanding().mean())
    df["amount_vs_user_avg"] = (amt / df["_user_avg_amount"].replace(0, np.nan)).fillna(1.0)
    df["amount_percentile"] = amt.rank(pct=True)
    df["has_previous_refunds"] = (
        df.groupby("_identity_key")["_has_refund"].transform(lambda s: s.shift(1).expanding().max()).fillna(0).astype(int)
    )
    df["has_previous_declines"] = (
        df.groupby("_identity_key")["_is_declined"].transform(lambda s: s.shift(1).expanding().max()).fillna(0).astype(int)
    )
    df["prior_chargeback_flag"] = (
        df.groupby("_identity_key")["has_chargeback_fraud"].transform(lambda s: s.expanding().max().shift(1)).fillna(0).astype(int)
    )
    df["prior_alert_flag"] = (
        df.groupby("_identity_key")["has_alert_fraud"].transform(lambda s: s.expanding().max().shift(1)).fillna(0).astype(int)
    )

    if HISTORY_ASOF:
        df = apply_history_asof(df)
    if HISTORY_WINDOW_DAYS > 0:
        df = apply_history_window(df, HISTORY_WINDOW_DAYS, asof=HISTORY_ASOF)

    # v4.1: the frame here still holds every row from the history start, so these counts cover
    # the whole history window. The month counts are written below, after the month filter.
    write_label_sources(df, POSTTEST_DATASETS / "label_sources_full_history.csv")

    missing_cols = [c for c in FINAL_COLUMNS if c not in df.columns]
    for c in missing_cols:
        df[c] = np.nan
    df_final = df[FINAL_COLUMNS].copy()

    if os.environ.get("POSTTEST_SKIP_FULL") != "1":
        full_path = POSTTEST_DATASETS / "prepared_dataset_posttest.csv"
        df_final.to_csv(full_path, index=False)
        print(f"Wrote {full_path.name} ({len(df_final):,} rows)")
    else:
        probe_path = POSTTEST_DATASETS / "prepared_dataset_july_probe.csv"
        df_final.to_csv(probe_path, index=False)
        print(f"Wrote {probe_path.name} ({len(df_final):,} rows) [probe; August full dump skipped]")

    start = pd.Timestamp(POSTTEST_START, tz="UTC")
    end = pd.Timestamp(POSTTEST_END, tz="UTC") + pd.Timedelta(days=1)
    ts = pd.to_datetime(df_final["transaction_datetime"], utc=True, errors="coerce")
    post = df_final[(ts >= start) & (ts < end)].copy()
    print(f"Post-test window rows: {len(post):,}")
    write_label_sources(post, POSTTEST_DATASETS / "label_sources.csv")

    saved = []
    for day in pd.date_range(POSTTEST_START, POSTTEST_END, freq="D", tz="UTC"):
        nxt = day + pd.Timedelta(days=1)
        day_ts = pd.to_datetime(post["transaction_datetime"], utc=True, errors="coerce")
        chunk = post[(day_ts >= day) & (day_ts < nxt)].copy()
        date_str = day.strftime("%m%d")
        if chunk.empty:
            print(f"SKIP {day.date()} (0 rows)")
            continue
        out_path = POSTTEST_DATASETS / f"dataset_{date_str}.csv"
        chunk.to_csv(out_path, index=False)
        n_fraud = int(chunk["fraud_label"].sum())
        print(f"{day.date()}  n={len(chunk):,}  fraud={n_fraud:,}  -> {out_path.name}")
        saved.append(date_str)

    print(f"\nDone: {len(saved)} days in {POSTTEST_DATASETS}")
    print(f"Finished {datetime.now().strftime('%Y-%m-%d %H:%M')}")


if __name__ == "__main__":
    main()
