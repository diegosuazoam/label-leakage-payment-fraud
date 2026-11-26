# -*- coding: utf-8 -*-
"""Prueba de apply_history_asof (build_dataset.py v2) con datos sinteticos."""
import os
import sys
import tempfile
import types

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.modules.setdefault("user_agents", types.SimpleNamespace(parse=lambda s: None))


def test_historial_asof():
    d = tempfile.mkdtemp()
    os.environ["ASOF_LABELS_DIR"] = d
    pd.DataFrame({"order_number": ["1"], "date": ["2026-01-10"]}).to_csv(os.path.join(d, "chargebacks.csv"), index=False)
    pd.DataFrame({"order_number": ["1"], "date": ["2026-01-15"]}).to_csv(os.path.join(d, "alerts.csv"), index=False)
    pd.DataFrame({"order_number": [], "date": []}).to_csv(os.path.join(d, "fraud_cases.csv"), index=False)
    import importlib
    import build_dataset
    importlib.reload(build_dataset)
    df = pd.DataFrame({
        "transaction_datetime": pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-12", "2026-01-20"], utc=True),
        "order_id": ["1", "2", "3", "4"], "_identity_key": ["a"] * 4, "ip_address": "i",
        "paymentinstrumentfirst6digits": "4", "device_id": "d", "nationality": "PE",
        "has_chargeback_fraud": [1, 0, 0, 0], "has_alert_fraud": [1, 0, 0, 0], "fraud_label": [1, 0, 1, 0]})
    out = build_dataset.apply_history_asof(df)
    # el fraude del 1 de enero se conoce el 10: el pago del 5 no lo ve, el del 12 si
    assert out["email_previous_chargebacks"].tolist() == [0, 0, 1, 1]
    assert out["email_previous_alerts"].tolist() == [0, 0, 0, 1]
    # el fraude de la orden 3 no tiene fecha: nunca se cuenta
    assert out["email_previous_fraud"].tolist() == [0, 0, 1, 1]
    assert out["prior_chargeback_flag"].tolist() == [0, 0, 1, 1]


if __name__ == "__main__":
    test_historial_asof()
    print("1 prueba OK")
