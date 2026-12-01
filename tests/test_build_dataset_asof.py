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


def test_ventana_de_historial():
    import build_dataset
    import numpy as np
    t = pd.to_datetime(["2026-01-01", "2026-01-20", "2026-02-15", "2026-02-16"], utc=True)
    t_sec = ((t - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds()).to_numpy(float)
    keys = np.array(["a", "a", "a", "a"])
    flag = np.array([1, 1, 0, 0])
    # ventana de 30 dias sobre la fecha del pago
    out = build_dataset.windowed_count(keys, t_sec, flag, t_sec, 30 * 86400.0)
    # pago 2 (20 ene) ve el fraude del 1 ene; pago 3 (15 feb) solo el del 20 ene; pago 4 igual
    assert out.tolist() == [0, 1, 1, 1]
    # fraude sin fecha de reporte: nunca cuenta
    ev = t_sec.copy(); ev[1] = np.nan
    assert build_dataset.windowed_count(keys, t_sec, flag, ev, 30 * 86400.0).tolist() == [0, 1, 0, 0]
    # el acumulado de v1 creceria sin limite; la ventana no
    out2 = build_dataset.windowed_count(keys, t_sec, flag, t_sec, 10 * 86400.0)
    assert out2.tolist() == [0, 0, 0, 0]


def test_fuentes_de_etiqueta():
    import build_dataset
    d = tempfile.mkdtemp()
    df = pd.DataFrame({"fraud_label": [1, 1, 0, 1], "fraud_source": ["fraud_case", "fraud_case", "clean", "chargeback"],
                       "fraud_case_route": ["email", "order", "", ""], "status": ["DECLINED", "SETTLED", "SETTLED", "SETTLED"]})
    t = build_dataset.write_label_sources(df, os.path.join(d, "label_sources.csv"))
    assert int(t["payments"].sum()) == 3
    assert set(t["fraud_case_route"].fillna("")) == {"email", "order", ""}


if __name__ == "__main__":
    test_historial_asof()
    test_ventana_de_historial()
    test_fuentes_de_etiqueta()
    print("3 pruebas OK")
