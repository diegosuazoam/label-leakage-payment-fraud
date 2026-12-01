# -*- coding: utf-8 -*-
"""Prueba de humo del notebook v2 con datos sinteticos.

Crea una estructura de carpetas falsa, modelos sklearn con la misma interfaz
(named_steps preprocessor/classifier) y stubs de xgboost/imblearn, y ejecuta
todas las celdas de codigo del notebook. Solo verifica que el flujo corre y
que las tablas nuevas existen; los numeros no significan nada.
"""
import json, os, pickle, sys, types, shutil
import numpy as np
import pandas as pd

NB, ROOT = sys.argv[1], sys.argv[2]
CODE = os.path.dirname(os.path.abspath(NB))
shutil.rmtree(ROOT, ignore_errors=True)
rng = np.random.default_rng(0)

# ---------- stubs de xgboost e imblearn (solo para la prueba)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
xgb = types.ModuleType('xgboost')
class XGBClassifier(GradientBoostingClassifier):
    def __init__(self, **kw): super().__init__(n_estimators=20, max_depth=2, random_state=0)
xgb.XGBClassifier = XGBClassifier
sys.modules['xgboost'] = xgb
imb = types.ModuleType('imblearn'); imbp = types.ModuleType('imblearn.pipeline'); imbo = types.ModuleType('imblearn.over_sampling')
class SMOTE(BaseEstimator, TransformerMixin):
    def __init__(self, random_state=None): self.random_state = random_state
    def fit(self, X, y=None): return self
    def transform(self, X): return X
imbp.Pipeline = Pipeline; imbo.SMOTE = SMOTE
sys.modules.update({'imblearn': imb, 'imblearn.pipeline': imbp, 'imblearn.over_sampling': imbo})

# ---------- variables
LH = ['email_previous_chargebacks', 'email_previous_alerts', 'email_previous_fraud',
      'ip_previous_chargebacks', 'ip_previous_alerts', 'ip_previous_fraud',
      'bin_previous_chargebacks', 'bin_previous_alerts', 'bin_previous_fraud',
      'device_previous_chargebacks', 'device_previous_alerts', 'device_previous_fraud',
      'nationality_previous_fraud', 'prior_chargeback_flag', 'prior_alert_flag']
NUM_F = LH + ['email_refund_rate', 'transaction_month', 'transaction_week', 'amount_zscore', 'amount']
CAT_F = ['nationality', 'status']
NUM_B = ['amount', 'amount_zscore']; CAT_B = ['status']

def frame(n, start, end, with_id=True):
    t = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, n), unit='s', utc=True)
    df = pd.DataFrame({'transaction_datetime': t.astype(str), 'amount': rng.gamma(2, 50, n).round(2),
                       'status': rng.choice(['SETTLED', 'DECLINED', 'AUTHORIZED'], n, p=[.6, .3, .1]),
                       'nationality': rng.choice(['PE', 'CO', 'US'], n),
                       'fraud_label': (rng.random(n) < .03).astype(int)})
    df['amount_zscore'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
    for c in LH: df[c] = rng.poisson(.05, n) + (df['fraud_label'] * rng.poisson(.5, n))
    df['email_refund_rate'] = rng.random(n) * .1
    tt = pd.to_datetime(df['transaction_datetime'], utc=True)
    df['transaction_month'] = tt.dt.month; df['transaction_week'] = tt.dt.isocalendar().week.astype(int)
    if with_id: df['id'] = rng.integers(10**6, 10**7, n).astype(str)
    return df

# ---------- entrenamiento + modelos
os.makedirs(f'{ROOT}/crisp-dm/Phase 4_ Modeling/Model Training/Eda_Dataset', exist_ok=True)
tr = frame(4000, '2026-01-01', '2026-05-30')
tr['order_id'] = np.arange(len(tr)).astype(str)
tr['customeremailaddress'] = rng.choice([f'u{i}@x.com' for i in range(400)], len(tr))
tr['ip_address'] = rng.choice([f'10.0.0.{i}' for i in range(200)], len(tr))
tr['paymentinstrumentfirst6digits'] = rng.choice(['411111', '522222', '433333'], len(tr))
tr['device_id'] = rng.choice([f'd{i}' for i in range(300)], len(tr))
tr['has_chargeback_fraud'] = tr['fraud_label'] * (rng.random(len(tr)) < .5)
tr['has_alert_fraud'] = tr['fraud_label'] * (rng.random(len(tr)) < .5)
tr.loc[:4, 'transaction_datetime'] = 'not a date'           # filas sin fecha valida (B0)
tr.to_csv(f'{ROOT}/crisp-dm/Phase 4_ Modeling/Model Training/Eda_Dataset/prepared_dataset.csv', index=False)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
def fit_model(num, cat, df):
    pre = ColumnTransformer([('num', StandardScaler(), num), ('cat', OneHotEncoder(handle_unknown='ignore'), cat)])
    p = Pipeline([('preprocessor', pre), ('classifier', GradientBoostingClassifier(n_estimators=20, max_depth=2, random_state=0))])
    return p.fit(df[num + cat], df['fraud_label'])
for name, folder, num, cat in [('baseline', 'colabs/Pre-test/Models', NUM_B, CAT_B), ('final', 'colabs/Post-test/model', NUM_F, CAT_F)]:
    os.makedirs(f'{ROOT}/{folder}', exist_ok=True)
    m = fit_model(num, cat, tr)
    fn = 'baseline_model.pkl' if name == 'baseline' else 'final_model.pkl'
    cfn = 'baseline_feature_config.json' if name == 'baseline' else 'final_feature_config.json'
    pickle.dump(m, open(f'{ROOT}/{folder}/{fn}', 'wb'))
    json.dump({'all_features': num + cat, 'numeric_features': num, 'categorical_features': cat}, open(f'{ROOT}/{folder}/{cfn}', 'w'))

# ---------- diarios: junio en dos carpetas (con copias y etiquetas distintas), agosto en una
for p, (a, b) in {'junio': ('2026-06-01', '2026-06-30'), 'agosto': ('2026-08-01', '2026-08-30')}.items():
    fb = f'{ROOT}/colabs/Pre-test/Datasets_harmonized' if p == 'junio' else f'{ROOT}/colabs/Post-test/outputs/Data'
    os.makedirs(fb, exist_ok=True)
    if p == 'junio': os.makedirs(f'{ROOT}/article/data/Data_junio_full', exist_ok=True)
    for d in pd.date_range(a, b):
        df = frame(150, d, d + pd.Timedelta(hours=23))
        df.to_csv(f'{fb}/dataset_{d:%m%d}.csv', index=False)
        if p == 'junio':
            f2 = pd.concat([df, df.iloc[:5]])                        # copias repetidas
            f2.loc[f2.index[:3], 'fraud_label'] = 1 - f2.loc[f2.index[:3], 'fraud_label']   # etiqueta distinta
            f2['amount_zscore'] = f2['amount_zscore'] * 1.1          # variable calculada distinto
            f2.to_csv(f'{ROOT}/article/data/Data_junio_full/dataset_{d:%m%d}.csv', index=False)

# ---------- hojas de etiquetas con fecha de reporte (la mitad sin fecha)
os.makedirs(f'{ROOT}/article/labels', exist_ok=True)
fr = tr[tr['fraud_label'] == 1]
for src, flt in [('chargebacks', 'name_of_mistake'), ('alerts', 'trigger'), ('fraud_cases', None)]:
    t = pd.to_datetime(fr['transaction_datetime'], utc=True, errors='coerce') + pd.to_timedelta(rng.integers(1, 30, len(fr)), unit='D')
    t[rng.random(len(fr)) < .5] = pd.NaT
    out = pd.DataFrame({'order_number': fr['order_id'], 'date': t})
    if flt: out[flt] = 'Fraud (Confirmed)'
    out.to_csv(f'{ROOT}/article/labels/{src}.csv', index=False)

# ---------- ejecutar el notebook
import matplotlib; matplotlib.use('Agg')
nb = json.load(open(NB, encoding='utf-8'))
g = {'__name__': '__main__'}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    s = ''.join(c['source'])
    if s.lstrip().startswith('!pip'): continue
    if 'EDITAR SOLO ESTA CELDA' in s:
        s = s.replace("ROOT = 'C:/Users/Mauricio/Documents/Fraud Risk Monitoring System'", f"ROOT = {ROOT!r}")
        s = s.replace("CODE_DIR = os.path.join(BASE, 'code')", f"CODE_DIR = {CODE!r}")
    exec(compile(s, f'cell{i}', 'exec'), g)
T = g['TABLES']
need = ['A1b_etiquetas_discrepantes', 'A3b_sensibilidad_etiqueta', 'A4b_topk_empates', 'A4c_topk_por_estado',
        'A6_calibracion', 'A7a_junio_misma_variable_en_dos_construcciones', 'A7b_PSI_modelo_final_junio_vs_agosto',
        'B0_particion_entrenamiento_holdout', 'B2_demora_de_etiquetas_dias', 'B3_original_vs_asof',
        'B4_variantes_holdout_y_produccion', 'B5_CV_temporal_vs_aleatoria']
miss = [n for n in need if n not in T or len(T[n]) == 0]
assert not miss, miss
assert 'V2b as-of imputado' in set(T['B4_variantes_holdout_y_produccion']['variante'])
assert 'Brier skill score' in T['A6_calibracion'].columns
assert int(T['A1b_etiquetas_discrepantes'].set_index('periodo').loc['junio', 'discrepantes']) > 0
assert int(T['B0_particion_entrenamiento_holdout']['filas sin fecha válida en el archivo'].iloc[0]) == 5
px = pd.read_excel(f'{ROOT}/article/results/puntajes_junio.xlsx')
assert 'order_id' not in px.columns and px['s_final'].between(0, 1).all()
print('PRUEBA DE HUMO OK:', len(T), 'tablas')
