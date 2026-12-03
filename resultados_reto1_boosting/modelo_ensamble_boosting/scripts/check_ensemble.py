"""Verifica si el ensamble mejora de forma robusta al mejor modelo individual (solo OOF)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
from auc_report import delong, boot_auc
from ensemble import transform
from sklearn.metrics import roc_auc_score
names = ['catboost', 'hgb_fe_reg', 'lightgbm_tuned', 'xgboost_tuned']
oof = None
for n in names:
    d = pd.read_csv(f'artifacts/preds/oof_{n}.csv').rename(columns={'pred': n})
    oof = d if oof is None else oof.merge(d[['ID_REGISTRO', 'FECHA', n]], on=['ID_REGISTRO', 'FECHA'])
y = oof.TARGET.astype(int).values; g = oof.FECHA.astype(str).values
Z = pd.DataFrame(transform(oof[names].values, g, 'rank'), columns=names)
cands = {'ens4_mean': Z.mean(1).values, 'ens3_boost_mean': Z[['catboost', 'lightgbm_tuned', 'xgboost_tuned']].mean(1).values}
ref = oof['lightgbm_tuned'].values
months = sorted(set(g))
Bref, _ = boot_auc(y, ref, g, 1000, seed=1)
for k, p in cands.items():
    B, _ = boot_auc(y, p, g, 1000, seed=1)  # misma semilla -> mismas muestras (pareado)
    d = B.mean(1) - Bref.mean(1)
    per = [roc_auc_score(y[g == m], p[g == m]) for m in months]
    dl = [delong(y[g == m], p[g == m], ref[g == m])[3] for m in months]
    print(f"{k}: AUC por mes {np.round(per, 4)} media {np.mean(per):.5f} | dif vs lightgbm_tuned "
          f"{np.mean(per) - np.mean([roc_auc_score(y[g == m], ref[g == m]) for m in months]):+.5f} "
          f"IC95 [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}] | DeLong p por mes {np.round(dl, 4)}")
