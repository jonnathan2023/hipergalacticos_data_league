"""Genera envios con formato oficial (6 decimales, orden de la plantilla)."""
import sys, json, re
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
from dl_io import load_config, load_modeling_data
from dl_models import final_fit_predict

cfg = load_config('dl_config.json')
plantilla = pd.read_csv(cfg['submission']['sample_path'])

def escribir(ids, prob, path):
    sub = plantilla[['ID_REGISTRO']].merge(pd.DataFrame({'ID_REGISTRO': ids, 'PROBABILIDAD': np.clip(prob, 0, 1)}),
                                           on='ID_REGISTRO', how='left')
    assert sub.PROBABILIDAD.notna().all() and len(sub) == len(plantilla)
    sub.to_csv(path, index=False, float_format='%.6f')
    lines = open(path).read().splitlines()
    assert lines[0] == 'ID_REGISTRO,PROBABILIDAD'
    assert all(re.fullmatch(r'DL\d+,[01]\.\d{6}', l) for l in lines[1:]), 'formato 6 decimales'
    print(f'[OK] {path}: {len(lines) - 1} filas, media={sub.PROBABILIDAD.mean():.4f}')

# 1) Modelo final con todos los meses (ya generado por compare_boosters)
t = pd.read_csv('artifacts/preds/test_hgb_fe_reg.csv')
escribir(t.ID_REGISTRO.values, t.pred.values, 'submission_hgb_fe_reg.csv')

# 2) Variante sin julio: mismos parametros e iteraciones
tr, te, feats, cats = load_modeling_data(cfg)
params = json.load(open('artifacts/boosting/hgb_fe_reg_params.json'))['params']
n_iter = int(pd.read_csv('artifacts/boosting/comparison_fe_reg.csv').iter_final.iloc[0])
m = (tr.FECHA.astype(str) != '2025-07-31').values
p, _ = final_fit_predict('hgb', params, tr.loc[m, feats], tr.loc[m, 'TARGET'].values, te[feats], cats, n_iter)
pd.DataFrame({'ID_REGISTRO': te.ID_REGISTRO.values, 'FECHA': te.FECHA.values, 'pred': p}).to_csv(
    'artifacts/preds_old/test_hgb_fe_reg_sin_julio.csv', index=False)
escribir(te.ID_REGISTRO.values, p, 'submission_hgb_fe_reg_sin_julio.csv')
print('iteraciones', n_iter, '| spearman con/sin julio:',
      round(pd.Series(t.set_index('ID_REGISTRO').pred).corr(pd.Series(p, index=te.ID_REGISTRO.values), method='spearman'), 4))
