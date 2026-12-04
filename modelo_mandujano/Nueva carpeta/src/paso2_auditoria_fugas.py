"""PASO 2 — Auditoría de fugas de datos (data leakage) y diferencias entre meses.

Imprime:
1. Tasa de TARGET por mes (el pico de julio).
2. ¿El orden de filas o el número de ID_REGISTRO predicen el TARGET? (deberían dar ~0.50)
3. AUC de cada variable sola, mes por mes (una fuga suele dar > 0.9 o saltar en un mes).
4. Target del mes anterior: limpio en junio, contaminado en agosto.
5. ¿Quién toma crédito sigue en la base el mes siguiente?
6. Validación adversarial agosto vs septiembre: qué variables cambian entre meses.
7. Patrón de decimales de MESES_VIG_CREORI_MIN según meses de 30 / 31 días.

Uso:  python src/paso2_auditoria_fugas.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, ID_COL, TARGET_COL, get_feature_columns  # noqa: E402
from src.utils_eval import lag_merge, load_all_frames, split_frames  # noqa: E402


def auc_sym(y: np.ndarray, x: np.ndarray) -> float:
    """AUC simétrico (max(AUC, 1-AUC)) para medir poder predictivo sin importar el signo."""
    a = roc_auc_score(y, x)
    return max(a, 1.0 - a)


def main() -> None:
    allx = load_all_frames()
    tr, te = split_frames(allx)

    print("=== 1. Tasa de TARGET por mes ===")
    print(tr.groupby(DATE_COL)[TARGET_COL].mean().round(4).to_string())

    print("\n=== 2. ¿Orden de fila o número de ID predicen el TARGET? ===")
    tr["_POS"] = tr.groupby(DATE_COL).cumcount()
    tr["_IDN"] = tr[ID_COL].str[2:].astype(int)
    for m, s in tr.groupby(DATE_COL):
        print(f"  {m}: AUC orden={roc_auc_score(s[TARGET_COL], s['_POS']):.4f} | AUC id={roc_auc_score(s[TARGET_COL], s['_IDN']):.4f}")

    print("\n=== 3. AUC univariado por mes (top 10 y las que más cambian) ===")
    feats = [c for c in get_feature_columns(tr) if not c.startswith("_") and str(tr[c].dtype) != "category"]
    rows = []
    for c in feats:
        r = {"variable": c}
        for m, s in tr.groupby(DATE_COL):
            x = s[c].replace([np.inf, -np.inf], np.nan)
            x = x.fillna(x.median() if x.notna().any() else 0.0)
            r[m[5:7]] = auc_sym(s[TARGET_COL].values, x.values) if x.nunique() > 1 else np.nan
        rows.append(r)
    u = pd.DataFrame(rows).set_index("variable")
    u["max"] = u.max(axis=1)
    u["rango"] = u.max(axis=1) - u.min(axis=1)
    print(u.sort_values("max", ascending=False).head(10).round(3).to_string())
    print("  ... las que más cambian entre meses:")
    print(u.sort_values("rango", ascending=False).head(5).round(3).to_string())

    print("\n=== 4. Target del mes anterior ===")
    m1 = lag_merge(allx, [TARGET_COL], 1, "L1_")
    allx["_LAGY"] = m1[f"L1_{TARGET_COL}"].values
    for m in ["2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30"]:
        s = allx[allx[DATE_COL] == m]
        ok = s["_LAGY"].notna()
        msg = f"  {m}: cobertura={ok.mean():.3f}"
        if m != "2025-09-30":
            yy, ly = s.loc[ok, TARGET_COL].astype(int), s.loc[ok, "_LAGY"]
            msg += (f" | AUC(lag_y)={roc_auc_score(yy, ly):.4f}"
                    f" | P(y=1|lag=1)={yy[ly == 1].mean():.3f} P(y=1|lag=0)={yy[ly == 0].mean():.3f}")
        else:
            msg += f" | tasa lag_y=1 (y_Aug) en septiembre={s.loc[ok, '_LAGY'].mean():.3f}"
        print(msg)

    print("\n=== 5. ¿Sigue en la base el mes siguiente? (por TARGET del mes actual) ===")
    nx = lag_merge(tr, [TARGET_COL], -1, "N_")
    tr["_SEEN_NEXT"] = nx["_SEEN"].notna().values
    for m in ["2025-05-31", "2025-06-30", "2025-07-31"]:
        s = tr[tr[DATE_COL] == m]
        print(f"  {m}: sigue si y=1: {s.loc[s[TARGET_COL] == 1, '_SEEN_NEXT'].mean():.3f} | si y=0: {s.loc[s[TARGET_COL] == 0, '_SEEN_NEXT'].mean():.3f}")

    print("\n=== 6. Validación adversarial: agosto vs septiembre ===")
    aug = tr[tr[DATE_COL] == "2025-08-31"]
    adv = pd.concat([aug.assign(_Y=0), te.assign(_Y=1)], ignore_index=True)
    adv_feats = [c for c in get_feature_columns(adv) if not c.startswith("_") and c not in ("ANTIGÜEDAD_SF",)]
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "verbose": -1, "n_jobs": 8}
    oof = np.zeros(len(adv))
    gain = pd.Series(0.0, index=adv_feats)
    for tri, vai in StratifiedKFold(3, shuffle=True, random_state=0).split(adv, adv["_Y"]):
        mdl = lgb.train(params, lgb.Dataset(adv.iloc[tri][adv_feats], adv["_Y"].iloc[tri]), num_boost_round=200)
        oof[vai] = mdl.predict(adv.iloc[vai][adv_feats])
        gain += pd.Series(mdl.feature_importance("gain"), index=adv_feats)
    print(f"  AUC adversarial = {roc_auc_score(adv['_Y'], oof):.4f}  (0.5 = meses indistinguibles)")
    print("  Variables que más distinguen agosto de septiembre (% de ganancia):")
    print((gain / gain.sum() * 100).sort_values(ascending=False).head(8).round(1).to_string())

    print("\n=== 7. Decimales de MESES_VIG_CREORI_MIN por mes (efecto 30 / 31 días) ===")
    frac = (allx["MESES_VIG_CREORI_MIN"] % 1).round(3)
    for m, s in frac.groupby(allx[DATE_COL]):
        print(f"  {m}: {s.value_counts(normalize=True).head(4).round(3).to_dict()}")


if __name__ == "__main__":
    main()
