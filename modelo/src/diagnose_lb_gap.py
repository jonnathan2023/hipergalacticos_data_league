"""Diagnostico rapido tras recibir 0.723969 en Kaggle Public LB:
1. Compara B1_puro (89 cols) vs B1_plus_10_deltas (99 cols) con los hiperparametros tuneados
   sobre 4M GKF, OOT Jun y Juez Virgen Ago.
2. Verifica KS drift hacia Test (Sep) de las Top 20 variables del modelo enviado.
3. Prueba si recencia (dar mas peso a Ago) o menos arboles mejora OOT sin fuga.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed"
MODELS_DIR = ROOT / "modelo" / "models"

CAT_COLS = ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO", "PEOR_CALIFICACION_RCC_ULT12M"]


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a[~np.isnan(a)])
    b = np.sort(b[~np.isnan(b)])
    if len(a) == 0 or len(b) == 0:
        return 0.0
    g = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, g, side="right") / len(a) - np.searchsorted(b, g, side="right") / len(b))))


def main() -> None:
    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups = json.load(f)
    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(ROOT / "modelo" / "reports" / "phase3_tune_results.json", "r", encoding="utf-8") as f:
        p3_res = json.load(f)

    for c in CAT_COLS:
        train_df[c] = train_df[c].astype("category")
        test_df[c] = test_df[c].astype("category")

    # 1. KS drift hacia Sep de las Top 20 variables de ganancia del modelo enviado
    top20 = [x["feature"] for x in p3_res["step3_final_virgin_audit"]["Tuned_optuna_top1_t13_lr025"]["top20_gain"]]
    print("=== 1. DRIFT KS HACIA TEST (SEP) DE LAS TOP 20 VARIABLES DEL MODELO ===")
    for col in top20:
        if train_df[col].dtype.name == "category":
            continue
        ks_all = ks_stat(train_df[col].to_numpy(dtype=float), test_df[col].to_numpy(dtype=float))
        ks_ago = ks_stat(
            train_df.loc[train_df["FECHA"] == "2025-08-31", col].to_numpy(dtype=float),
            test_df[col].to_numpy(dtype=float),
        )
        print(f"  {col:30s} | KS(Train4M vs Sep)={ks_all:.4f} | KS(Ago vs Sep)={ks_ago:.4f}")

    # 2. Comparar B1_puro (89) vs B1_plus_10_deltas (99) con params tuneados en 4M GKF y OOT
    params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])
    b1_cols = groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"] + groups["block2_cycle"]
    b1_10d_cols = cfg["features"]
    # Tambien probar solo los deltas con mismo signo en EDA (sin los 3 que invirtieron signo)
    stable_deltas = [c for c in groups["block3_panel_deltas"] if c not in ("has_prev_1m", "d1_NROENT_TOT_RCC", "d1_RATIOSALDO_RCC_3M", "d1_NRO_DESEMBOLSOS_ENT")]
    b1_7d_cols = b1_cols + stable_deltas

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits4 = list(sgkf.split(train_df, train_df["TARGET"], groups=train_df["CLIENT_KEY"]))
    eval_months = {"2025-05-31", "2025-06-30", "2025-08-31"}

    print("\n=== 2. B1_puro (89) vs B1_7d (96) vs B1_10d (99) EN 4M GKF (params tuneados) ===")
    for name, cols in [("B1_puro_89", b1_cols), ("B1_7d_stable_96", b1_7d_cols), ("B1_10d_99", b1_10d_cols)]:
        cat_c = [c for c in CAT_COLS if c in cols]
        oof = np.zeros(len(train_df))
        iters = []
        for fi, (tr_i, va_i) in enumerate(splits4):
            tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
            va_cl = va_f["FECHA"].isin(eval_months).to_numpy()
            w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
            p = dict(params)
            p["random_state"] = 42 + fi
            m = lgb.LGBMClassifier(**p, n_estimators=2000)
            m.fit(
                tr_f[cols], tr_f["TARGET"].to_numpy(), sample_weight=w_tr,
                eval_set=[(va_f[cols].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
                categorical_feature=cat_c, callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            oof[va_i] = m.predict_proba(va_f[cols])[:, 1]
            iters.append(int(m.best_iteration_))
        aucs = {dt: round(float(roc_auc_score(train_df.loc[train_df["FECHA"] == dt, "TARGET"], oof[train_df["FECHA"] == dt])), 5) for dt in sorted(train_df["FECHA"].unique())}
        cl_mean = round(float(np.mean([aucs[m] for m in sorted(eval_months)])), 5)
        print(f"  {name:16s} | clean_mean={cl_mean:.5f} | Jun={aucs['2025-06-30']:.5f} | Ago={aucs['2025-08-31']:.5f} | med_iter={int(np.median(iters))}", flush=True)


if __name__ == "__main__":
    main()
