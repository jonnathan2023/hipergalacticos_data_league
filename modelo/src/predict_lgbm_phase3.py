"""Genera el primer envio verificado a Kaggle usando el LightGBM tuneado en Fase 3:
1. Corre 5-fold StratifiedGroupKFold sobre los 4 meses (May-Ago) para obtener
   predicciones OOF guardadas (utiles en Fase 4) y el mejor n_estimators en 4M.
2. Reentrena 5 semillas sobre el 100% de entrenamiento (May-Ago) con w_jul=0.353
   y n_estimators = round(median_best_iter_4m * 1.1).
3. Predice data/prueba.csv y valida formato 100% contra data/plantilla_envio.csv.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PROC_DIR = ROOT / "modelo" / "processed"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"
SUB_DIR = ROOT / "modelo" / "submissions"

CAT_COLS = [
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
    "PEOR_CALIFICACION_RCC_ULT12M",
]


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a)
    b = np.sort(b)
    grid = np.concatenate([a, b])
    return float(
        np.max(
            np.abs(
                np.searchsorted(a, grid, side="right") / len(a)
                - np.searchsorted(b, grid, side="right") / len(b)
            )
        )
    )


def main() -> None:
    t0 = time.time()
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])
    features = list(cfg["features"])
    cat_cols = [c for c in CAT_COLS if c in features]

    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")
    plantilla = pd.read_csv(DATA_DIR / "plantilla_envio.csv", low_memory=False)

    for c in CAT_COLS:
        train_df[c] = train_df[c].astype("category")
        test_df[c] = test_df[c].astype("category")

    # 1. 5-fold StratifiedGroupKFold en los 4 meses para OOF limpio y arboles optimos en 4M
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df, train_df["TARGET"], groups=train_df["CLIENT_KEY"]))

    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    best_iters: list[int] = []
    eval_months = {"2025-05-31", "2025-06-30", "2025-08-31"}

    print("=== 1. CALCULANDO OOF 4M Y N_ESTIMATORS OPTIMO ===", flush=True)
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        tr_f = train_df.iloc[tr_idx]
        va_f = train_df.iloc[va_idx]
        va_clean = va_f["FECHA"].isin(eval_months).to_numpy()
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        p = dict(params)
        p["random_state"] = 42 + fold_i
        m = lgb.LGBMClassifier(**p, n_estimators=2000)
        m.fit(
            tr_f[features],
            tr_f["TARGET"].to_numpy(),
            sample_weight=w_tr,
            eval_set=[(va_f[features].iloc[va_clean], va_f["TARGET"].to_numpy()[va_clean])],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_preds[va_idx] = m.predict_proba(va_f[features])[:, 1]
        best_iters.append(int(m.best_iteration_))
        print(f"  Fold {fold_i}: best_iter={m.best_iteration_}", flush=True)

    month_aucs = {}
    for dt in sorted(train_df["FECHA"].unique()):
        msk = train_df["FECHA"].values == dt
        month_aucs[dt] = round(float(roc_auc_score(train_df.loc[msk, "TARGET"], oof_preds[msk])), 5)
    clean_mean = round(float(np.mean([month_aucs[m] for m in sorted(eval_months)])), 5)
    med_iter = int(np.median(best_iters))
    refit_trees = max(50, int(round(med_iter * 1.1)))
    print(f"OOF clean_mean_AUC={clean_mean:.5f} | month_aucs={month_aucs} | refit_trees={refit_trees}", flush=True)

    np.save(MODELS_DIR / "oof_lgbm_phase3.npy", oof_preds)

    # 2. Full Refit en 100% de entrenamiento (May-Ago) con 5 semillas
    seeds = [42, 1024, 2026, 777, 999]
    w_full = np.where(train_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
    X_full = train_df[features]
    y_full = train_df["TARGET"].to_numpy()
    X_test = test_df[features]

    test_preds = np.zeros(len(test_df), dtype=np.float64)
    print(f"\n=== 2. ENTRENANDO FULL REFIT 100% (5 semillas, {refit_trees} arboles) ===", flush=True)
    for s in seeds:
        p = dict(params)
        p["random_state"] = s
        m_full = lgb.LGBMClassifier(**p, n_estimators=refit_trees)
        m_full.fit(X_full, y_full, sample_weight=w_full, categorical_feature=cat_cols)
        preds_s = m_full.predict_proba(X_test)[:, 1]
        test_preds += preds_s / len(seeds)
        print(f"  Seed {s}: mean_prob={preds_s.mean():.5f}", flush=True)

    np.save(MODELS_DIR / "test_lgbm_phase3.npy", test_preds)

    # 3. Generar y validar submission contra plantilla_envio.csv
    sub = pd.DataFrame({
        "ID_REGISTRO": test_df["ID_REGISTRO"].values,
        "PROBABILIDAD": np.round(test_preds, 8),
    })

    assert len(sub) == len(plantilla), f"Filas distintas: {len(sub)} vs {len(plantilla)}"
    assert list(sub.columns) == ["ID_REGISTRO", "PROBABILIDAD"]
    assert (sub["ID_REGISTRO"].values == plantilla["ID_REGISTRO"].values).all(), "Orden de ID_REGISTRO no coincide"
    assert not sub["PROBABILIDAD"].isna().any(), "Hay NaNs en PROBABILIDAD"
    assert np.isfinite(sub["PROBABILIDAD"].values).all(), "Hay infinitos en PROBABILIDAD"
    assert (sub["PROBABILIDAD"] > 0.0).all() and (sub["PROBABILIDAD"] < 1.0).all(), "Probabilidades fuera de (0,1)"

    sub_path = SUB_DIR / "sub_lgbm_phase3.csv"
    sub.to_csv(sub_path, index=False, encoding="utf-8")

    # Comparar distribucion Test (Sep) vs OOF Ago (para verificar estabilidad)
    ago_oof = oof_preds[train_df["FECHA"].values == "2025-08-31"]
    ks_sep_ago = ks_statistic(test_preds, ago_oof)

    report = {
        "submission_file": str(sub_path),
        "rows": int(len(sub)),
        "exact_match_plantilla": True,
        "oof_4m_clean_mean_auc": clean_mean,
        "oof_month_aucs": month_aucs,
        "median_best_iter_4m": med_iter,
        "refit_trees_used": refit_trees,
        "seeds": seeds,
        "w_jul": w_jul,
        "test_prob_stats": {
            "min": round(float(sub["PROBABILIDAD"].min()), 6),
            "p10": round(float(sub["PROBABILIDAD"].quantile(0.10)), 6),
            "p50": round(float(sub["PROBABILIDAD"].median()), 6),
            "mean": round(float(sub["PROBABILIDAD"].mean()), 6),
            "p90": round(float(sub["PROBABILIDAD"].quantile(0.90)), 6),
            "max": round(float(sub["PROBABILIDAD"].max()), 6),
            "std": round(float(sub["PROBABILIDAD"].std()), 6),
        },
        "ks_pred_sep_vs_oof_ago": round(ks_sep_ago, 5),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(REPORTS_DIR / "sub_lgbm_phase3_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== 3. VALIDACION DEL ENVIO ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
