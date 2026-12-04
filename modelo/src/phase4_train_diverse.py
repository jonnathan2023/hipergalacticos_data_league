"""Fase 4: Entrenamiento de modelos diversos sobre exactamente los mismos 5 folds
de StratifiedGroupKFold (CLIENT_KEY) que LightGBM Fase 3.

Modelos:
1. lgb_et: LightGBM con extra_trees=True (cortes aleatorios, menor varianza)
2. xgb: XGBoost hist regularizado con soporte nativo de categoricas
3. spline_logit: Regresion Logistica con Quantile + Splines (modelo no-arbol, 100% fit por fold)
4. catboost: CatBoost (arboles simetricos + combinaciones categoricas)

Cada modelo guarda oof_<name>.npy y test_<name>.npy al terminar.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")


ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = [
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
    "PEOR_CALIFICACION_RCC_ULT12M",
]
CLEAN_MONTHS = ["2025-05-31", "2025-06-30", "2025-08-31"]
CLEAN_MONTHS_SET = set(CLEAN_MONTHS)


def eval_month_summary(df: pd.DataFrame, preds: np.ndarray) -> dict[str, object]:
    aucs = {}
    for dt in sorted(df["FECHA"].unique()):
        m = df["FECHA"].values == dt
        aucs[dt] = round(float(roc_auc_score(df.loc[m, "TARGET"], preds[m])), 5)
    clean_mean = round(float(np.mean([aucs[m] for m in CLEAN_MONTHS])), 5)
    return {"clean_mean": clean_mean, "month_aucs": aucs}


def train_lgb_et(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    w_jul: float,
) -> dict[str, object]:
    t0 = time.time()
    print("\n=== [1/4] LIGHTGBM EXTRA-TREES ===", flush=True)
    cat_cols = [c for c in CAT_COLS if c in features]
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "extra_trees": True,
        "learning_rate": 0.025,
        "num_leaves": 45,
        "max_depth": 7,
        "min_child_samples": 260,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 2.0,
        "reg_lambda": 25.0,
        "min_split_gain": 0.25,
        "n_jobs": -1,
        "verbose": -1,
    }

    oof = np.zeros(len(train_df), dtype=np.float64)
    best_iters: list[int] = []
    for fi, (tr_i, va_i) in enumerate(splits):
        tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
        va_cl = va_f["FECHA"].isin(CLEAN_MONTHS_SET).to_numpy()
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        p = dict(params)
        p["random_state"] = 100 + fi
        m = lgb.LGBMClassifier(**p, n_estimators=2200)
        m.fit(
            tr_f[features],
            tr_f["TARGET"].to_numpy(),
            sample_weight=w_tr,
            eval_set=[(va_f[features].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof[va_i] = m.predict_proba(va_f[features])[:, 1]
        best_iters.append(int(m.best_iteration_))
        print(f"  Fold {fi}: best_iter={m.best_iteration_}", flush=True)

    refit_trees = max(80, int(round(np.median(best_iters) * 1.1)))
    w_full = np.where(train_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float64)
    seeds = [42, 1024, 2026]
    for s in seeds:
        p = dict(params)
        p["random_state"] = s
        mf = lgb.LGBMClassifier(**p, n_estimators=refit_trees)
        mf.fit(train_df[features], train_df["TARGET"].to_numpy(), sample_weight=w_full, categorical_feature=cat_cols)
        test_preds += mf.predict_proba(test_df[features])[:, 1] / len(seeds)

    np.save(MODELS_DIR / "oof_lgb_et.npy", oof)
    np.save(MODELS_DIR / "test_lgb_et.npy", test_preds)
    res = {"model": "lgb_et", "refit_trees": refit_trees, "seconds": round(time.time() - t0, 1), **eval_month_summary(train_df, oof)}
    print(f"  -> lgb_et clean_mean={res['clean_mean']:.5f} (Jun={res['month_aucs']['2025-06-30']:.5f}, Ago={res['month_aucs']['2025-08-31']:.5f}) | {res['seconds']}s", flush=True)
    return res


def train_xgb(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    w_jul: float,
) -> dict[str, object]:
    t0 = time.time()
    print("\n=== [2/4] XGBOOST HIST ===", flush=True)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "enable_categorical": True,
        "max_cat_to_onehot": 8,
        "learning_rate": 0.03,
        "max_depth": 5,
        "min_child_weight": 120,
        "subsample": 0.75,
        "colsample_bytree": 0.65,
        "reg_alpha": 2.0,
        "reg_lambda": 20.0,
        "max_bin": 256,
        "n_jobs": -1,
    }

    oof = np.zeros(len(train_df), dtype=np.float64)
    best_iters: list[int] = []
    for fi, (tr_i, va_i) in enumerate(splits):
        tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
        va_cl = va_f["FECHA"].isin(CLEAN_MONTHS_SET).to_numpy()
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        m = xgb.XGBClassifier(**params, n_estimators=2000, early_stopping_rounds=60, random_state=200 + fi)
        m.fit(
            tr_f[features],
            tr_f["TARGET"].to_numpy(),
            sample_weight=w_tr,
            eval_set=[(va_f[features].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
            verbose=False,
        )
        oof[va_i] = m.predict_proba(va_f[features])[:, 1]
        best_iters.append(int(m.best_iteration))
        print(f"  Fold {fi}: best_iter={m.best_iteration}", flush=True)

    refit_trees = max(80, int(round(np.median(best_iters) * 1.1)))
    w_full = np.where(train_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float64)
    seeds = [42, 1024, 2026]
    for s in seeds:
        mf = xgb.XGBClassifier(**params, n_estimators=refit_trees, random_state=s)
        mf.fit(train_df[features], train_df["TARGET"].to_numpy(), sample_weight=w_full, verbose=False)
        test_preds += mf.predict_proba(test_df[features])[:, 1] / len(seeds)

    np.save(MODELS_DIR / "oof_xgb.npy", oof)
    np.save(MODELS_DIR / "test_xgb.npy", test_preds)
    res = {"model": "xgb", "refit_trees": refit_trees, "seconds": round(time.time() - t0, 1), **eval_month_summary(train_df, oof)}
    print(f"  -> xgb clean_mean={res['clean_mean']:.5f} (Jun={res['month_aucs']['2025-06-30']:.5f}, Ago={res['month_aucs']['2025-08-31']:.5f}) | {res['seconds']}s", flush=True)
    return res


def train_spline_logit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    w_jul: float,
) -> dict[str, object]:
    t0 = time.time()
    print("\n=== [3/4] SPLINE + QUANTILE LOGISTIC REGRESSION (MODELO NO-ARBOL) ===", flush=True)
    cat_cols = [c for c in CAT_COLS if c in features]
    num_cols = [c for c in features if c not in cat_cols]
    cont_cols = [c for c in num_cols if train_df[c].nunique(dropna=True) > 10]
    bin_cols = [c for c in num_cols if c not in cont_cols]

    def build_pipe() -> Pipeline:
        cont_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("qt", QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=42)),
                ("spline", SplineTransformer(n_knots=6, degree=3, include_bias=False)),
            ]
        )
        bin_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
        cat_pipe = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        pre = ColumnTransformer(
            [
                ("cont", cont_pipe, cont_cols),
                ("bin", bin_pipe, bin_cols),
                ("cat", cat_pipe, cat_cols),
            ],
            remainder="drop",
        )
        return Pipeline(
            [
                ("pre", pre),
                ("clf", LogisticRegression(C=0.1, max_iter=350, solver="lbfgs")),
            ]
        )

    oof = np.zeros(len(train_df), dtype=np.float64)
    for fi, (tr_i, va_i) in enumerate(splits):
        tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        # Clip [p0.1, p99.9] ajustado EXCLUSIVAMENTE en tr_f
        X_tr = tr_f[features].copy()
        X_va = va_f[features].copy()
        q_low = X_tr[cont_cols].quantile(0.001)
        q_high = X_tr[cont_cols].quantile(0.999)
        X_tr[cont_cols] = X_tr[cont_cols].clip(q_low, q_high, axis=1)
        X_va[cont_cols] = X_va[cont_cols].clip(q_low, q_high, axis=1)

        pipe = build_pipe()
        pipe.fit(X_tr, tr_f["TARGET"].to_numpy(), clf__sample_weight=w_tr)
        oof[va_i] = pipe.predict_proba(X_va)[:, 1]
        print(f"  Fold {fi} listo", flush=True)

    # Full refit 100% May-Ago para Test (clip ajustado solo en train_df)
    X_full = train_df[features].copy()
    X_test = test_df[features].copy()
    q_low_f = X_full[cont_cols].quantile(0.001)
    q_high_f = X_full[cont_cols].quantile(0.999)
    X_full[cont_cols] = X_full[cont_cols].clip(q_low_f, q_high_f, axis=1)
    X_test[cont_cols] = X_test[cont_cols].clip(q_low_f, q_high_f, axis=1)
    w_full = np.where(train_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

    pipe_full = build_pipe()
    pipe_full.fit(X_full, train_df["TARGET"].to_numpy(), clf__sample_weight=w_full)
    test_preds = pipe_full.predict_proba(X_test)[:, 1]

    np.save(MODELS_DIR / "oof_spline_logit.npy", oof)
    np.save(MODELS_DIR / "test_spline_logit.npy", test_preds)
    res = {"model": "spline_logit", "seconds": round(time.time() - t0, 1), **eval_month_summary(train_df, oof)}
    print(f"  -> spline_logit clean_mean={res['clean_mean']:.5f} (Jun={res['month_aucs']['2025-06-30']:.5f}, Ago={res['month_aucs']['2025-08-31']:.5f}) | {res['seconds']}s", flush=True)
    return res


def train_catboost(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    w_jul: float,
) -> dict[str, object]:
    t0 = time.time()
    print("\n=== [4/4] CATBOOST ===", flush=True)
    cat_cols = [c for c in CAT_COLS if c in features]

    tr_cb = train_df[features].copy()
    te_cb = test_df[features].copy()
    for c in cat_cols:
        tr_cb[c] = tr_cb[c].astype(str)
        te_cb[c] = te_cb[c].astype(str)

    base_cb_params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 2000,
        "learning_rate": 0.045,
        "depth": 6,
        "l2_leaf_reg": 12.0,
        "random_strength": 2.0,
        "border_count": 128,
        "thread_count": -1,
        "verbose": False,
    }

    oof = np.zeros(len(train_df), dtype=np.float64)
    best_iters: list[int] = []
    y_all = train_df["TARGET"].to_numpy()
    fechas = train_df["FECHA"].values

    for fi, (tr_i, va_i) in enumerate(splits):
        va_cl = np.isin(fechas[va_i], list(CLEAN_MONTHS_SET))
        w_tr = np.where(fechas[tr_i] == "2025-07-31", w_jul, 1.0).astype(np.float32)

        tr_pool = Pool(tr_cb.iloc[tr_i], label=y_all[tr_i], cat_features=cat_cols, weight=w_tr)
        va_es_pool = Pool(tr_cb.iloc[va_i[va_cl]], label=y_all[va_i[va_cl]], cat_features=cat_cols)
        va_full_pool = Pool(tr_cb.iloc[va_i], cat_features=cat_cols)

        m = CatBoostClassifier(**base_cb_params, random_seed=300 + fi)
        m.fit(tr_pool, eval_set=va_es_pool, early_stopping_rounds=60, use_best_model=True)
        oof[va_i] = m.predict_proba(va_full_pool)[:, 1]
        best_iters.append(int(m.get_best_iteration()))
        print(f"  Fold {fi}: best_iter={m.get_best_iteration()}", flush=True)

    refit_trees = max(100, int(round(np.median(best_iters) * 1.1)))
    w_full = np.where(fechas == "2025-07-31", w_jul, 1.0).astype(np.float32)
    full_pool = Pool(tr_cb, label=y_all, cat_features=cat_cols, weight=w_full)
    test_pool = Pool(te_cb, cat_features=cat_cols)

    test_preds = np.zeros(len(test_df), dtype=np.float64)
    seeds = [42, 1024]
    refit_params = dict(base_cb_params)
    refit_params["iterations"] = refit_trees
    for s in seeds:
        mf = CatBoostClassifier(**refit_params, random_seed=s)
        mf.fit(full_pool)
        test_preds += mf.predict_proba(test_pool)[:, 1] / len(seeds)

    np.save(MODELS_DIR / "oof_catboost.npy", oof)
    np.save(MODELS_DIR / "test_catboost.npy", test_preds)
    res = {"model": "catboost", "refit_trees": refit_trees, "seconds": round(time.time() - t0, 1), **eval_month_summary(train_df, oof)}
    print(f"  -> catboost clean_mean={res['clean_mean']:.5f} (Jun={res['month_aucs']['2025-06-30']:.5f}, Ago={res['month_aucs']['2025-08-31']:.5f}) | {res['seconds']}s", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["lgb_et", "xgb", "spline_logit", "catboost"])
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    features = list(cfg["features"])
    w_jul = float(cfg["w_jul"])

    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")

    # Asegurar mismos niveles categoricos derivados SOLO de train_df
    for c in CAT_COLS:
        cats = sorted(train_df[c].astype(str).unique().tolist())
        cat_type = pd.CategoricalDtype(categories=cats, ordered=False)
        train_df[c] = train_df[c].astype(str).astype(cat_type)
        test_df[c] = test_df[c].astype(str).astype(cat_type)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df, train_df["TARGET"], groups=train_df["CLIENT_KEY"]))

    # Verificar alineamiento con oof_lgbm_phase3.npy
    oof_lgb = np.load(MODELS_DIR / "oof_lgbm_phase3.npy")
    lgb_sum = eval_month_summary(train_df, oof_lgb)
    print(f"Referencia LightGBM Fase 3: clean_mean={lgb_sum['clean_mean']:.5f} (Jun={lgb_sum['month_aucs']['2025-06-30']:.5f}, Ago={lgb_sum['month_aucs']['2025-08-31']:.5f})", flush=True)

    results = {"lgbm_phase3": lgb_sum}
    runners = {
        "lgb_et": train_lgb_et,
        "xgb": train_xgb,
        "spline_logit": train_spline_logit,
        "catboost": train_catboost,
    }
    for name in args.models:
        if name in runners:
            results[name] = runners[name](train_df, test_df, features, splits, w_jul)
            with open(REPORTS_DIR / "phase4_models_results.json", "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
