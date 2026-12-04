"""Paso 2 v2 Final: Entrenamiento 5-fold StratifiedGroupKFold (CLIENT_KEY v2) + Full Refit
para los 6 modelos de la Arquitectura Dual Tri-Familia:
- Generalistas (108 cols, May-Ago): lgbm_gen, xgb_gen, catboost_gen
- Especialistas (115 cols, Jun-Ago, 7 deltas d1_* limpios): lgbm_spec, xgb_spec, catboost_spec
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed_v2"
MODELS_BASE_DIR = ROOT / "modelo" / "models"
MODELS_DIR = ROOT / "modelo" / "models_v2"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO", "PEOR_CALIFICACION_RCC_ULT12M"]
UNSTABLE_DELTAS = {"d1_NROENT_TOT_RCC", "d1_RATIOSALDO_RCC_3M", "d1_NRO_DESEMBOLSOS_ENT"}
CLEAN_ALL = ["2025-05-31", "2025-06-30", "2025-08-31"]
CLEAN_JJ = ["2025-06-30", "2025-08-31"]


def add_domain2c(df: pd.DataFrame) -> list[str]:
    df["CARGA_INTERES_ANUAL_ENT"] = (df["TASA_MAXIMA_ACTUAL_ENT"] / 100.0) * df["SALDO_VIGENTE"]
    df["CARGA_INTERES_SOBRE_INGRESO"] = df["CARGA_INTERES_ANUAL_ENT"] / (df["INGRESO"] + 1.0)
    df["DEUDA_EXT_SOBRE_INGRESO"] = df["DEUDA_EXT_RCC"] / (df["INGRESO"] + 1.0)
    df["USO_POR_TARJETA"] = df["MTOUSO_TARJETA_RCC"] / np.maximum(df["NROENT_USO_TARJ_RCC"], 1.0)
    df["SALDO_VIG_SOBRE_DESEM"] = df["SALDO_VIGENTE"] / (df["MONTO_DESEMBOLSADO_ENT"] + 1.0)
    df["RATIO_ACT_VS_DESEM60M"] = df["NRO_CREDITOS_ACTUAL_ENT"] / np.maximum(df["NRO_DESEMBOLSOS_ENT_ULT60M"], 1.0)
    df["SLACK_PLAZO_VIG_PEND"] = df["PLAZO_MIN_ORI_MESES"] - df["MESES_VIG_CREORI_MIN"] - df["MESES_PENDIENTES_MAX"]
    df["STD_RATIO_12_24"] = df["SALDO_STDDEV_ENT_ULT12M"] / (df["SALDO_STDDEV_ENT_ULT24M"] + 1.0)
    return [
        "CARGA_INTERES_ANUAL_ENT", "CARGA_INTERES_SOBRE_INGRESO", "DEUDA_EXT_SOBRE_INGRESO",
        "USO_POR_TARJETA", "SALDO_VIG_SOBRE_DESEM", "RATIO_ACT_VS_DESEM60M",
        "SLACK_PLAZO_VIG_PEND", "STD_RATIO_12_24",
    ]


def eval_summary(df: pd.DataFrame, oof: np.ndarray, months_eval: list[str]) -> dict[str, object]:
    aucs = {}
    for dt in sorted(df["FECHA"].unique()):
        m = df["FECHA"].values == dt
        if np.isnan(oof[m]).any():
            continue
        aucs[dt] = round(float(roc_auc_score(df.loc[m, "TARGET"], oof[m])), 5)
    clean_mean = round(float(np.mean([aucs[m] for m in months_eval])), 5)
    return {"clean_mean": clean_mean, "month_aucs": aucs}


def run_lgbm(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, object],
    w_jul: float,
    is_spec: bool,
) -> dict[str, object]:
    t0 = time.time()
    print(f"\n=== [{name}] START ===", flush=True)
    cat_c = [c for c in CAT_COLS if c in cols]
    fechas = train_df["FECHA"].values
    y_all = train_df["TARGET"].to_numpy()
    es_months = set(CLEAN_JJ if is_spec else CLEAN_ALL)

    oof = np.full(len(train_df), np.nan, dtype=np.float64)
    best_iters: list[int] = []
    for fi, (tr_i, va_i) in enumerate(splits):
        if is_spec:
            tr_i = tr_i[fechas[tr_i] != "2025-05-31"]
            va_i = va_i[fechas[va_i] != "2025-05-31"]
        tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
        va_cl = va_f["FECHA"].isin(es_months).to_numpy()
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        p = dict(params)
        p["random_state"] = (242 if is_spec else 42) + fi
        m = lgb.LGBMClassifier(**p, n_estimators=2200)
        m.fit(
            tr_f[cols], tr_f["TARGET"].to_numpy(), sample_weight=w_tr,
            eval_set=[(va_f[cols].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
            categorical_feature=cat_c, callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof[va_i] = m.predict_proba(va_f[cols])[:, 1]
        best_iters.append(int(m.best_iteration_))
        print(f"  Fold {fi}: best_iter={m.best_iteration_}", flush=True)

    refit_trees = max(80, int(round(np.median(best_iters) * 1.05)))
    refit_mask = (fechas != "2025-05-31") if is_spec else np.ones(len(train_df), dtype=bool)
    tr_refit = train_df.iloc[refit_mask]
    w_full = np.where(tr_refit["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

    test_preds = np.zeros(len(test_df), dtype=np.float64)
    seeds = [42, 1024, 2026, 777, 999]
    for s in seeds:
        p = dict(params); p["random_state"] = s
        mf = lgb.LGBMClassifier(**p, n_estimators=refit_trees)
        mf.fit(tr_refit[cols], tr_refit["TARGET"].to_numpy(), sample_weight=w_full, categorical_feature=cat_c)
        test_preds += mf.predict_proba(test_df[cols])[:, 1] / len(seeds)

    np.save(MODELS_DIR / f"oof_{name}.npy", oof)
    np.save(MODELS_DIR / f"test_{name}.npy", test_preds)
    res = {
        "model": name, "n_cols": len(cols), "is_spec": is_spec,
        "best_iters": best_iters, "refit_trees": refit_trees, "seeds": seeds,
        "seconds": round(time.time() - t0, 1),
        **eval_summary(train_df, oof, CLEAN_JJ if is_spec else CLEAN_ALL),
    }
    print(f"  -> {name}: clean_mean={res['clean_mean']:.5f} | {res['month_aucs']} | trees={refit_trees} | {res['seconds']}s", flush=True)
    return res


def run_xgb(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    w_jul: float,
    is_spec: bool,
) -> dict[str, object]:
    t0 = time.time()
    print(f"\n=== [{name}] START ===", flush=True)
    fechas = train_df["FECHA"].values
    es_months = set(CLEAN_JJ if is_spec else CLEAN_ALL)
    xgb_p = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
        "enable_categorical": True, "max_cat_to_onehot": 8,
        "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 160,
        "subsample": 0.75, "colsample_bytree": 0.55, "reg_alpha": 2.5, "reg_lambda": 25.0,
        "max_bin": 256, "n_jobs": -1,
    }

    oof = np.full(len(train_df), np.nan, dtype=np.float64)
    best_iters: list[int] = []
    for fi, (tr_i, va_i) in enumerate(splits):
        if is_spec:
            tr_i = tr_i[fechas[tr_i] != "2025-05-31"]
            va_i = va_i[fechas[va_i] != "2025-05-31"]
        tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
        va_cl = va_f["FECHA"].isin(es_months).to_numpy()
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        m = xgb.XGBClassifier(**xgb_p, n_estimators=2200, early_stopping_rounds=60, random_state=(300 if is_spec else 200) + fi)
        m.fit(
            tr_f[cols], tr_f["TARGET"].to_numpy(), sample_weight=w_tr,
            eval_set=[(va_f[cols].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])], verbose=False,
        )
        oof[va_i] = m.predict_proba(va_f[cols])[:, 1]
        best_iters.append(int(m.best_iteration))
        print(f"  Fold {fi}: best_iter={m.best_iteration}", flush=True)

    refit_trees = max(80, int(round(np.median(best_iters) * 1.05)))
    refit_mask = (fechas != "2025-05-31") if is_spec else np.ones(len(train_df), dtype=bool)
    tr_refit = train_df.iloc[refit_mask]
    w_full = np.where(tr_refit["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

    test_preds = np.zeros(len(test_df), dtype=np.float64)
    seeds = [42, 1024, 2026]
    for s in seeds:
        mf = xgb.XGBClassifier(**xgb_p, n_estimators=refit_trees, random_state=s)
        mf.fit(tr_refit[cols], tr_refit["TARGET"].to_numpy(), sample_weight=w_full, verbose=False)
        test_preds += mf.predict_proba(test_df[cols])[:, 1] / len(seeds)

    np.save(MODELS_DIR / f"oof_{name}.npy", oof)
    np.save(MODELS_DIR / f"test_{name}.npy", test_preds)
    res = {
        "model": name, "n_cols": len(cols), "is_spec": is_spec,
        "best_iters": best_iters, "refit_trees": refit_trees, "seeds": seeds,
        "seconds": round(time.time() - t0, 1),
        **eval_summary(train_df, oof, CLEAN_JJ if is_spec else CLEAN_ALL),
    }
    print(f"  -> {name}: clean_mean={res['clean_mean']:.5f} | {res['month_aucs']} | trees={refit_trees} | {res['seconds']}s", flush=True)
    return res


def run_catboost(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    w_jul: float,
    is_spec: bool,
) -> dict[str, object]:
    t0 = time.time()
    print(f"\n=== [{name}] START ===", flush=True)
    cat_c = [c for c in CAT_COLS if c in cols]
    fechas = train_df["FECHA"].values
    y_all = train_df["TARGET"].to_numpy()
    es_months = list(CLEAN_JJ if is_spec else CLEAN_ALL)

    tr_cb = train_df[cols].copy()
    te_cb = test_df[cols].copy()
    for c in cat_c:
        tr_cb[c] = tr_cb[c].astype(str)
        te_cb[c] = te_cb[c].astype(str)

    cb_p = {
        "loss_function": "Logloss", "eval_metric": "AUC", "iterations": 2200,
        "learning_rate": 0.045, "depth": 6, "l2_leaf_reg": 15.0,
        "random_strength": 2.0, "border_count": 128, "thread_count": -1, "verbose": False,
    }

    oof = np.full(len(train_df), np.nan, dtype=np.float64)
    best_iters: list[int] = []
    for fi, (tr_i, va_i) in enumerate(splits):
        if is_spec:
            tr_i = tr_i[fechas[tr_i] != "2025-05-31"]
            va_i = va_i[fechas[va_i] != "2025-05-31"]
        va_cl = np.isin(fechas[va_i], es_months)
        w_tr = np.where(fechas[tr_i] == "2025-07-31", w_jul, 1.0).astype(np.float32)

        m = CatBoostClassifier(**cb_p, random_seed=(500 if is_spec else 400) + fi)
        m.fit(
            Pool(tr_cb.iloc[tr_i], label=y_all[tr_i], cat_features=cat_c, weight=w_tr),
            eval_set=Pool(tr_cb.iloc[va_i[va_cl]], label=y_all[va_i[va_cl]], cat_features=cat_c),
            early_stopping_rounds=60, use_best_model=True,
        )
        oof[va_i] = m.predict_proba(Pool(tr_cb.iloc[va_i], cat_features=cat_c))[:, 1]
        best_iters.append(int(m.get_best_iteration()))
        print(f"  Fold {fi}: best_iter={m.get_best_iteration()}", flush=True)

    refit_trees = max(100, int(round(np.median(best_iters) * 1.05)))
    refit_mask = (fechas != "2025-05-31") if is_spec else np.ones(len(train_df), dtype=bool)
    w_full = np.where(fechas[refit_mask] == "2025-07-31", w_jul, 1.0).astype(np.float32)
    full_pool = Pool(tr_cb.iloc[refit_mask], label=y_all[refit_mask], cat_features=cat_c, weight=w_full)
    test_pool = Pool(te_cb, cat_features=cat_c)

    test_preds = np.zeros(len(test_df), dtype=np.float64)
    seeds = [42, 1024, 2026]
    refit_p = dict(cb_p); refit_p["iterations"] = refit_trees
    for s in seeds:
        mf = CatBoostClassifier(**refit_p, random_seed=s)
        mf.fit(full_pool)
        test_preds += mf.predict_proba(test_pool)[:, 1] / len(seeds)

    np.save(MODELS_DIR / f"oof_{name}.npy", oof)
    np.save(MODELS_DIR / f"test_{name}.npy", test_preds)
    res = {
        "model": name, "n_cols": len(cols), "is_spec": is_spec,
        "best_iters": best_iters, "refit_trees": refit_trees, "seeds": seeds,
        "seconds": round(time.time() - t0, 1),
        **eval_summary(train_df, oof, CLEAN_JJ if is_spec else CLEAN_ALL),
    }
    print(f"  -> {name}: clean_mean={res['clean_mean']:.5f} | {res['month_aucs']} | trees={refit_trees} | {res['seconds']}s", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+",
        default=["lgbm_gen", "lgbm_spec", "xgb_gen", "xgb_spec", "catboost_gen", "catboost_spec"],
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups = json.load(f)
    with open(MODELS_BASE_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    domain2c = add_domain2c(train_df)
    _ = add_domain2c(test_df)

    for c in CAT_COLS:
        cats = sorted(train_df[c].astype(str).unique().tolist())
        cat_type = pd.CategoricalDtype(categories=cats, ordered=False)
        train_df[c] = train_df[c].astype(str).astype(cat_type)
        test_df[c] = test_df[c].astype(str).astype(cat_type)

    b1_alg_100 = [
        c for c in (groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"]
                    + groups["block2_cycle"] + groups["block2b_algebraic"])
        if c != "VOLATILITY_RATIO_6_12"
    ]
    gen_cols = b1_alg_100 + domain2c
    d1_clean7 = [c for c in groups["block3_panel_deltas"] if c not in UNSTABLE_DELTAS]
    spec_cols = gen_cols + d1_clean7

    lgb_params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])

    grp_codes, _ = pd.factorize(train_df["CLIENT_KEY"])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df[["TARGET"]], train_df["TARGET"], groups=grp_codes))

    rep_path = REPORTS_DIR / "v2_models_results.json"
    results = {}
    if rep_path.exists():
        with open(rep_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    for mname in args.models:
        if mname == "lgbm_gen":
            results[mname] = run_lgbm(mname, train_df, test_df, gen_cols, splits, lgb_params, w_jul, False)
        elif mname == "lgbm_spec":
            results[mname] = run_lgbm(mname, train_df, test_df, spec_cols, splits, lgb_params, w_jul, True)
        elif mname == "xgb_gen":
            results[mname] = run_xgb(mname, train_df, test_df, gen_cols, splits, w_jul, False)
        elif mname == "xgb_spec":
            results[mname] = run_xgb(mname, train_df, test_df, spec_cols, splits, w_jul, True)
        elif mname == "catboost_gen":
            results[mname] = run_catboost(mname, train_df, test_df, gen_cols, splits, w_jul, False)
        elif mname == "catboost_spec":
            results[mname] = run_catboost(mname, train_df, test_df, spec_cols, splits, w_jul, True)

        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
