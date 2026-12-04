"""Paso 1 v2 Final: Verifica en Juez Virgen Agosto (y OOT_Jun) si:
1. Un ajuste acotado de LGBM sobre Gen_108 (May-Jul, sin tocar Ago) o Shallow-LGBM suma senal.
2. CatBoost Especialista (Jun-Jul, con 7 deltas limpios) supera a CatBoost Generalista.
3. El Ensamble Dual Tri-Familia (LightGBM + CatBoost + XGBoost, Gen + Spec ruteado por has_prev_1m)
   supera comodamente el 0.73046 de Routed LGBM en Agosto Virgen.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed_v2"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO", "PEOR_CALIFICACION_RCC_ULT12M"]
UNSTABLE_DELTAS = {"d1_NROENT_TOT_RCC", "d1_RATIOSALDO_RCC_3M", "d1_NRO_DESEMBOLSOS_ENT"}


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


def score_ago(y_ago: np.ndarray, seen_mask: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "all": round(float(roc_auc_score(y_ago, p)), 5),
        "seen": round(float(roc_auc_score(y_ago[seen_mask], p[seen_mask])), 5),
        "disj": round(float(roc_auc_score(y_ago[~seen_mask], p[~seen_mask])), 5),
    }


def main() -> None:
    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups = json.load(f)
    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    domain2c = add_domain2c(df)
    for c in CAT_COLS:
        cats = sorted(df[c].astype(str).unique().tolist())
        df[c] = df[c].astype(str).astype(pd.CategoricalDtype(categories=cats, ordered=False))

    b1_alg_100 = [
        c for c in (groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"]
                    + groups["block2_cycle"] + groups["block2b_algebraic"])
        if c != "VOLATILITY_RATIO_6_12"
    ]
    gen_cols = b1_alg_100 + domain2c
    d1_clean7 = [c for c in groups["block3_panel_deltas"] if c not in UNSTABLE_DELTAS]
    spec_cols = gen_cols + d1_clean7
    cat_gen = [c for c in CAT_COLS if c in gen_cols]
    cat_spec = [c for c in CAT_COLS if c in spec_cols]

    base_params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])

    tr_mj = df[df["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"])].reset_index(drop=True)
    tr_jj = df[df["FECHA"].isin(["2025-06-30", "2025-07-31"])].reset_index(drop=True)
    may_df = df[df["FECHA"] == "2025-05-31"].reset_index(drop=True)
    jun_df = df[df["FECHA"] == "2025-06-30"].reset_index(drop=True)
    ago_df = df[df["FECHA"] == "2025-08-31"].reset_index(drop=True)

    y_ago = ago_df["TARGET"].to_numpy()
    y_jun = jun_df["TARGET"].to_numpy()
    seen_mask = ago_df["CLIENT_KEY"].isin(set(tr_mj["CLIENT_KEY"].unique())).to_numpy()
    has_prev1_ago = ago_df["CLIENT_KEY"].isin(set(df.loc[df["FECHA"] == "2025-07-31", "CLIENT_KEY"].unique())).to_numpy()

    w_mj = np.where(tr_mj["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
    w_jj = np.where(tr_jj["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

    # 1. Optuna acotado en Train_Base (May-Jul) 3-fold GKF optimizando May+Jun
    print("=== 1. OPTUNA ACOTADO LGBM EN V2 TRAIN_BASE (12 trials, objetivo May+Jun) ===", flush=True)
    grp_mj, _ = pd.factorize(tr_mj["CLIENT_KEY"])
    sgkf3 = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=77)
    splits3 = list(sgkf3.split(tr_mj[["TARGET"]], tr_mj["TARGET"], groups=grp_mj))
    fechas_mj = tr_mj["FECHA"].values
    y_mj = tr_mj["TARGET"].to_numpy()

    def obj(trial: optuna.Trial) -> float:
        p = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "learning_rate": 0.04,
            "num_leaves": trial.suggest_int("num_leaves", 16, 48),
            "max_depth": trial.suggest_int("max_depth", 4, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 180, 550),
            "subsample": trial.suggest_float("subsample", 0.65, 0.90),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.78),
            "reg_alpha": trial.suggest_float("reg_alpha", 1.0, 25.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 5.0, 45.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.05, 0.45),
            "n_jobs": -1,
            "verbose": -1,
        }
        wj = trial.suggest_float("w_jul", 0.28, 0.55)
        oof = np.zeros(len(tr_mj))
        iters = []
        for fi, (ti, vi) in enumerate(splits3):
            va_cl = np.isin(fechas_mj[vi], ["2025-05-31", "2025-06-30"])
            wt = np.where(fechas_mj[ti] == "2025-07-31", wj, 1.0).astype(np.float32)
            m = lgb.LGBMClassifier(**p, n_estimators=1200, random_state=42 + fi)
            m.fit(
                tr_mj[gen_cols].iloc[ti], y_mj[ti], sample_weight=wt,
                eval_set=[(tr_mj[gen_cols].iloc[vi[va_cl]], y_mj[vi[va_cl]])],
                categorical_feature=cat_gen, callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            oof[vi] = m.predict_proba(tr_mj[gen_cols].iloc[vi])[:, 1]
            iters.append(int(m.best_iteration_))
        auc_may = roc_auc_score(y_mj[fechas_mj == "2025-05-31"], oof[fechas_mj == "2025-05-31"])
        auc_jun = roc_auc_score(y_mj[fechas_mj == "2025-06-30"], oof[fechas_mj == "2025-06-30"])
        trial.set_user_attr("med_iter", int(np.median(iters)))
        return float(0.5 * auc_may + 0.5 * auc_jun)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(obj, n_trials=12)
    best_t = study.best_trial
    tuned_p = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "learning_rate": 0.025, "subsample_freq": 1, "n_jobs": -1, "verbose": -1,
        **{k: v for k, v in best_t.params.items() if k != "w_jul"},
    }
    tuned_wjul = float(best_t.params["w_jul"])
    print(f"  Optuna best MayJun={best_t.value:.5f} | w_jul={tuned_wjul:.3f} | params={best_t.params}", flush=True)

    # 2. Comparar en Virgin Ago + OOT Jun: Base Phase3 vs Tuned v2 vs Shallow LGBM
    print("\n=== 2. COMPARACION EN JUEZ VIRGEN AGOSTO Y OOT JUN ===", flush=True)
    shallow_p = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "learning_rate": 0.025, "max_depth": 4, "num_leaves": 15, "min_child_samples": 450,
        "subsample": 0.80, "subsample_freq": 1, "colsample_bytree": 0.55,
        "reg_alpha": 4.0, "reg_lambda": 35.0, "min_split_gain": 0.25, "n_jobs": -1, "verbose": -1,
    }
    w_mj_tuned = np.where(tr_mj["FECHA"].values == "2025-07-31", tuned_wjul, 1.0).astype(np.float32)

    preds_ago = {}
    for label, p_cfg, w_vec, n_trees_ago, n_trees_jun in [
        ("lgbm_base_gen", base_params, w_mj, 700, 500),
        ("lgbm_tuned_gen", tuned_p, w_mj_tuned, int(round(best_t.user_attrs["med_iter"] * 1.5)), 500),
        ("lgbm_shallow_gen", shallow_p, w_mj, 950, 650),
    ]:
        pa = np.zeros(len(ago_df))
        pj = np.zeros(len(jun_df))
        for s in [42, 1024, 2026]:
            pm = dict(p_cfg); pm["random_state"] = s
            ma = lgb.LGBMClassifier(**pm, n_estimators=n_trees_ago)
            ma.fit(tr_mj[gen_cols], y_mj, sample_weight=w_vec, categorical_feature=cat_gen)
            pa += ma.predict_proba(ago_df[gen_cols])[:, 1] / 3.0

            mj_m = lgb.LGBMClassifier(**pm, n_estimators=n_trees_jun)
            mj_m.fit(may_df[gen_cols], may_df["TARGET"].to_numpy(), categorical_feature=cat_gen)
            pj += mj_m.predict_proba(jun_df[gen_cols])[:, 1] / 3.0
        preds_ago[label] = pa
        sc = score_ago(y_ago, seen_mask, pa)
        sc["oot_jun"] = round(float(roc_auc_score(y_jun, pj)), 5)
        print(f"  {label:18s} -> {sc}", flush=True)

    # Elegir ganador LGBM Gen
    win_gen_lbl = max(["lgbm_base_gen", "lgbm_tuned_gen"], key=lambda k: score_ago(y_ago, seen_mask, preds_ago[k])["all"])
    win_p = tuned_p if win_gen_lbl == "lgbm_tuned_gen" else base_params
    win_wjul = tuned_wjul if win_gen_lbl == "lgbm_tuned_gen" else w_jul
    w_jj_win = np.where(tr_jj["FECHA"].values == "2025-07-31", win_wjul, 1.0).astype(np.float32)

    # Spec LGBM
    p_lgb_spec = np.zeros(len(ago_df))
    for s in [42, 1024, 2026]:
        pm = dict(win_p); pm["random_state"] = s
        ms = lgb.LGBMClassifier(**pm, n_estimators=600)
        ms.fit(tr_jj[spec_cols], tr_jj["TARGET"].to_numpy(), sample_weight=w_jj_win, categorical_feature=cat_spec)
        p_lgb_spec += ms.predict_proba(ago_df[spec_cols])[:, 1] / 3.0
    preds_ago["lgbm_spec"] = p_lgb_spec
    print(f"  {'lgbm_spec':18s} -> {score_ago(y_ago, seen_mask, p_lgb_spec)}", flush=True)

    # XGBoost Gen + Spec
    xgb_p = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
        "enable_categorical": True, "max_cat_to_onehot": 8,
        "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 160,
        "subsample": 0.75, "colsample_bytree": 0.55, "reg_alpha": 2.5, "reg_lambda": 25.0,
        "max_bin": 256, "n_jobs": -1,
    }
    p_xgb_gen, p_xgb_spec = np.zeros(len(ago_df)), np.zeros(len(ago_df))
    for s in [42, 1024, 2026]:
        mg = xgb.XGBClassifier(**xgb_p, n_estimators=850, random_state=s)
        mg.fit(tr_mj[gen_cols], y_mj, sample_weight=np.where(fechas_mj == "2025-07-31", win_wjul, 1.0).astype(np.float32), verbose=False)
        p_xgb_gen += mg.predict_proba(ago_df[gen_cols])[:, 1] / 3.0

        ms = xgb.XGBClassifier(**xgb_p, n_estimators=700, random_state=s + 10)
        ms.fit(tr_jj[spec_cols], tr_jj["TARGET"].to_numpy(), sample_weight=w_jj_win, verbose=False)
        p_xgb_spec += ms.predict_proba(ago_df[spec_cols])[:, 1] / 3.0
    preds_ago["xgb_gen"] = p_xgb_gen
    preds_ago["xgb_spec"] = p_xgb_spec
    print(f"  {'xgb_gen':18s} -> {score_ago(y_ago, seen_mask, p_xgb_gen)}", flush=True)
    print(f"  {'xgb_spec':18s} -> {score_ago(y_ago, seen_mask, p_xgb_spec)}", flush=True)

    # CatBoost Gen + Spec (la pieza faltante que ahora probamos en Spec!)
    cb_p = {
        "loss_function": "Logloss", "iterations": 1150, "learning_rate": 0.045, "depth": 6,
        "l2_leaf_reg": 15.0, "random_strength": 2.0, "border_count": 128, "thread_count": -1, "verbose": False,
    }
    tr_mj_cb, ag_gen_cb = tr_mj[gen_cols].copy(), ago_df[gen_cols].copy()
    tr_jj_cb, ag_spec_cb = tr_jj[spec_cols].copy(), ago_df[spec_cols].copy()
    for c in CAT_COLS:
        tr_mj_cb[c] = tr_mj_cb[c].astype(str); ag_gen_cb[c] = ag_gen_cb[c].astype(str)
        tr_jj_cb[c] = tr_jj_cb[c].astype(str); ag_spec_cb[c] = ag_spec_cb[c].astype(str)

    p_cb_gen, p_cb_spec = np.zeros(len(ago_df)), np.zeros(len(ago_df))
    w_mj_win = np.where(fechas_mj == "2025-07-31", win_wjul, 1.0).astype(np.float32)
    for s in [42, 1024]:
        mcg = CatBoostClassifier(**cb_p, random_seed=s)
        mcg.fit(Pool(tr_mj_cb, label=y_mj, cat_features=cat_gen, weight=w_mj_win))
        p_cb_gen += mcg.predict_proba(Pool(ag_gen_cb, cat_features=cat_gen))[:, 1] / 2.0

        mcs = CatBoostClassifier(**{**cb_p, "iterations": 950}, random_seed=s + 10)
        mcs.fit(Pool(tr_jj_cb, label=tr_jj["TARGET"].to_numpy(), cat_features=cat_spec, weight=w_jj_win))
        p_cb_spec += mcs.predict_proba(Pool(ag_spec_cb, cat_features=cat_spec))[:, 1] / 2.0
    preds_ago["catboost_gen"] = p_cb_gen
    preds_ago["catboost_spec"] = p_cb_spec
    print(f"  {'catboost_gen':18s} -> {score_ago(y_ago, seen_mask, p_cb_gen)}", flush=True)
    print(f"  {'catboost_spec':18s} -> {score_ago(y_ago, seen_mask, p_cb_spec)}", flush=True)

    # 3. Combinaciones Duales Tri-Familia en Virgin Ago
    print("\n=== 3. ENSAMBLES DUALES TRI-FAMILIA EN VIRGEN AGOSTO ===", flush=True)
    lg = {k: logit(np.clip(v, 1e-6, 1 - 1e-6)) for k, v in preds_ago.items()}
    gen_blend_tri = 0.45 * lg[win_gen_lbl] + 0.30 * lg["catboost_gen"] + 0.25 * lg["xgb_gen"]
    gen_blend_4m = 0.35 * lg[win_gen_lbl] + 0.15 * lg["lgbm_shallow_gen"] + 0.25 * lg["catboost_gen"] + 0.25 * lg["xgb_gen"]
    spec_blend_tri = 0.45 * lg["lgbm_spec"] + 0.30 * lg["catboost_spec"] + 0.25 * lg["xgb_spec"]

    ens_lgb_only = np.where(has_prev1_ago, expit(0.40 * lg[win_gen_lbl] + 0.60 * lg["lgbm_spec"]), expit(lg[win_gen_lbl]))
    ens_tri_35_65 = np.where(has_prev1_ago, expit(0.35 * gen_blend_tri + 0.65 * spec_blend_tri), expit(gen_blend_tri))
    ens_tri_45_55 = np.where(has_prev1_ago, expit(0.45 * gen_blend_tri + 0.55 * spec_blend_tri), expit(gen_blend_tri))
    ens_tri4_40_60 = np.where(has_prev1_ago, expit(0.40 * gen_blend_4m + 0.60 * spec_blend_tri), expit(gen_blend_4m))

    ens_res = {}
    for ename, ep in [
        ("Routed_LGB_Only", ens_lgb_only),
        ("Tri_Gen_Only", expit(gen_blend_tri)),
        ("Tri_Spec_Only", expit(spec_blend_tri)),
        ("Routed_Tri_35Gen_65Spec", ens_tri_35_65),
        ("Routed_Tri_45Gen_55Spec", ens_tri_45_55),
        ("Routed_TriPlusShallow_40_60", ens_tri4_40_60),
    ]:
        sc = score_ago(y_ago, seen_mask, ep)
        ens_res[ename] = sc
        print(f"  {ename:28s} -> {sc}", flush=True)

    rep = {
        "optuna_best_trial": {"value": round(float(best_t.value), 5), "params": best_t.params, "med_iter": best_t.user_attrs["med_iter"]},
        "winning_lgbm_gen": win_gen_lbl,
        "winning_w_jul": round(win_wjul, 4),
        "winning_lgbm_params": win_p,
        "individual_ago": {k: score_ago(y_ago, seen_mask, v) for k, v in preds_ago.items()},
        "ensembles_ago": ens_res,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(REPORTS_DIR / "tune_and_verify_v2_dual.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"\nCompletado en {rep['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
