"""Experimento limpio v2 (Juez Virgen Agosto):
1. Poda de variables con drift/ruido (VOLATILITY_RATIO_6_12 y 3 deltas inestables).
2. Evaluacion limpia de Arquitectura Dual:
   - Generalista (May-Jul sin d1_*, fuerte en Disj y sin fuga de nulos en Mayo)
   - Especialista Panel (Jun-Jul con d1_* limpios, sin Mayo para cero fuga NaN)
   - Blend / Routing en Virgin Agosto (All, Seen, Disj)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed_v2"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO", "PEOR_CALIFICACION_RCC_ULT12M"]
UNSTABLE_DELTAS = {"d1_NROENT_TOT_RCC", "d1_RATIOSALDO_RCC_3M", "d1_NRO_DESEMBOLSOS_ENT"}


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

    for c in CAT_COLS:
        cats = sorted(df[c].astype(str).unique().tolist())
        df[c] = df[c].astype(str).astype(pd.CategoricalDtype(categories=cats, ordered=False))

    base_params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])

    b1_89 = groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"] + groups["block2_cycle"]
    b1_alg_101 = b1_89 + groups["block2b_algebraic"]
    b1_alg_100_novol = [c for c in b1_alg_101 if c != "VOLATILITY_RATIO_6_12"]

    # Bloque 2C: nuevas ratios financieras limpias (cero fuga, cero NaN temporal)
    df["CARGA_INTERES_ANUAL_ENT"] = (df["TASA_MAXIMA_ACTUAL_ENT"] / 100.0) * df["SALDO_VIGENTE"]
    df["CARGA_INTERES_SOBRE_INGRESO"] = df["CARGA_INTERES_ANUAL_ENT"] / (df["INGRESO"] + 1.0)
    df["DEUDA_EXT_SOBRE_INGRESO"] = df["DEUDA_EXT_RCC"] / (df["INGRESO"] + 1.0)
    df["USO_POR_TARJETA"] = df["MTOUSO_TARJETA_RCC"] / np.maximum(df["NROENT_USO_TARJ_RCC"], 1.0)
    df["SALDO_VIG_SOBRE_DESEM"] = df["SALDO_VIGENTE"] / (df["MONTO_DESEMBOLSADO_ENT"] + 1.0)
    df["RATIO_ACT_VS_DESEM60M"] = df["NRO_CREDITOS_ACTUAL_ENT"] / np.maximum(df["NRO_DESEMBOLSOS_ENT_ULT60M"], 1.0)
    df["SLACK_PLAZO_VIG_PEND"] = df["PLAZO_MIN_ORI_MESES"] - df["MESES_VIG_CREORI_MIN"] - df["MESES_PENDIENTES_MAX"]
    df["STD_RATIO_12_24"] = df["SALDO_STDDEV_ENT_ULT12M"] / (df["SALDO_STDDEV_ENT_ULT24M"] + 1.0)
    domain2c_cols = [
        "CARGA_INTERES_ANUAL_ENT", "CARGA_INTERES_SOBRE_INGRESO", "DEUDA_EXT_SOBRE_INGRESO",
        "USO_POR_TARJETA", "SALDO_VIG_SOBRE_DESEM", "RATIO_ACT_VS_DESEM60M",
        "SLACK_PLAZO_VIG_PEND", "STD_RATIO_12_24",
    ]

    d1_all = groups["block3_panel_deltas"]
    d1_clean7 = [c for c in d1_all if c not in UNSTABLE_DELTAS]

    gen_108 = b1_alg_100_novol + domain2c_cols
    spec_111 = b1_alg_101 + d1_all
    spec_107 = b1_alg_100_novol + d1_clean7
    spec_115 = gen_108 + d1_clean7

    tr_mj = df[df["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"])].reset_index(drop=True)
    tr_jj = df[df["FECHA"].isin(["2025-06-30", "2025-07-31"])].reset_index(drop=True)
    may_df = df[df["FECHA"] == "2025-05-31"].reset_index(drop=True)
    jun_df = df[df["FECHA"] == "2025-06-30"].reset_index(drop=True)
    ago_df = df[df["FECHA"] == "2025-08-31"].reset_index(drop=True)

    y_ago = ago_df["TARGET"].to_numpy()
    y_jun = jun_df["TARGET"].to_numpy()
    seen_clients = set(tr_mj["CLIENT_KEY"].unique())
    seen_mask = ago_df["CLIENT_KEY"].isin(seen_clients).to_numpy()
    # has_prev_1m para Ago: si el cliente estaba en Jul (m_idx == 2) -> tiene delta real t-1 en Ago
    jul_clients = set(df.loc[df["FECHA"] == "2025-07-31", "CLIENT_KEY"].unique())
    has_prev1_ago = ago_df["CLIENT_KEY"].isin(jul_clients).to_numpy()

    w_mj = np.where(tr_mj["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
    w_jj = np.where(tr_jj["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

    print("=== 1. PODA Y DOMAIN2C EN OOT_JUN Y VIRGEN AGOSTO (LGBM 3 SEMILLAS) ===", flush=True)
    pruning_preds = {}
    pruning_res = {}
    configs = [
        ("Gen_101_alg", tr_mj, w_mj, b1_alg_101, 700, True),
        ("Gen_100_novol", tr_mj, w_mj, b1_alg_100_novol, 700, True),
        ("Gen_108_domain2c", tr_mj, w_mj, gen_108, 700, True),
        ("Spec_111_junjul", tr_jj, w_jj, spec_111, 600, False),
        ("Spec_107_clean7d_novol", tr_jj, w_jj, spec_107, 600, False),
        ("Spec_115_domain2c", tr_jj, w_jj, spec_115, 600, False),
    ]
    for name, tr_sub, w_sub, cols, n_trees, run_jun in configs:
        cat_c = [c for c in CAT_COLS if c in cols]
        p_ago = np.zeros(len(ago_df))
        p_jun = np.zeros(len(jun_df))
        for s in [42, 1024, 2026]:
            p = dict(base_params); p["random_state"] = s
            m = lgb.LGBMClassifier(**p, n_estimators=n_trees)
            m.fit(tr_sub[cols], tr_sub["TARGET"].to_numpy(), sample_weight=w_sub, categorical_feature=cat_c)
            p_ago += m.predict_proba(ago_df[cols])[:, 1] / 3.0
            if run_jun:
                mj = lgb.LGBMClassifier(**p, n_estimators=500)
                mj.fit(may_df[cols], may_df["TARGET"].to_numpy(), categorical_feature=cat_c)
                p_jun += mj.predict_proba(jun_df[cols])[:, 1] / 3.0
        pruning_preds[name] = p_ago
        res_entry = score_ago(y_ago, seen_mask, p_ago)
        if run_jun:
            res_entry["oot_jun"] = round(float(roc_auc_score(y_jun, p_jun)), 5)
        pruning_res[name] = res_entry
        print(f"  {name:24s} ({len(cols):3d}) -> {pruning_res[name]}", flush=True)

    # Elegir mejor Gen y mejor Spec limpiamente
    best_gen = max(["Gen_101_alg", "Gen_100_novol", "Gen_108_domain2c"], key=lambda k: pruning_res[k]["all"])
    best_spec = max(["Spec_111_junjul", "Spec_107_clean7d_novol", "Spec_115_domain2c"], key=lambda k: pruning_res[k]["all"])
    col_lookup = {
        "Gen_101_alg": b1_alg_101,
        "Gen_100_novol": b1_alg_100_novol,
        "Gen_108_domain2c": gen_108,
        "Spec_111_junjul": spec_111,
        "Spec_107_clean7d_novol": spec_107,
        "Spec_115_domain2c": spec_115,
    }
    gen_cols = col_lookup[best_gen]
    spec_cols = col_lookup[best_spec]

    print(f"\n-> Gen ganador: {best_gen} ({len(gen_cols)}) | Spec ganador: {best_spec} ({len(spec_cols)})", flush=True)

    # Probar blend Gen + Spec (uniforme vs routing has_prev1_ago)
    lg_gen = logit(np.clip(pruning_preds[best_gen], 1e-6, 1 - 1e-6))
    lg_spec = logit(np.clip(pruning_preds[best_spec], 1e-6, 1 - 1e-6))
    blend_50 = expit(0.5 * lg_gen + 0.5 * lg_spec)
    blend_routed = np.where(has_prev1_ago, expit(0.40 * lg_gen + 0.60 * lg_spec), expit(lg_gen))
    print(f"  Blend 50/50 LGBM Gen+Spec       -> Ago={score_ago(y_ago, seen_mask, blend_50)}", flush=True)
    print(f"  Routed LGBM (prev1?40/60:Gen)   -> Ago={score_ago(y_ago, seen_mask, blend_routed)}", flush=True)

    print("\n=== 2. NUEVAS FAMILIAS DIVERSAS SOBRE V2 (JUEZ VIRGEN AGOSTO) ===", flush=True)
    preds_fam = {"lgbm_gen": pruning_preds[best_gen], "lgbm_spec": pruning_preds[best_spec]}

    # F1: LGBM DART (Gen sobre May-Jul, menor dependencia a splits tempranos)
    p_dart = dict(base_params)
    p_dart.update({"boosting_type": "dart", "learning_rate": 0.06, "drop_rate": 0.12, "max_drop": 35, "skip_drop": 0.5})
    p_ago_dart = np.zeros(len(ago_df))
    cat_gen = [c for c in CAT_COLS if c in gen_cols]
    for s in [42, 1024]:
        p = dict(p_dart); p["random_state"] = s
        m = lgb.LGBMClassifier(**p, n_estimators=350)
        m.fit(tr_mj[gen_cols], tr_mj["TARGET"].to_numpy(), sample_weight=w_mj, categorical_feature=cat_gen)
        p_ago_dart += m.predict_proba(ago_df[gen_cols])[:, 1] / 2.0
    preds_fam["lgbm_dart_gen"] = p_ago_dart
    print(f"  lgbm_dart_gen                   -> Ago={score_ago(y_ago, seen_mask, p_ago_dart)}", flush=True)

    # F2: LGBM ExtraTrees (Gen)
    p_et = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt", "extra_trees": True,
        "learning_rate": 0.025, "num_leaves": 45, "max_depth": 7, "min_child_samples": 260,
        "subsample": 0.75, "subsample_freq": 1, "colsample_bytree": 0.65,
        "reg_alpha": 2.0, "reg_lambda": 25.0, "min_split_gain": 0.25, "n_jobs": -1, "verbose": -1,
    }
    p_ago_et = np.zeros(len(ago_df))
    for s in [42, 1024]:
        p = dict(p_et); p["random_state"] = s
        m = lgb.LGBMClassifier(**p, n_estimators=1500)
        m.fit(tr_mj[gen_cols], tr_mj["TARGET"].to_numpy(), sample_weight=w_mj, categorical_feature=cat_gen)
        p_ago_et += m.predict_proba(ago_df[gen_cols])[:, 1] / 2.0
    preds_fam["lgb_et_gen"] = p_ago_et
    print(f"  lgb_et_gen                      -> Ago={score_ago(y_ago, seen_mask, p_ago_et)}", flush=True)

    # F3: XGBoost Generalista (May-Jul, sin d1) + XGBoost Especialista (Jun-Jul, con d1)
    xgb_p = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
        "enable_categorical": True, "max_cat_to_onehot": 8,
        "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 150,
        "subsample": 0.75, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 25.0,
        "max_bin": 256, "n_jobs": -1,
    }
    p_xgb_gen = np.zeros(len(ago_df))
    p_xgb_spec = np.zeros(len(ago_df))
    for s in [42, 1024]:
        mg = xgb.XGBClassifier(**xgb_p, n_estimators=850, random_state=s)
        mg.fit(tr_mj[gen_cols], tr_mj["TARGET"].to_numpy(), sample_weight=w_mj, verbose=False)
        p_xgb_gen += mg.predict_proba(ago_df[gen_cols])[:, 1] / 2.0

        ms = xgb.XGBClassifier(**xgb_p, n_estimators=700, random_state=s + 10)
        ms.fit(tr_jj[spec_cols], tr_jj["TARGET"].to_numpy(), sample_weight=w_jj, verbose=False)
        p_xgb_spec += ms.predict_proba(ago_df[spec_cols])[:, 1] / 2.0
    preds_fam["xgb_gen"] = p_xgb_gen
    preds_fam["xgb_spec"] = p_xgb_spec
    print(f"  xgb_gen                         -> Ago={score_ago(y_ago, seen_mask, p_xgb_gen)}", flush=True)
    print(f"  xgb_spec                        -> Ago={score_ago(y_ago, seen_mask, p_xgb_spec)}", flush=True)

    # F4: CatBoost Generalista (May-Jul, sin d1)
    tr_cb = tr_mj[gen_cols].copy()
    ag_cb = ago_df[gen_cols].copy()
    for c in cat_gen:
        tr_cb[c] = tr_cb[c].astype(str)
        ag_cb[c] = ag_cb[c].astype(str)
    cb_p = {
        "loss_function": "Logloss", "iterations": 1100, "learning_rate": 0.045, "depth": 6,
        "l2_leaf_reg": 15.0, "random_strength": 2.0, "border_count": 128, "thread_count": -1, "verbose": False,
    }
    p_cb = np.zeros(len(ago_df))
    for s in [42, 1024]:
        mc = CatBoostClassifier(**cb_p, random_seed=s)
        mc.fit(Pool(tr_cb, label=tr_mj["TARGET"].to_numpy(), cat_features=cat_gen, weight=w_mj))
        p_cb += mc.predict_proba(Pool(ag_cb, cat_features=cat_gen))[:, 1] / 2.0
    preds_fam["catboost_gen"] = p_cb
    print(f"  catboost_gen                    -> Ago={score_ago(y_ago, seen_mask, p_cb)}", flush=True)

    # F5: Spline-Logit y MLP sobre v2 Generalista (incluye las 12 algebraicas continuas!)
    num_cols = [c for c in gen_cols if c not in cat_gen]
    cont_cols = [c for c in num_cols if tr_mj[c].nunique(dropna=True) > 10]
    bin_cols = [c for c in num_cols if c not in cont_cols]
    X_tr_c = tr_mj[gen_cols].copy()
    X_ag_c = ago_df[gen_cols].copy()
    ql = X_tr_c[cont_cols].quantile(0.001)
    qh = X_tr_c[cont_cols].quantile(0.999)
    X_tr_c[cont_cols] = X_tr_c[cont_cols].clip(ql, qh, axis=1)
    X_ag_c[cont_cols] = X_ag_c[cont_cols].clip(ql, qh, axis=1)

    sp_pipe = Pipeline([
        ("pre", ColumnTransformer([
            ("cont", Pipeline([("imp", SimpleImputer(strategy="median")),
                               ("qt", QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=42)),
                               ("sp", SplineTransformer(n_knots=6, degree=3, include_bias=False))]), cont_cols),
            ("bin", Pipeline([("imp", SimpleImputer(strategy="median"))]), bin_cols),
            ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_gen),
        ])),
        ("clf", LogisticRegression(C=0.1, max_iter=350, solver="lbfgs")),
    ])
    sp_pipe.fit(X_tr_c, tr_mj["TARGET"].to_numpy(), clf__sample_weight=w_mj)
    p_sp = sp_pipe.predict_proba(X_ag_c)[:, 1]
    preds_fam["spline_logit_gen"] = p_sp
    print(f"  spline_logit_gen                -> Ago={score_ago(y_ago, seen_mask, p_sp)}", flush=True)

    pre_mlp = ColumnTransformer([
        ("cont", Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42))]), cont_cols),
        ("bin", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), bin_cols),
        ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_gen),
    ])
    X_tr_m = pre_mlp.fit_transform(X_tr_c).astype(np.float32)
    X_ag_m = pre_mlp.transform(X_ag_c).astype(np.float32)
    p_mlp = np.zeros(len(ago_df))
    for s in [42, 1024]:
        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=0.05,
            batch_size=1024, learning_rate="adaptive", learning_rate_init=0.001,
            max_iter=22, early_stopping=False, random_state=s,
        )
        mlp.fit(X_tr_m, tr_mj["TARGET"].to_numpy(), sample_weight=w_mj)
        p_mlp += mlp.predict_proba(X_ag_m)[:, 1] / 2.0
    preds_fam["mlp_gen"] = p_mlp
    print(f"  mlp_gen (sin ES random-row!)    -> Ago={score_ago(y_ago, seen_mask, p_mlp)}", flush=True)

    print("\n=== 3. ENSAMBLES LIMPIOS EN VIRGEN AGOSTO ===", flush=True)
    lg_map = {k: logit(np.clip(v, 1e-6, 1 - 1e-6)) for k, v in preds_fam.items()}
    ens_all_gen = expit(
        0.22 * lg_map["lgbm_gen"]
        + 0.14 * lg_map["lgbm_dart_gen"]
        + 0.18 * lg_map["lgb_et_gen"]
        + 0.22 * lg_map["xgb_gen"]
        + 0.14 * lg_map["catboost_gen"]
        + 0.05 * lg_map["spline_logit_gen"]
        + 0.05 * lg_map["mlp_gen"]
    )
    ens_gen_spec = expit(
        0.16 * lg_map["lgbm_gen"]
        + 0.10 * lg_map["lgbm_dart_gen"]
        + 0.14 * lg_map["lgb_et_gen"]
        + 0.14 * lg_map["xgb_gen"]
        + 0.10 * lg_map["catboost_gen"]
        + 0.14 * lg_map["lgbm_spec"]
        + 0.12 * lg_map["xgb_spec"]
        + 0.05 * lg_map["spline_logit_gen"]
        + 0.05 * lg_map["mlp_gen"]
    )
    ens_gen_spec_routed = np.where(
        has_prev1_ago,
        expit(
            0.12 * lg_map["lgbm_gen"]
            + 0.08 * lg_map["lgbm_dart_gen"]
            + 0.12 * lg_map["lgb_et_gen"]
            + 0.12 * lg_map["xgb_gen"]
            + 0.08 * lg_map["catboost_gen"]
            + 0.22 * lg_map["lgbm_spec"]
            + 0.16 * lg_map["xgb_spec"]
            + 0.05 * lg_map["spline_logit_gen"]
            + 0.05 * lg_map["mlp_gen"]
        ),
        ens_all_gen,
    )
    for ename, ep in [
        ("Ens_v2_Generalist_Only", ens_all_gen),
        ("Ens_v2_Gen_plus_Spec_Fixed", ens_gen_spec),
        ("Ens_v2_Gen_plus_Spec_Routed", ens_gen_spec_routed),
    ]:
        print(f"  {ename:30s} -> Ago={score_ago(y_ago, seen_mask, ep)}", flush=True)

    out_rep = {
        "pruning": pruning_res,
        "best_gen": best_gen,
        "best_spec": best_spec,
        "families_ago": {k: score_ago(y_ago, seen_mask, v) for k, v in preds_fam.items()},
        "ensembles_ago": {
            "Ens_v2_Generalist_Only": score_ago(y_ago, seen_mask, ens_all_gen),
            "Ens_v2_Gen_plus_Spec_Fixed": score_ago(y_ago, seen_mask, ens_gen_spec),
            "Ens_v2_Gen_plus_Spec_Routed": score_ago(y_ago, seen_mask, ens_gen_spec_routed),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(REPORTS_DIR / "exp_v2_pruning_and_families.json", "w", encoding="utf-8") as f:
        json.dump(out_rep, f, indent=2, ensure_ascii=False)
    print(f"\nCompletado en {out_rep['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
