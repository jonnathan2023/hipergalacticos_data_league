"""Evaluacion 5-fold StratifiedGroupKFold (CLIENT_KEY v2 sin fugas) para Gen_108 y Spec_115."""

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


def main() -> None:
    t0 = time.time()
    df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups = json.load(f)
    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    domain2c = add_domain2c(df)
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    b1_alg_100 = [
        c for c in (groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"]
                    + groups["block2_cycle"] + groups["block2b_algebraic"])
        if c != "VOLATILITY_RATIO_6_12"
    ]
    gen_cols = b1_alg_100 + domain2c
    d1_clean7 = [c for c in groups["block3_panel_deltas"] if c not in UNSTABLE_DELTAS]
    spec_cols = gen_cols + d1_clean7

    params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])
    grp_codes, _ = pd.factorize(df["CLIENT_KEY"])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df[["TARGET"]], df["TARGET"], groups=grp_codes))

    y_all = df["TARGET"].to_numpy()
    fechas = df["FECHA"].values
    eval_months_all = {"2025-05-31", "2025-06-30", "2025-08-31"}
    eval_months_jj = {"2025-06-30", "2025-08-31"}

    # 1) Generalista 4M GKF
    oof_gen = np.zeros(len(df))
    iters_gen = []
    cat_gen = [c for c in CAT_COLS if c in gen_cols]
    for fi, (tr_i, va_i) in enumerate(splits):
        tr_f, va_f = df.iloc[tr_i], df.iloc[va_i]
        va_cl = va_f["FECHA"].isin(eval_months_all).to_numpy()
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
        p = dict(params); p["random_state"] = 42 + fi
        m = lgb.LGBMClassifier(**p, n_estimators=2000)
        m.fit(
            tr_f[gen_cols], tr_f["TARGET"].to_numpy(), sample_weight=w_tr,
            eval_set=[(va_f[gen_cols].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
            categorical_feature=cat_gen, callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_gen[va_i] = m.predict_proba(va_f[gen_cols])[:, 1]
        iters_gen.append(int(m.best_iteration_))

    # 2) Especialista Jun-Ago GKF (mismos folds para poder combinar OOF limpio en Jun y Ago!)
    oof_spec = np.full(len(df), np.nan)
    iters_spec = []
    cat_spec = [c for c in CAT_COLS if c in spec_cols]
    for fi, (tr_i, va_i) in enumerate(splits):
        tr_i_jj = tr_i[fechas[tr_i] != "2025-05-31"]
        va_i_jj = va_i[fechas[va_i] != "2025-05-31"]
        tr_f, va_f = df.iloc[tr_i_jj], df.iloc[va_i_jj]
        va_cl = va_f["FECHA"].isin(eval_months_jj).to_numpy()
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
        p = dict(params); p["random_state"] = 142 + fi
        m = lgb.LGBMClassifier(**p, n_estimators=2000)
        m.fit(
            tr_f[spec_cols], tr_f["TARGET"].to_numpy(), sample_weight=w_tr,
            eval_set=[(va_f[spec_cols].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
            categorical_feature=cat_spec, callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_spec[va_i_jj] = m.predict_proba(va_f[spec_cols])[:, 1]
        iters_spec.append(int(m.best_iteration_))

    gen_aucs = {dt: round(float(roc_auc_score(y_all[fechas == dt], oof_gen[fechas == dt])), 5) for dt in sorted(df["FECHA"].unique())}
    gen_clean = round(float(np.mean([gen_aucs[m] for m in sorted(eval_months_all)])), 5)

    spec_aucs = {dt: round(float(roc_auc_score(y_all[fechas == dt], oof_spec[fechas == dt])), 5) for dt in ["2025-06-30", "2025-07-31", "2025-08-31"]}
    # Dual OOF en Jun y Ago (donde has_prev_1m causal existe por CLIENT_KEY en t-1): 40% Gen + 60% Spec si tiene t-1
    from scipy.special import expit, logit
    has_prev1 = np.zeros(len(df), dtype=bool)
    keys_by_m = {m_idx: set(df.loc[df["m_idx"] == m_idx, "CLIENT_KEY"].unique()) for m_idx in [0, 1, 2]}
    m_vals = df["m_idx"].to_numpy()
    ck_vals = df["CLIENT_KEY"].to_numpy()
    for i in range(len(df)):
        if m_vals[i] > 0:
            has_prev1[i] = ck_vals[i] in keys_by_m[m_vals[i] - 1]

    dual_aucs = {"2025-05-31": gen_aucs["2025-05-31"]}
    for dt in ["2025-06-30", "2025-08-31"]:
        msk = fechas == dt
        lg_g = logit(np.clip(oof_gen[msk], 1e-6, 1 - 1e-6))
        lg_s = logit(np.clip(oof_spec[msk], 1e-6, 1 - 1e-6))
        p_dual = np.where(has_prev1[msk], expit(0.4 * lg_g + 0.6 * lg_s), oof_gen[msk])
        dual_aucs[dt] = round(float(roc_auc_score(y_all[msk], p_dual)), 5)
    dual_clean = round(float(np.mean([dual_aucs[m] for m in sorted(eval_months_all)])), 5)

    out = {
        "gen_108_4m_gkf": {"clean_mean": gen_clean, "month_aucs": gen_aucs, "med_iter": int(np.median(iters_gen))},
        "spec_115_3m_gkf": {"month_aucs": spec_aucs, "med_iter": int(np.median(iters_spec))},
        "dual_routed_gkf": {"clean_mean": dual_clean, "month_aucs": dual_aucs},
        "seconds": round(time.time() - t0, 1),
    }
    with open(REPORTS_DIR / "eval_v2_gkf_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
