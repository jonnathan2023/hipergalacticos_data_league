"""Disciplined LightGBM + CatBoost multi-variant pipeline for Data League 2026 - Reto 1.

Owned by @model_lgbm. Produces:
- outputs/oof_lgbm.npy          (68,514 Standard OOT Aug predictions, aligned to val_idx)
- outputs/oof_lgbm_disjoint.npy (68,514 5-fold Client-Disjoint OOT Aug predictions, zero y_Jul leakage)
- outputs/test_lgbm.npy         (68,248 Sep test predictions, aligned to prueba.csv / plantilla_envio.csv)
- outputs/oof_catboost.npy / oof_catboost_disjoint.npy / test_catboost.npy (if CatBoost enabled)
- outputs/lgbm_metrics.json

Anti-leakage design:
1. Never uses lag_TARGET (y_Jul overlaps Aug/Sep with 0.824 AUC).
2. Excludes within-FECHA discrete rank features (tie shifts leak July 28.4% spike).
3. Selects features & stopping rounds on 5-fold Client-Disjoint OOT Aug (GroupKFold on
   PSEUDO_CLIENT_ID: train pre-Aug on 4 folds, evaluate Aug on 5th fold) so trees cannot
   memorize individual July clients.
4. Combines three complementary LightGBM regimes:
   - LGB_Reg (May-Jul -> Aug / May-Aug -> Sep, 94 pruned domain features)
   - LGB_ExtraTrees (May-Jul -> Aug / May-Aug -> Sep, randomized splits for low variance)
   - LGB_Lag1_Panel (Jun+Jul -> Aug / Jun+Jul+Aug -> Sep, adding 12 lag-1 client feature
     deltas/ratios where all train/val/test months have ~83-84% panel coverage)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (
    DATE_COL,
    OUTPUTS_DIR,
    TARGET_COL,
    clean_base_features,
    get_oot_split,
    load_raw_data,
)

# 94 features selected via 5-fold Client-Disjoint OOT permutation importance (perm_drop > 5e-6)
SELECTED_FEATURES: list[str] = [
    "NROENT_DIR_CONSUMO_RCC_3M",
    "PROM_INC_TO_INCOME",
    "PROM_INC_TO_RCC",
    "CARD_TO_PROM_INC_RCC",
    "DESEM_PER_ACTIVE_MONTH",
    "AGE_AT_SF_START",
    "SALDO_CONVENIO_PROM_RCC_ULT12M",
    "RATIOSALDO_RCC_3M",
    "ENT_RECENT_DELTA_PROXY",
    "TICKET_TO_PROM_INC_RCC",
    "MTOUSO_TARJETA_RCC",
    "DESEM_FREQ_60M",
    "INGRESO",
    "TASA_MIN_ENT",
    "SALDO_TO_MONTO_DESEM",
    "CONVENIO_SHARE_RCC",
    "TASA_MAXIMA_ACTUAL_ENT",
    "DTI_ENT",
    "ANTIGUEDAD_SF_CAPPED",
    "PEOR_ATRASO_RCC",
    "ESTADO_CIVIL",
    "SOW_ENT",
    "MORTGAGE_OTHER_DEBT_EST",
    "IMPLIED_EXT_SALDO_SOW",
    "MESES_PENDIENTES_MAX",
    "SALDO_VIG_TO_MEAN_6M",
    "AVG_CARD_PER_ENTITY",
    "CMAC_TREND",
    "CONSUMO3M_ENTITY_RATIO",
    "CONSUMO_SHARE_RCC",
    "TASA_MAX_ENT",
    "NROENT_TOT_RCC",
    "RCC_GROWTH_AMOUNT",
    "AVANCE_MONTO_MAX",
    "AVG_DEBT_PER_ENTITY",
    "EDAD",
    "SOW_DISCREPANCY",
    "CONSUMO_3M_TO_INCOME",
    "SALDO_VIG_TO_MEAN_12M",
    "MONTO_DESEMBOLSADO_ENT",
    "ELAPSED_TERM_FRAC",
    "PLAZO_MESES_MIN_ORI",
    "NROENT_USO_TARJ_RCC",
    "MEAN_6M_TO_12M",
    "IMPLIED_DISB_COUNT_TOTAL",
    "TICKET_TO_INCOME",
    "PAID_DOWN_AMOUNT_EST",
    "SALDO_COEF_VAR_ENT_ULT24M",
    "RATIO_SALDO_VIG_TO_RCC",
    "SALDO_STDDEV_ENT_ULT6M",
    "EXT_SALDO_RCC_POS",
    "SALDO_COEF_VAR_ENT_ULT6M",
    "CV_DIFF_6M_12M",
    "SALDO_CMAC_ENTRE_SALDOTOT_3M",
    "PLAZO_PROM_MESES_ENT",
    "TASA_SPREAD_ENT",
    "SALDO_STDDEV_ENT_ULT12M",
    "CARD_SHARE_OF_CONSUMO",
    "TOTAL_TERM_EST",
    "NRO_MESES_ACTIVO_ENT_ULT60M",
    "CARD_TO_INCOME",
    "PAYMENT_TO_INCOME",
    "MESES_VIG_CREORI_MIN",
    "NRO_DESEMBOLSOS_ENT_ULT60M",
    "SALDO_TO_TICKET",
    "SALDO_VIGENTE",
    "REMAINING_TERM_RATIO",
    "PROM_INC_RCC_ULT60M",
    "SALDO_ACCEL_6M",
    "GENERO",
    "CV_RATIO_6M_24M",
    "IMPLIED_MEAN_SALDO_6M",
    "TIPO_VIVIENDA",
    "SALDO_CMAC_ENTRE_SALDOTOT",
    "SALDO_COEF_VAR_ENT_ULTTOTAL",
    "AVANCE_DIFF",
    "IMPLIED_ENT_SALDO_SOW",
    "EXT_DEBT_PER_OTHER_ENT",
    "PEOR_CALIF_ORD",
    "SALDO_VIG_TO_MEAN_24M",
    "SALDO_CONSUMO_PROM_RCC_ULT3M",
    "DTI_EXT",
    "PLAZO_MIN_ORI_MESES",
    "EXT_SALDO_RCC",
    "ANTIGUEDAD_PRIMER_DESEM_ENT",
    "SALDO_PER_CREDIT_ENT",
    "STDDEV_RATIO_6M_24M",
    "NON_CARD_CONSUMO_3M",
    "DTI_RCC",
    "NRO_CREDITOS_ACTUAL_ENT",
    "TENURE_SPAN_ENT",
    "IMPLIED_MEAN_SALDO_24M",
    "ACTIVE_DENSITY_60M",
    "NRO_PRODUCTOS_ENT_ULTTOTAL",
]

# 12 leak-free 1-month lagged feature deltas/ratios for the Jun+Jul / Jun+Jul+Aug panel regime
LAG1_FEATURES: list[str] = [
    "DELTA_1M_SALDO_VIGENTE",
    "DELTA_1M_SOW_ENT",
    "DELTA_1M_SALCAP_TOT_RCC",
    "DELTA_1M_NROENT_DIR_CONSUMO_RCC_3M",
    "DELTA_1M_MTOUSO_TARJETA_RCC",
    "DELTA_1M_RATIOSALDO_RCC_3M",
    "DELTA_1M_SALDO_CONSUMO_PROM_RCC_ULT3M",
    "DELTA_1M_NROENT_USO_TARJ_RCC",
    "DELTA_1M_AVANCE_MONTO_MAX",
    "RATIO_1M_SALDO_VIGENTE",
    "RATIO_1M_SALCAP_TOT_RCC",
    "RATIO_1M_MTOUSO_TARJ",
]

CAT_FEATURES_USED: list[str] = ["ESTADO_CIVIL", "GENERO", "TIPO_VIVIENDA"]

LGBM_ENSEMBLE_WEIGHTS = {"lgb_reg": 0.40, "lgb_et": 0.00, "lgb_lag1": 0.60}
CB_ENSEMBLE_WEIGHTS = {"cb_mj": 0.35, "cb_lag1": 0.65}


def build_lgbm_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute leak-free domain features and 1-month lagged feature deltas across May-Sep."""
    n_tr = len(train_df)
    cat_dtypes = {c: train_df[c].dtype for c in train_df.select_dtypes("category").columns}
    df_all = pd.concat([train_df, test_df], axis=0, ignore_index=True)

    # Remove Oracle MONTHS_BETWEEN 30-day vs 31-day decimal fingerprint (cuts Aug-vs-Sep drift)
    df_all["MESES_VIG_CREORI_MIN"] = np.floor(df_all["MESES_VIG_CREORI_MIN"])
    df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"] = np.floor(df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"])

    new_cols: dict[str, np.ndarray | pd.Series] = {}

    # 1. Reconstructed ENT historical balance means via STDDEV / COEF_VAR
    for w, std_c, cv_c in [
        ("6M", "SALDO_STDDEV_ENT_ULT6M", "SALDO_COEF_VAR_ENT_ULT6M"),
        ("12M", "SALDO_STDDEV_ENT_ULT12M", "SALDO_COEF_VAR_ENT_ULT12M"),
        ("24M", "SALDO_STDDEV_ENT_ULT24M", "SALDO_COEF_VAR_ENT_ULT24M"),
    ]:
        new_cols[f"IMPLIED_MEAN_SALDO_{w}"] = np.where(
            df_all[cv_c] > 1e-6, df_all[std_c] / df_all[cv_c], df_all["SALDO_VIGENTE"]
        )
    new_cols["SALDO_VIG_TO_MEAN_6M"] = df_all["SALDO_VIGENTE"] / (new_cols["IMPLIED_MEAN_SALDO_6M"] + 1.0)
    new_cols["SALDO_VIG_TO_MEAN_12M"] = df_all["SALDO_VIGENTE"] / (new_cols["IMPLIED_MEAN_SALDO_12M"] + 1.0)
    new_cols["SALDO_VIG_TO_MEAN_24M"] = df_all["SALDO_VIGENTE"] / (new_cols["IMPLIED_MEAN_SALDO_24M"] + 1.0)
    new_cols["MEAN_6M_TO_12M"] = new_cols["IMPLIED_MEAN_SALDO_6M"] / (new_cols["IMPLIED_MEAN_SALDO_12M"] + 1.0)
    new_cols["SALDO_ACCEL_6M"] = (df_all["SALDO_VIGENTE"] - new_cols["IMPLIED_MEAN_SALDO_6M"]) / (
        new_cols["IMPLIED_MEAN_SALDO_12M"] + 100.0
    )
    new_cols["STDDEV_RATIO_6M_24M"] = df_all["SALDO_STDDEV_ENT_ULT6M"] / (df_all["SALDO_STDDEV_ENT_ULT24M"] + 1.0)
    new_cols["CV_RATIO_6M_24M"] = df_all["SALDO_COEF_VAR_ENT_ULT6M"] / (df_all["SALDO_COEF_VAR_ENT_ULT24M"] + 0.01)
    new_cols["CV_DIFF_6M_12M"] = df_all["SALDO_COEF_VAR_ENT_ULT6M"] - df_all["SALDO_COEF_VAR_ENT_ULT12M"]

    # 2. _ENT vs _RCC external debt decomposition & credit appetite
    new_cols["EXT_SALDO_RCC"] = df_all["SALCAP_TOT_RCC"] - df_all["SALDO_VIGENTE"]
    new_cols["EXT_SALDO_RCC_POS"] = np.maximum(new_cols["EXT_SALDO_RCC"], 0.0)
    new_cols["IMPLIED_EXT_SALDO_SOW"] = df_all["SALCAP_TOT_RCC"] * (1.0 - df_all["SOW_ENT"] / 100.0)
    new_cols["IMPLIED_ENT_SALDO_SOW"] = df_all["SALCAP_TOT_RCC"] * (df_all["SOW_ENT"] / 100.0)
    new_cols["ENT_RECENT_DELTA_PROXY"] = df_all["SALDO_VIGENTE"] - new_cols["IMPLIED_ENT_SALDO_SOW"]
    new_cols["RATIO_SALDO_VIG_TO_RCC"] = df_all["SALDO_VIGENTE"] / (df_all["SALCAP_TOT_RCC"] + 1.0)
    new_cols["SOW_DISCREPANCY"] = new_cols["RATIO_SALDO_VIG_TO_RCC"] * 100.0 - df_all["SOW_ENT"]
    new_cols["CARD_SHARE_OF_CONSUMO"] = df_all["MTOUSO_TARJETA_RCC"] / (df_all["SALDO_CONSUMO_PROM_RCC_ULT3M"] + 1.0)
    new_cols["NON_CARD_CONSUMO_3M"] = df_all["SALDO_CONSUMO_PROM_RCC_ULT3M"] - df_all["MTOUSO_TARJETA_RCC"]
    new_cols["CONVENIO_SHARE_RCC"] = df_all["SALDO_CONVENIO_PROM_RCC_ULT12M"] / (df_all["SALCAP_TOT_RCC"] + 1.0)
    new_cols["AVG_DEBT_PER_ENTITY"] = df_all["SALCAP_TOT_RCC"] / np.maximum(df_all["NROENT_TOT_RCC"], 1.0)
    new_cols["AVG_CARD_PER_ENTITY"] = df_all["MTOUSO_TARJETA_RCC"] / np.maximum(df_all["NROENT_USO_TARJ_RCC"], 1.0)
    new_cols["CONSUMO3M_ENTITY_RATIO"] = df_all["NROENT_DIR_CONSUMO_RCC_3M"] / np.maximum(df_all["NROENT_TOT_RCC"], 1.0)
    new_cols["CMAC_TREND"] = df_all["SALDO_CMAC_ENTRE_SALDOTOT"] - df_all["SALDO_CMAC_ENTRE_SALDOTOT_3M"]
    new_cols["RCC_GROWTH_AMOUNT"] = df_all["SALCAP_TOT_RCC"] * (df_all["RATIOSALDO_RCC_3M"] / 100.0 - 1.0)
    new_cols["CONSUMO_SHARE_RCC"] = df_all["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (df_all["SALCAP_TOT_RCC"] + 1.0)
    new_cols["MORTGAGE_OTHER_DEBT_EST"] = np.maximum(
        df_all["SALCAP_TOT_RCC"] - df_all["SALDO_CONSUMO_PROM_RCC_ULT3M"] - df_all["SALDO_CONVENIO_PROM_RCC_ULT12M"],
        0.0,
    )
    new_cols["EXT_DEBT_PER_OTHER_ENT"] = new_cols["EXT_SALDO_RCC_POS"] / np.maximum(df_all["NROENT_TOT_RCC"] - 1.0, 1.0)

    # 3. Debt-to-Income & Affordability
    new_cols["DTI_RCC"] = df_all["SALCAP_TOT_RCC"] / (df_all["INGRESO"] + 1.0)
    new_cols["DTI_ENT"] = df_all["SALDO_VIGENTE"] / (df_all["INGRESO"] + 1.0)
    new_cols["DTI_EXT"] = new_cols["EXT_SALDO_RCC_POS"] / (df_all["INGRESO"] + 1.0)
    new_cols["CARD_TO_INCOME"] = df_all["MTOUSO_TARJETA_RCC"] / (df_all["INGRESO"] + 1.0)
    new_cols["CONSUMO_3M_TO_INCOME"] = df_all["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (df_all["INGRESO"] + 1.0)
    new_cols["TICKET_TO_INCOME"] = df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] / (df_all["INGRESO"] + 1.0)
    new_cols["PROM_INC_TO_INCOME"] = df_all["PROM_INC_RCC_ULT60M"] / (df_all["INGRESO"] + 1.0)
    new_cols["PROM_INC_TO_RCC"] = df_all["PROM_INC_RCC_ULT60M"] / (df_all["SALCAP_TOT_RCC"] + 1.0)
    new_cols["CARD_TO_PROM_INC_RCC"] = df_all["MTOUSO_TARJETA_RCC"] / (df_all["PROM_INC_RCC_ULT60M"] + 1.0)
    est_payment = df_all["SALDO_VIGENTE"] / np.maximum(df_all["MESES_PENDIENTES_MAX"], 1.0)
    new_cols["PAYMENT_TO_INCOME"] = est_payment / (df_all["INGRESO"] + 1.0)

    # 4. Amortization, Disbursement Velocity & Rate/Tenure Structure
    new_cols["PLAZO_MIN_ORI_MESES"] = df_all["PLAZO_MESES_MIN_ORI"] / 30.4375
    new_cols["AVANCE_DIFF"] = df_all["AVANCE_MONTO_MAX"] - df_all["AVANCE_CUO_TOT"]
    new_cols["REMAINING_TERM_RATIO"] = df_all["MESES_PENDIENTES_MAX"] / np.maximum(
        df_all["MESES_PENDIENTES_MAX"] + df_all["NRO_CUO_PAG_MIN"], 1.0
    )
    new_cols["TOTAL_TERM_EST"] = df_all["MESES_PENDIENTES_MAX"] + df_all["NRO_CUO_PAG_MIN"]
    new_cols["IMPLIED_DISB_COUNT_TOTAL"] = df_all["MONTO_DESEMBOLSADO_ENT"] / (
        df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] + 1.0
    )
    new_cols["DESEM_PER_ACTIVE_MONTH"] = df_all["NRO_DESEMBOLSOS_ENT_ULT60M"] / np.maximum(
        df_all["NRO_MESES_ACTIVO_ENT_ULT60M"], 1.0
    )
    new_cols["DESEM_FREQ_60M"] = df_all["NRO_DESEMBOLSOS_ENT_ULT60M"] / np.maximum(
        np.minimum(df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"], 60.0), 1.0
    )
    new_cols["ACTIVE_DENSITY_60M"] = df_all["NRO_MESES_ACTIVO_ENT_ULT60M"] / np.maximum(
        np.minimum(df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"], 60.0), 1.0
    )
    new_cols["SALDO_TO_MONTO_DESEM"] = df_all["SALDO_VIGENTE"] / (df_all["MONTO_DESEMBOLSADO_ENT"] + 1.0)
    new_cols["SALDO_TO_TICKET"] = df_all["SALDO_VIGENTE"] / (df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] + 1.0)
    new_cols["TICKET_TO_PROM_INC_RCC"] = df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] / (
        df_all["PROM_INC_RCC_ULT60M"] + 1.0
    )
    new_cols["SALDO_PER_CREDIT_ENT"] = df_all["SALDO_VIGENTE"] / np.maximum(df_all["NRO_CREDITOS_ACTUAL_ENT"], 1.0)
    orig_principal = df_all["SALDO_VIGENTE"] / np.maximum(1.0 - df_all["AVANCE_MONTO_MAX"] / 100.0, 0.05)
    new_cols["PAID_DOWN_AMOUNT_EST"] = np.maximum(orig_principal - df_all["SALDO_VIGENTE"], 0.0)
    new_cols["TENURE_SPAN_ENT"] = df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"] - df_all["MESES_VIG_CREORI_MIN"]
    new_cols["ELAPSED_TERM_FRAC"] = df_all["MESES_VIG_CREORI_MIN"] / np.maximum(new_cols["PLAZO_MIN_ORI_MESES"], 1.0)
    new_cols["AGE_AT_SF_START"] = df_all["EDAD"] - df_all["ANTIGUEDAD_SF_CAPPED"] / 12.0
    new_cols["TASA_SPREAD_ENT"] = df_all["TASA_MAX_ENT"] - df_all["TASA_MIN_ENT"]

    # 5. Leak-free 1-month lagged feature deltas/ratios (only uses t-1 non-target features)
    lag_src_cols = [
        "SALDO_VIGENTE",
        "SOW_ENT",
        "SALCAP_TOT_RCC",
        "NROENT_DIR_CONSUMO_RCC_3M",
        "MTOUSO_TARJETA_RCC",
        "RATIOSALDO_RCC_3M",
        "SALDO_CONSUMO_PROM_RCC_ULT3M",
        "NROENT_USO_TARJ_RCC",
        "AVANCE_MONTO_MAX",
    ]
    cnts = df_all.groupby([DATE_COL, "PSEUDO_CLIENT_ID"])[DATE_COL].transform("count")
    uniq_df = df_all.loc[cnts == 1, ["MONTH_IDX", "PSEUDO_CLIENT_ID"] + lag_src_cols].copy()
    uniq_df["NEXT_MONTH_IDX"] = uniq_df["MONTH_IDX"] + 1
    uniq_df = uniq_df.drop(columns=["MONTH_IDX"]).rename(columns={c: f"LAG1_{c}" for c in lag_src_cols})
    merged = df_all[["MONTH_IDX", "PSEUDO_CLIENT_ID"]].merge(
        uniq_df,
        left_on=["MONTH_IDX", "PSEUDO_CLIENT_ID"],
        right_on=["NEXT_MONTH_IDX", "PSEUDO_CLIENT_ID"],
        how="left",
    )
    for c in lag_src_cols:
        new_cols[f"DELTA_1M_{c}"] = df_all[c].values - merged[f"LAG1_{c}"].values
    new_cols["RATIO_1M_SALDO_VIGENTE"] = df_all["SALDO_VIGENTE"].values / (merged["LAG1_SALDO_VIGENTE"].values + 10.0)
    new_cols["RATIO_1M_SALCAP_TOT_RCC"] = df_all["SALCAP_TOT_RCC"].values / (merged["LAG1_SALCAP_TOT_RCC"].values + 10.0)
    new_cols["RATIO_1M_MTOUSO_TARJ"] = (df_all["MTOUSO_TARJETA_RCC"].values + 10.0) / (
        merged["LAG1_MTOUSO_TARJETA_RCC"].values + 10.0
    )

    df_all = pd.concat([df_all, pd.DataFrame(new_cols, index=df_all.index)], axis=1)
    tr_out = df_all.iloc[:n_tr].copy()
    te_out = df_all.iloc[n_tr:].drop(columns=[TARGET_COL], errors="ignore").reset_index(drop=True)
    for c, dt in cat_dtypes.items():
        tr_out[c] = tr_out[c].astype(dt)
        te_out[c] = te_out[c].astype(dt)
    return tr_out, te_out


def _fit_predict_lgbm_multiseed(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    eval_dfs: list[pd.DataFrame],
    params: dict,
    num_boost_round: int,
    seeds: list[int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Train LightGBM across multiple seeds and return averaged train and eval predictions."""
    pred_tr = np.zeros(len(X_tr), dtype=np.float64)
    preds_eval = [np.zeros(len(df), dtype=np.float64) for df in eval_dfs]
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    for s in seeds:
        p = {**params, "random_state": s}
        model = lgb.train(p, dtrain, num_boost_round=num_boost_round)
        pred_tr += model.predict(X_tr) / len(seeds)
        for i, df in enumerate(eval_dfs):
            preds_eval[i] += model.predict(df) / len(seeds)
    return pred_tr, preds_eval


def run_lgbm_variant(
    name: str,
    tr_fe: pd.DataFrame,
    te_fe: pd.DataFrame,
    feat_cols: list[str],
    params: dict,
    oot_rounds: int,
    test_rounds: int,
    oot_months: set[str],
    test_months: set[str],
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
    val_idx: np.ndarray,
    aug_unseen_mask: np.ndarray,
    oot_seeds: list[int],
    test_seeds: list[int],
) -> dict[str, object]:
    """Run Disjoint 5-fold OOT, Standard OOT, and Full Sep Test for one LightGBM variant."""
    t0 = time.time()
    fechas = tr_fe[DATE_COL].values
    y_all = tr_fe[TARGET_COL].values
    y_aug = y_all[val_idx]

    # Map global row index inside Aug to [0, len(val_idx)-1]
    aug_pos = np.full(len(tr_fe), -1, dtype=np.int64)
    aug_pos[val_idx] = np.arange(len(val_idx))

    # 1. 5-fold Client-Disjoint OOT Aug
    oof_disj = np.zeros(len(val_idx), dtype=np.float64)
    for ti, vi_aug in fold_splits:
        ti_sub = ti[np.isin(fechas[ti], list(oot_months))]
        _, [p_fold] = _fit_predict_lgbm_multiseed(
            tr_fe.iloc[ti_sub][feat_cols],
            y_all[ti_sub],
            [tr_fe.iloc[vi_aug][feat_cols]],
            params,
            oot_rounds,
            oot_seeds,
        )
        oof_disj[aug_pos[vi_aug]] = p_fold
    disj_auc = float(roc_auc_score(y_aug, oof_disj))

    # 2. Standard OOT (all pre-Aug rows in oot_months -> Aug val_idx)
    std_tr_idx = np.flatnonzero(np.isin(fechas, list(oot_months)))
    pred_tr_std, [oof_std] = _fit_predict_lgbm_multiseed(
        tr_fe.iloc[std_tr_idx][feat_cols],
        y_all[std_tr_idx],
        [tr_fe.iloc[val_idx][feat_cols]],
        params,
        oot_rounds,
        oot_seeds,
    )
    tr_auc = float(roc_auc_score(y_all[std_tr_idx], pred_tr_std))
    std_auc = float(roc_auc_score(y_aug, oof_std))
    uns_auc = float(roc_auc_score(y_aug[aug_unseen_mask], oof_std[aug_unseen_mask]))

    # 3. Full Test Model (test_months -> Sep prueba)
    full_tr_idx = np.flatnonzero(np.isin(fechas, list(test_months)))
    pred_tr_full, [pred_test] = _fit_predict_lgbm_multiseed(
        tr_fe.iloc[full_tr_idx][feat_cols],
        y_all[full_tr_idx],
        [te_fe[feat_cols]],
        params,
        test_rounds,
        test_seeds,
    )
    full_tr_auc = float(roc_auc_score(y_all[full_tr_idx], pred_tr_full))

    elapsed = time.time() - t0
    print(
        f"[{name:12s}] n={len(feat_cols):3d} r={oot_rounds}/{test_rounds} | "
        f"DisjOOT={disj_auc:.5f} | StdOOT={std_auc:.5f} | Unseen={uns_auc:.5f} | "
        f"Train={tr_auc:.5f} | Gap(Tr-Disj)={tr_auc - disj_auc:+.4f} ({elapsed:.1f}s)"
    )
    return {
        "disj": oof_disj,
        "std": oof_std,
        "test": pred_test,
        "metrics": {
            "disjoint_oot_auc": disj_auc,
            "standard_oot_auc": std_auc,
            "unseen_oot_auc": uns_auc,
            "oot_train_auc": tr_auc,
            "train_disjoint_gap": tr_auc - disj_auc,
            "full_train_auc": full_tr_auc,
            "oot_rounds": oot_rounds,
            "test_rounds": test_rounds,
            "n_features": len(feat_cols),
        },
    }


def run_catboost_variant(
    name: str,
    tr_cb: pd.DataFrame,
    te_cb: pd.DataFrame,
    feat_cols: list[str],
    cb_params: dict,
    oot_rounds: int,
    test_rounds: int,
    oot_months: set[str],
    test_months: set[str],
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
    val_idx: np.ndarray,
    aug_unseen_mask: np.ndarray,
    oot_seeds: list[int],
    test_seeds: list[int],
) -> dict[str, object]:
    """Run Disjoint 5-fold OOT, Standard OOT, and Full Sep Test for one CatBoost variant."""
    from catboost import CatBoostClassifier, Pool

    t0 = time.time()
    fechas = tr_cb[DATE_COL].values
    y_all = tr_cb[TARGET_COL].values
    y_aug = y_all[val_idx]
    cat_cols = [c for c in CAT_FEATURES_USED if c in feat_cols]

    aug_pos = np.full(len(tr_cb), -1, dtype=np.int64)
    aug_pos[val_idx] = np.arange(len(val_idx))

    def _fit_cb_seeds(tr_idx: np.ndarray, eval_df: pd.DataFrame, rounds: int, seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
        tr_pool = Pool(tr_cb.iloc[tr_idx][feat_cols], label=y_all[tr_idx], cat_features=cat_cols)
        ev_pool = Pool(eval_df[feat_cols], cat_features=cat_cols)
        p_tr = np.zeros(len(tr_idx), dtype=np.float64)
        p_ev = np.zeros(len(eval_df), dtype=np.float64)
        for s in seeds:
            m = CatBoostClassifier(**{**cb_params, "iterations": rounds, "random_seed": s})
            m.fit(tr_pool, verbose=False)
            p_tr += m.predict_proba(tr_pool)[:, 1] / len(seeds)
            p_ev += m.predict_proba(ev_pool)[:, 1] / len(seeds)
        return p_tr, p_ev

    oof_disj = np.zeros(len(val_idx), dtype=np.float64)
    for ti, vi_aug in fold_splits:
        ti_sub = ti[np.isin(fechas[ti], list(oot_months))]
        _, p_fold = _fit_cb_seeds(ti_sub, tr_cb.iloc[vi_aug], oot_rounds, [42])
        oof_disj[aug_pos[vi_aug]] = p_fold
    disj_auc = float(roc_auc_score(y_aug, oof_disj))

    std_tr_idx = np.flatnonzero(np.isin(fechas, list(oot_months)))
    pred_tr_std, oof_std = _fit_cb_seeds(std_tr_idx, tr_cb.iloc[val_idx], oot_rounds, oot_seeds)
    tr_auc = float(roc_auc_score(y_all[std_tr_idx], pred_tr_std))
    std_auc = float(roc_auc_score(y_aug, oof_std))
    uns_auc = float(roc_auc_score(y_aug[aug_unseen_mask], oof_std[aug_unseen_mask]))

    full_tr_idx = np.flatnonzero(np.isin(fechas, list(test_months)))
    pred_tr_full, pred_test = _fit_cb_seeds(full_tr_idx, te_cb, test_rounds, test_seeds)
    full_tr_auc = float(roc_auc_score(y_all[full_tr_idx], pred_tr_full))

    elapsed = time.time() - t0
    print(
        f"[{name:12s}] n={len(feat_cols):3d} r={oot_rounds}/{test_rounds} | "
        f"DisjOOT={disj_auc:.5f} | StdOOT={std_auc:.5f} | Unseen={uns_auc:.5f} | "
        f"Train={tr_auc:.5f} | Gap(Tr-Disj)={tr_auc - disj_auc:+.4f} ({elapsed:.1f}s)"
    )
    return {
        "disj": oof_disj,
        "std": oof_std,
        "test": pred_test,
        "metrics": {
            "disjoint_oot_auc": disj_auc,
            "standard_oot_auc": std_auc,
            "unseen_oot_auc": uns_auc,
            "oot_train_auc": tr_auc,
            "train_disjoint_gap": tr_auc - disj_auc,
            "full_train_auc": full_tr_auc,
            "oot_rounds": oot_rounds,
            "test_rounds": test_rounds,
            "n_features": len(feat_cols),
        },
    }


def _validate_and_save(path: Path, arr: np.ndarray, expected_len: int) -> None:
    arr = np.asarray(arr, dtype=np.float64)
    assert arr.shape == (expected_len,), f"Shape mismatch for {path}: {arr.shape} != ({expected_len},)"
    assert np.isfinite(arr).all(), f"Non-finite values in {path}"
    assert (arr >= 0.0).all() and (arr <= 1.0).all(), f"Out-of-bounds probabilities in {path}"
    np.save(path, arr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM & CatBoost pipeline for Reto 1.")
    parser.add_argument("--skip-catboost", action="store_true", help="Skip CatBoost companion models.")
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    tr_raw, te_raw, _ = load_raw_data()
    tr, te = clean_base_features(tr_raw, te_raw, cat_mode="category")
    tr_fe, te_fe = build_lgbm_features(tr, te)

    fechas = tr_fe[DATE_COL].values
    oot_split = get_oot_split(tr_fe, july_weight=1.0, exclude_july=False)
    val_idx = oot_split["val_idx"]
    y_aug = tr_fe.iloc[val_idx][TARGET_COL].values

    pre_aug_clients = set(tr_fe.loc[fechas < "2025-08-31", "PSEUDO_CLIENT_ID"].values)
    aug_unseen_mask = ~tr_fe.iloc[val_idx]["PSEUDO_CLIENT_ID"].isin(pre_aug_clients).values

    gkf = GroupKFold(n_splits=5)
    fold_splits = [
        (ti, vi[fechas[vi] == "2025-08-31"])
        for ti, vi in gkf.split(tr_fe, tr_fe[TARGET_COL], tr_fe["PSEUDO_CLIENT_ID"])
    ]

    may_jul = {"2025-05-31", "2025-06-30", "2025-07-31"}
    may_aug = may_jul | {"2025-08-31"}
    jun_jul = {"2025-06-30", "2025-07-31"}
    jun_aug = jun_jul | {"2025-08-31"}

    base_lgb = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.035,
        "subsample_freq": 1,
        "n_jobs": 8,
        "verbose": -1,
    }
    oot_seeds = [42, 1337, 2025]
    test_seeds = [42, 1337, 2025, 777, 999]

    print("=== Training 3-Variant LightGBM Pipeline ===")
    lgb_variants = {
        "lgb_reg": run_lgbm_variant(
            "LGB_Reg",
            tr_fe,
            te_fe,
            SELECTED_FEATURES,
            {
                **base_lgb,
                "learning_rate": 0.02,
                "num_leaves": 35,
                "max_depth": 6,
                "min_child_samples": 220,
                "colsample_bytree": 0.50,
                "subsample": 0.75,
                "reg_alpha": 5.0,
                "reg_lambda": 25.0,
            },
            oot_rounds=1200,
            test_rounds=1300,
            oot_months=may_jul,
            test_months=may_aug,
            fold_splits=fold_splits,
            val_idx=val_idx,
            aug_unseen_mask=aug_unseen_mask,
            oot_seeds=oot_seeds,
            test_seeds=test_seeds,
        ),
        "lgb_et": run_lgbm_variant(
            "LGB_ET",
            tr_fe,
            te_fe,
            SELECTED_FEATURES,
            {
                **base_lgb,
                "extra_trees": True,
                "num_leaves": 24,
                "max_depth": 6,
                "min_child_samples": 300,
                "colsample_bytree": 0.65,
                "subsample": 0.80,
                "reg_alpha": 5.0,
                "reg_lambda": 40.0,
            },
            oot_rounds=1285,
            test_rounds=1350,
            oot_months=may_jul,
            test_months=may_aug,
            fold_splits=fold_splits,
            val_idx=val_idx,
            aug_unseen_mask=aug_unseen_mask,
            oot_seeds=oot_seeds,
            test_seeds=test_seeds,
        ),
        "lgb_lag1": run_lgbm_variant(
            "LGB_Lag1",
            tr_fe,
            te_fe,
            SELECTED_FEATURES + LAG1_FEATURES,
            {
                **base_lgb,
                "learning_rate": 0.02,
                "num_leaves": 35,
                "max_depth": 6,
                "min_child_samples": 220,
                "colsample_bytree": 0.50,
                "subsample": 0.75,
                "reg_alpha": 5.0,
                "reg_lambda": 25.0,
            },
            oot_rounds=1100,
            test_rounds=1200,
            oot_months=jun_jul,
            test_months=jun_aug,
            fold_splits=fold_splits,
            val_idx=val_idx,
            aug_unseen_mask=aug_unseen_mask,
            oot_seeds=oot_seeds,
            test_seeds=test_seeds,
        ),
    }

    oof_lgbm_disj = sum(LGBM_ENSEMBLE_WEIGHTS[k] * lgb_variants[k]["disj"] for k in LGBM_ENSEMBLE_WEIGHTS)
    oof_lgbm_std = sum(LGBM_ENSEMBLE_WEIGHTS[k] * lgb_variants[k]["std"] for k in LGBM_ENSEMBLE_WEIGHTS)
    test_lgbm = sum(LGBM_ENSEMBLE_WEIGHTS[k] * lgb_variants[k]["test"] for k in LGBM_ENSEMBLE_WEIGHTS)

    lgbm_disj_auc = float(roc_auc_score(y_aug, oof_lgbm_disj))
    lgbm_std_auc = float(roc_auc_score(y_aug, oof_lgbm_std))
    lgbm_uns_auc = float(roc_auc_score(y_aug[aug_unseen_mask], oof_lgbm_std[aug_unseen_mask]))
    print(
        f"[LGBM_BLEND  ] DisjOOT={lgbm_disj_auc:.5f} | StdOOT={lgbm_std_auc:.5f} | "
        f"Unseen={lgbm_uns_auc:.5f} | Test mean={test_lgbm.mean():.4f} std={test_lgbm.std():.4f}"
    )

    _validate_and_save(OUTPUTS_DIR / "oof_lgbm.npy", oof_lgbm_std, len(val_idx))
    _validate_and_save(OUTPUTS_DIR / "oof_lgbm_disjoint.npy", oof_lgbm_disj, len(val_idx))
    _validate_and_save(OUTPUTS_DIR / "test_lgbm.npy", test_lgbm, len(te_fe))

    metrics_out = {
        "lgbm_variants": {k: v["metrics"] for k, v in lgb_variants.items()},
        "lgbm_blend": {
            "weights": LGBM_ENSEMBLE_WEIGHTS,
            "disjoint_oot_auc": lgbm_disj_auc,
            "standard_oot_auc": lgbm_std_auc,
            "unseen_oot_auc": lgbm_uns_auc,
        },
    }
    with open(OUTPUTS_DIR / "lgbm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Saved LightGBM outputs to {OUTPUTS_DIR} (DisjOOT={lgbm_disj_auc:.5f}, StdOOT={lgbm_std_auc:.5f})")

    if not args.skip_catboost:
        print("\n=== Training 2-Variant CatBoost Pipeline ===")
        tr_cb = tr_fe.copy()
        te_cb = te_fe.copy()
        for c in CAT_FEATURES_USED:
            tr_cb[c] = tr_cb[c].astype(str)
            te_cb[c] = te_cb[c].astype(str)

        cb_params = {
            "depth": 6,
            "learning_rate": 0.04,
            "l2_leaf_reg": 15.0,
            "random_strength": 1.5,
            "subsample": 0.8,
            "rsm": 0.7,
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "thread_count": 8,
        }
        cb_variants = {
            "cb_mj": run_catboost_variant(
                "CB_MayJul",
                tr_cb,
                te_cb,
                SELECTED_FEATURES,
                cb_params,
                oot_rounds=1050,
                test_rounds=1050,
                oot_months=may_jul,
                test_months=may_aug,
                fold_splits=fold_splits,
                val_idx=val_idx,
                aug_unseen_mask=aug_unseen_mask,
                oot_seeds=[42, 1337],
                test_seeds=[42, 1337, 2025],
            ),
            "cb_lag1": run_catboost_variant(
                "CB_Lag1",
                tr_cb,
                te_cb,
                SELECTED_FEATURES + LAG1_FEATURES,
                cb_params,
                oot_rounds=1050,
                test_rounds=1050,
                oot_months=jun_jul,
                test_months=jun_aug,
                fold_splits=fold_splits,
                val_idx=val_idx,
                aug_unseen_mask=aug_unseen_mask,
                oot_seeds=[42, 1337],
                test_seeds=[42, 1337, 2025],
            ),
        }
        oof_cb_disj = sum(CB_ENSEMBLE_WEIGHTS[k] * cb_variants[k]["disj"] for k in CB_ENSEMBLE_WEIGHTS)
        oof_cb_std = sum(CB_ENSEMBLE_WEIGHTS[k] * cb_variants[k]["std"] for k in CB_ENSEMBLE_WEIGHTS)
        test_cb = sum(CB_ENSEMBLE_WEIGHTS[k] * cb_variants[k]["test"] for k in CB_ENSEMBLE_WEIGHTS)

        cb_disj_auc = float(roc_auc_score(y_aug, oof_cb_disj))
        cb_std_auc = float(roc_auc_score(y_aug, oof_cb_std))
        cb_uns_auc = float(roc_auc_score(y_aug[aug_unseen_mask], oof_cb_std[aug_unseen_mask]))
        print(
            f"[CB_BLEND    ] DisjOOT={cb_disj_auc:.5f} | StdOOT={cb_std_auc:.5f} | "
            f"Unseen={cb_uns_auc:.5f} | Test mean={test_cb.mean():.4f} std={test_cb.std():.4f}"
        )
        _validate_and_save(OUTPUTS_DIR / "oof_catboost.npy", oof_cb_std, len(val_idx))
        _validate_and_save(OUTPUTS_DIR / "oof_catboost_disjoint.npy", oof_cb_disj, len(val_idx))
        _validate_and_save(OUTPUTS_DIR / "test_catboost.npy", test_cb, len(te_fe))

        joint_disj = 0.90 * oof_lgbm_disj + 0.10 * oof_cb_disj
        joint_std = 0.90 * oof_lgbm_std + 0.10 * oof_cb_std
        print(
            f"[LGBM90+CB10 ] DisjOOT={roc_auc_score(y_aug, joint_disj):.5f} | "
            f"StdOOT={roc_auc_score(y_aug, joint_std):.5f}"
        )
        metrics_out["catboost_variants"] = {k: v["metrics"] for k, v in cb_variants.items()}
        metrics_out["catboost_blend"] = {
            "weights": CB_ENSEMBLE_WEIGHTS,
            "disjoint_oot_auc": cb_disj_auc,
            "standard_oot_auc": cb_std_auc,
            "unseen_oot_auc": cb_uns_auc,
        }

    with open(OUTPUTS_DIR / "lgbm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\nCompleted in {time.time() - t_start:.1f}s. Outputs saved to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
