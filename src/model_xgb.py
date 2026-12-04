"""Modeler B pipeline (XGB-Main + XGB-Lag1 + SplineLogistic) for Data League 2026 Reto 1.

Owned by @model_xgb.
Evaluates via 5-fold Client-Disjoint OOT August (GroupKFold on PSEUDO_CLIENT_ID)
to prevent memorizing July's 2-month overlapping target (`y_Jul -> y_Aug`), plus
Standard OOT August (`May-Jul -> Aug` / `Jun+Jul -> Aug`) and `Aug_UNSEEN`.
Produces 3-seed bagged OOF and September test predictions in `outputs/`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer, SplineTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    OUTPUTS_DIR,
    clean_base_features,
    get_oot_split,
    load_raw_data,
)

SEEDS = [42, 1024, 2025]

# Exact 101 features retained after 3-fold Disjoint-OOT permutation pruning (> 0)
# and exact collinearity removal (|corr| > 0.995).
PRUNED_MAIN_FEATURES: list[str] = [
    "NROENT_DIR_CONSUMO_RCC_3M",
    "PROM_INC_TO_INCOME",
    "ENT_RECENT_DELTA_PROXY",
    "PROM_INC_TO_RCC",
    "CARD_TO_PROM_INC_RCC",
    "DESEM_PER_ACTIVE_MONTH",
    "RATIOSALDO_RCC_3M",
    "AGE_AT_SF_START",
    "DESEM_FREQ_60M",
    "RCC_APPETITE_SCORE",
    "SALDO_CONVENIO_PROM_RCC_ULT12M",
    "SALDO_VS_MEAN6M_RATIO",
    "DTI_ENT",
    "MESES_PENDIENTES_MAX",
    "CONVENIO_SHARE_RCC",
    "AVANCE_MONTO_MAX",
    "SALDO_TO_MONTO_DESEM",
    "TASA_MAXIMA_ACTUAL_ENT",
    "TICKET_TO_PROM_INC_RCC",
    "TICKET_TO_INGRESO",
    "NON_CONVENIO_CONSUMO",
    "CONSUMO_SHARE_RCC",
    "MTOUSO_TARJETA_RCC",
    "PEOR_ATRASO_RCC",
    "TASA_MIN_ENT",
    "ANTIGUEDAD_SF_CAPPED",
    "SOW_ENT_DIFF",
    "INGRESO_PER_AGE",
    "ENT_TO_SF_TENURE",
    "DESEM_TO_INGRESO",
    "PLAZO_PROM_MESES_ENT",
    "AMORT_GAP",
    "PROM_INC_RCC_ULT60M",
    "NON_CONSUMO_DEBT_EST",
    "INTEREST_TO_INCOME",
    "TASA_MAX_ENT",
    "INGRESO",
    "TASA_ACTUAL_VS_MIN",
    "DESEM_PER_PRODUCT",
    "IMPLIED_EXT_SALDO_SOW",
    "TARJ_X_CONSUMO_ENT",
    "CONSUMO_ENT_RATIO",
    "MESES_VIG_CREORI_MIN",
    "CMAC_TREND",
    "CONSUMO_TO_INGRESO",
    "CAT_ESTADO_CIVIL_CONVIVIENTE",
    "TARJ_SHARE_OF_RCC",
    "SALDO_MINUS_MEAN6M",
    "SALDO_VS_MEAN24M_RATIO",
    "SOW_ENT",
    "CAT_GENERO_F",
    "IMPLIED_SOW",
    "AMORT_REMAINING_RATIO",
    "RCC_GROWTH_AMT",
    "NON_CARD_CONSUMO_RCC",
    "EDAD",
    "TASA_RANGE_HIST",
    "MONTO_DESEMBOLSADO_ENT",
    "CAT_TIPO_VIVIENDA_Propia Cancelada",
    "SALDO_COEF_VAR_ENT_ULT6M",
    "NRO_MESES_ACTIVO_ENT_ULT60M",
    "SALDO_TO_PROM_INC_RCC",
    "MEAN6M_VS_MEAN24M",
    "SALDO_VS_MEAN12M_RATIO",
    "ACTIVE_RATIO_60M",
    "EXT_DEBT_RCC_POS",
    "AVANCE_CUO_TOT",
    "TARJ_PER_ENT",
    "SALDO_COEF_VAR_ENT_ULT24M",
    "NROENT_USO_TARJ_RCC",
    "TASA_ACTUAL_RATIO_HIST",
    "TOTAL_CUO_EST",
    "DTI_EXT",
    "SALDO_TO_TICKET",
    "NRO_DESEMBOLSOS_ENT_ULT60M",
    "SALDO_MINUS_MEAN12M",
    "NROENT_TOT_RCC",
    "PLAZO_MIN_ORI_MONTHS",
    "SALDO_MINUS_MEAN24M",
    "TARJ_TO_INGRESO",
    "SALDO_PER_CREDIT_ENT",
    "IMP_MEAN_6M",
    "SALDO_STDDEV_ENT_ULT12M",
    "SALCAP_TOT_RCC",
    "SALDO_VIGENTE",
    "INTEREST_MONTHLY_ENT",
    "NRO_CUO_PAG_MIN",
    "VIG_TO_PRIMER_DESEM",
    "CAT_ESTADO_CIVIL_SEPARADO",
    "SALDO_CMAC_ENTRE_SALDOTOT",
    "CARD_TO_CONSUMO",
    "TASA_ACTUAL_VS_MAX",
    "SALDO_STDDEV_ENT_ULT60M",
    "NIVEL_EDUC_ORD",
    "PAID_TO_PENDING_CUO",
    "ANTIGUEDAD_PRIMER_DESEM_ENT",
    "NRO_CREDITOS_ACTUAL_ENT",
    "IMP_MEAN_12M",
    "SALDO_PER_ENT_RCC",
    "TENURE_SPAN_ENT",
    "CAT_TIPO_VIVIENDA_Alquilada",
]

# 21 non-zero-gain leak-free 1-month panel delta/ratio features (used on Jun+Jul / Jun-Aug)
LAG1_DELTA_COLS: list[str] = [
    "SALDO_VIGENTE",
    "SOW_ENT",
    "SALCAP_TOT_RCC",
    "MTOUSO_TARJETA_RCC",
    "NROENT_DIR_CONSUMO_RCC_3M",
    "NROENT_TOT_RCC",
    "SALDO_CONSUMO_PROM_RCC_ULT3M",
    "RATIOSALDO_RCC_3M",
    "AVANCE_CUO_TOT",
    "PROM_INC_RCC_ULT60M",
    "EXT_DEBT_RCC_POS",
    "PROM_INC_TO_INCOME",
    "DESEM_PER_ACTIVE_MONTH",
    "NRO_MESES_ACTIVO_ENT_ULT60M",
    "IMP_MEAN_6M",
    "ENT_RECENT_DELTA_PROXY",
    "SALDO_CONVENIO_PROM_RCC_ULT12M",
]
LAG1_RATIO_COLS: list[str] = [
    "SALDO_VIGENTE",
    "SALCAP_TOT_RCC",
    "MTOUSO_TARJETA_RCC",
    "EXT_DEBT_RCC_POS",
]
LAG1_FEATURES: list[str] = (
    [f"DELTA1M_{c}" for c in LAG1_DELTA_COLS]
    + [f"RATIO1M_{c}" for c in LAG1_RATIO_COLS]
)
PRUNED_LAG1_FEATURES: list[str] = PRUNED_MAIN_FEATURES + LAG1_FEATURES

SPLINE_TOP_INTERACTIONS: list[tuple[str, str]] = [
    ("NROENT_DIR_CONSUMO_RCC_3M", "SOW_ENT"),
    ("PROM_INC_TO_INCOME", "NROENT_DIR_CONSUMO_RCC_3M"),
    ("MTOUSO_TARJETA_RCC", "PROM_INC_TO_RCC"),
    ("DESEM_PER_ACTIVE_MONTH", "AMORT_REMAINING_RATIO"),
    ("TASA_MAXIMA_ACTUAL_ENT", "MESES_PENDIENTES_MAX"),
]


def build_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct domain ratios, SBS-lag proxies, DTI, amortization, and implied 6m/12m/24m means."""
    d: dict[str, np.ndarray | pd.Series] = {}
    ext_debt = df["SALCAP_TOT_RCC"] - df["SALDO_VIGENTE"]
    d["EXT_DEBT_RCC"] = ext_debt
    d["EXT_DEBT_RCC_POS"] = np.maximum(ext_debt, 0.0)
    imp_sow = df["SALDO_VIGENTE"] / (df["SALCAP_TOT_RCC"] + 1.0)
    d["IMPLIED_SOW"] = imp_sow
    d["SOW_ENT_DIFF"] = (df["SOW_ENT"] / 100.0) - imp_sow
    sow_frac = np.where(df["SOW_ENT"] > 1.0, df["SOW_ENT"] / 100.0, np.nan)
    imp_tot_from_sow = df["SALDO_VIGENTE"] / sow_frac
    d["ENT_RECENT_DELTA_PROXY"] = imp_tot_from_sow - df["SALCAP_TOT_RCC"]
    d["IMPLIED_EXT_SALDO_SOW"] = imp_tot_from_sow - df["SALDO_VIGENTE"]

    d["NON_CARD_CONSUMO_RCC"] = df["SALDO_CONSUMO_PROM_RCC_ULT3M"] - df["MTOUSO_TARJETA_RCC"]
    d["NON_CONSUMO_DEBT_EST"] = df["SALCAP_TOT_RCC"] - df["SALDO_CONSUMO_PROM_RCC_ULT3M"]
    d["CONSUMO_SHARE_RCC"] = df["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (df["SALCAP_TOT_RCC"] + 1.0)
    d["CONVENIO_SHARE_RCC"] = df["SALDO_CONVENIO_PROM_RCC_ULT12M"] / (df["SALCAP_TOT_RCC"] + 1.0)
    d["TARJ_SHARE_OF_RCC"] = df["MTOUSO_TARJETA_RCC"] / (df["SALCAP_TOT_RCC"] + 1.0)
    d["CARD_TO_CONSUMO"] = df["MTOUSO_TARJETA_RCC"] / (df["SALDO_CONSUMO_PROM_RCC_ULT3M"] + 1.0)
    d["TARJ_PER_ENT"] = df["MTOUSO_TARJETA_RCC"] / (df["NROENT_USO_TARJ_RCC"] + 1.0)
    d["SALDO_PER_ENT_RCC"] = df["SALCAP_TOT_RCC"] / (df["NROENT_TOT_RCC"] + 1.0)
    d["CONSUMO_ENT_RATIO"] = df["NROENT_DIR_CONSUMO_RCC_3M"] / (df["NROENT_TOT_RCC"] + 1.0)
    d["TARJ_ENT_RATIO"] = df["NROENT_USO_TARJ_RCC"] / (df["NROENT_TOT_RCC"] + 1.0)
    d["NON_CONVENIO_CONSUMO"] = df["SALDO_CONSUMO_PROM_RCC_ULT3M"] - df["SALDO_CONVENIO_PROM_RCC_ULT12M"]

    prom_inc = df["PROM_INC_RCC_ULT60M"]
    ing = df["INGRESO"] + 1.0
    d["PROM_INC_TO_INCOME"] = prom_inc / ing
    d["PROM_INC_TO_RCC"] = prom_inc / (df["SALCAP_TOT_RCC"] + 1.0)
    d["CARD_TO_PROM_INC_RCC"] = df["MTOUSO_TARJETA_RCC"] / (np.maximum(prom_inc, 0.0) + 1.0)
    d["TICKET_TO_PROM_INC_RCC"] = df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] / (np.maximum(prom_inc, 0.0) + 1.0)
    d["SALDO_TO_PROM_INC_RCC"] = df["SALDO_VIGENTE"] / (np.maximum(prom_inc, 0.0) + 1.0)

    d["DTI_RCC"] = df["SALCAP_TOT_RCC"] / ing
    d["DTI_ENT"] = df["SALDO_VIGENTE"] / ing
    d["DTI_EXT"] = d["EXT_DEBT_RCC_POS"] / ing
    d["TARJ_TO_INGRESO"] = df["MTOUSO_TARJETA_RCC"] / ing
    d["CONSUMO_TO_INGRESO"] = df["SALDO_CONSUMO_PROM_RCC_ULT3M"] / ing
    d["TICKET_TO_INGRESO"] = df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] / ing
    d["DESEM_TO_INGRESO"] = df["MONTO_DESEMBOLSADO_ENT"] / ing
    d["SALDO_PER_CREDIT_ENT"] = df["SALDO_VIGENTE"] / (df["NRO_CREDITOS_ACTUAL_ENT"] + 1.0)
    interest_m = df["SALDO_VIGENTE"] * df["TASA_MAXIMA_ACTUAL_ENT"] / 1200.0
    d["INTEREST_MONTHLY_ENT"] = interest_m
    d["INTEREST_TO_INCOME"] = interest_m / ing

    plazo_m = df["PLAZO_MESES_MIN_ORI"] / 30.4375
    d["PLAZO_MIN_ORI_MONTHS"] = plazo_m
    d["AMORT_REMAINING_RATIO"] = df["MESES_PENDIENTES_MAX"] / (plazo_m + 1.0)
    d["AMORT_GAP"] = df["AVANCE_CUO_TOT"] - df["AVANCE_MONTO_MAX"]
    d["PAID_TO_PENDING_CUO"] = df["NRO_CUO_PAG_MIN"] / (df["MESES_PENDIENTES_MAX"] + 1.0)
    d["TOTAL_CUO_EST"] = df["NRO_CUO_PAG_MIN"] + df["MESES_PENDIENTES_MAX"]
    d["VIG_TO_PRIMER_DESEM"] = df["MESES_VIG_CREORI_MIN"] / (df["ANTIGUEDAD_PRIMER_DESEM_ENT"] + 1.0)
    d["TENURE_SPAN_ENT"] = df["ANTIGUEDAD_PRIMER_DESEM_ENT"] - df["MESES_VIG_CREORI_MIN"]
    d["ENT_TO_SF_TENURE"] = df["ANTIGUEDAD_PRIMER_DESEM_ENT"] / (df["ANTIGUEDAD_SF_CAPPED"] + 1.0)
    d["AGE_AT_SF_START"] = df["EDAD"] - df["ANTIGUEDAD_SF_CAPPED"] / 12.0
    d["AGE_AT_FIRST_ENT"] = df["EDAD"] - df["ANTIGUEDAD_PRIMER_DESEM_ENT"] / 12.0
    d["SALDO_TO_MONTO_DESEM"] = df["SALDO_VIGENTE"] / (df["MONTO_DESEMBOLSADO_ENT"] + 1.0)
    d["SALDO_TO_TICKET"] = df["SALDO_VIGENTE"] / (df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] + 1.0)
    tenure_cap60 = np.minimum(df["ANTIGUEDAD_PRIMER_DESEM_ENT"] + 1.0, 60.0)
    d["DESEM_FREQ_60M"] = df["NRO_DESEMBOLSOS_ENT_ULT60M"] / tenure_cap60
    d["ACTIVE_RATIO_60M"] = df["NRO_MESES_ACTIVO_ENT_ULT60M"] / tenure_cap60
    d["DESEM_PER_ACTIVE_MONTH"] = df["NRO_DESEMBOLSOS_ENT_ULT60M"] / (df["NRO_MESES_ACTIVO_ENT_ULT60M"] + 1.0)
    d["MONTO_VS_TICKET_NRO"] = df["MONTO_DESEMBOLSADO_ENT"] / (
        df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] * np.maximum(df["NRO_DESEMBOLSOS_ENT_ULT60M"], 1.0) + 1.0
    )
    d["DESEM_PER_PRODUCT"] = df["NRO_DESEMBOLSOS_ENT_ULT60M"] / (df["NRO_PRODUCTOS_ENT_ULTTOTAL"] + 1.0)

    d["TASA_RANGE_HIST"] = df["TASA_MAX_ENT"] - df["TASA_MIN_ENT"]
    d["TASA_ACTUAL_VS_MIN"] = df["TASA_MAXIMA_ACTUAL_ENT"] - df["TASA_MIN_ENT"]
    d["TASA_ACTUAL_VS_MAX"] = df["TASA_MAXIMA_ACTUAL_ENT"] - df["TASA_MAX_ENT"]
    d["TASA_ACTUAL_RATIO_HIST"] = df["TASA_MAXIMA_ACTUAL_ENT"] / (df["TASA_MAX_ENT"] + 0.1)

    for h in ["6M", "12M", "24M"]:
        sd = df[f"SALDO_STDDEV_ENT_ULT{h}"]
        cv = df[f"SALDO_COEF_VAR_ENT_ULT{h}"]
        imp_m = sd / np.where(cv > 1e-4, cv, np.nan)
        d[f"IMP_MEAN_{h}"] = imp_m
        d[f"SALDO_VS_MEAN{h}_RATIO"] = df["SALDO_VIGENTE"] / (imp_m + 1.0)
        d[f"SALDO_MINUS_MEAN{h}"] = df["SALDO_VIGENTE"] - imp_m
    d["MEAN6M_VS_MEAN24M"] = d["IMP_MEAN_6M"] / (d["IMP_MEAN_24M"] + 1.0)
    d["STDDEV_6_24_RATIO"] = df["SALDO_STDDEV_ENT_ULT6M"] / (df["SALDO_STDDEV_ENT_ULT24M"] + 1.0)
    d["STDDEV_6_60_RATIO"] = df["SALDO_STDDEV_ENT_ULT6M"] / (df["SALDO_STDDEV_ENT_ULT60M"] + 1.0)
    d["CV_6_24_RATIO"] = df["SALDO_COEF_VAR_ENT_ULT6M"] / (df["SALDO_COEF_VAR_ENT_ULT24M"] + 1e-3)

    d["CMAC_TREND"] = df["SALDO_CMAC_ENTRE_SALDOTOT"] - df["SALDO_CMAC_ENTRE_SALDOTOT_3M"]
    d["RCC_GROWTH_AMT"] = df["SALCAP_TOT_RCC"] * (df["RATIOSALDO_RCC_3M"] - 1.0)
    d["RCC_APPETITE_SCORE"] = df["NROENT_DIR_CONSUMO_RCC_3M"] * (100.0 - df["SOW_ENT"]) / 100.0
    d["TARJ_X_CONSUMO_ENT"] = df["NROENT_USO_TARJ_RCC"] * df["NROENT_DIR_CONSUMO_RCC_3M"]
    d["INGRESO_PER_AGE"] = df["INGRESO"] / (df["EDAD"] + 1.0)
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in d.items()}, index=df.index)


def add_ohe_cats(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot encode low-cardinality categoricals consistently across train and test."""
    tr_parts, te_parts = {}, {}
    for c in cols:
        cats = sorted(set(tr_df[c].unique()) | set(te_df[c].unique()))
        for v in cats:
            if v == "__MISSING__":
                continue
            cname = f"CAT_{c}_{v}"
            tr_parts[cname] = (tr_df[c] == v).astype(np.float32)
            te_parts[cname] = (te_df[c] == v).astype(np.float32)
    return pd.DataFrame(tr_parts, index=tr_df.index), pd.DataFrame(te_parts, index=te_df.index)


def build_lag1_features(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute leak-free 1-month prior-snapshot feature deltas & ratios on unique client matches."""
    req_cols = sorted(set(LAG1_DELTA_COLS) | set(LAG1_RATIO_COLS))
    comb = pd.concat(
        [
            tr_df[["PSEUDO_CLIENT_ID", "MONTH_IDX"] + req_cols].assign(_is_te=0, _orig_idx=tr_df.index),
            te_df[["PSEUDO_CLIENT_ID", "MONTH_IDX"] + req_cols].assign(_is_te=1, _orig_idx=te_df.index),
        ],
        ignore_index=True,
    )
    counts = comb.groupby(["PSEUDO_CLIENT_ID", "MONTH_IDX"])["MONTH_IDX"].transform("size")
    comb["_unique_cm"] = counts == 1
    comb = comb.sort_values(["PSEUDO_CLIENT_ID", "MONTH_IDX"]).reset_index(drop=True)

    prev_cid = comb["PSEUDO_CLIENT_ID"].shift(1)
    prev_m = comb["MONTH_IDX"].shift(1)
    prev_uniq = comb["_unique_cm"].shift(1, fill_value=False).astype(bool)
    valid_lag = (
        comb["_unique_cm"]
        & prev_uniq
        & (comb["PSEUDO_CLIENT_ID"] == prev_cid)
        & (comb["MONTH_IDX"] == prev_m + 1)
    )

    d: dict[str, np.ndarray] = {}
    for c in LAG1_DELTA_COLS:
        d[f"DELTA1M_{c}"] = np.where(valid_lag, comb[c] - comb[c].shift(1), np.nan).astype(np.float32)
    for c in LAG1_RATIO_COLS:
        prev_v = comb[c].shift(1)
        d[f"RATIO1M_{c}"] = np.where(
            valid_lag,
            (comb[c] + 1.0) / (np.maximum(prev_v, 0.0) + 1.0),
            np.nan,
        ).astype(np.float32)

    lag_df = pd.DataFrame(d, index=comb.index)
    lag_df["_is_te"] = comb["_is_te"]
    lag_df["_orig_idx"] = comb["_orig_idx"]
    tr_lag = lag_df[lag_df["_is_te"] == 0].set_index("_orig_idx").loc[tr_df.index].drop(columns=["_is_te"])
    te_lag = lag_df[lag_df["_is_te"] == 1].set_index("_orig_idx").loc[te_df.index].drop(columns=["_is_te"])
    return tr_lag, te_lag


def prepare_feature_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw data, clean base features, and attach pruned domain + OHE + Lag1 features."""
    tr_raw, te_raw, _ = load_raw_data()
    tr, te = clean_base_features(tr_raw, te_raw, cat_mode="str")
    # Remove Oracle MONTHS_BETWEEN 30-day vs 31-day decimal fingerprint
    for df in (tr, te):
        df["MESES_VIG_CREORI_MIN"] = np.floor(df["MESES_VIG_CREORI_MIN"])
        df["ANTIGUEDAD_PRIMER_DESEM_ENT"] = np.floor(df["ANTIGUEDAD_PRIMER_DESEM_ENT"])
    tr_dom = build_domain_features(tr)
    te_dom = build_domain_features(te)
    tr_ohe, te_ohe = add_ohe_cats(tr, te, ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA"])
    tr = pd.concat([tr, tr_dom, tr_ohe], axis=1)
    te = pd.concat([te, te_dom, te_ohe], axis=1)
    tr_lag, te_lag = build_lag1_features(tr, te)
    tr = pd.concat([tr, tr_lag], axis=1)
    te = pd.concat([te, te_lag], axis=1)
    return tr, te


def fit_predict_xgb_bag(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_evals: list[pd.DataFrame],
    params: dict,
    seeds: list[int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Train multi-seed XGBoost bag and return average probabilities on train and eval frames."""
    p_tr = np.zeros(len(X_tr), dtype=np.float64)
    p_evals = [np.zeros(len(Xe), dtype=np.float64) for Xe in X_evals]
    for s in seeds:
        clf = xgb.XGBClassifier(**params, random_state=s)
        clf.fit(X_tr, y_tr, verbose=False)
        p_tr += clf.predict_proba(X_tr)[:, 1] / len(seeds)
        for i, Xe in enumerate(X_evals):
            p_evals[i] += clf.predict_proba(Xe)[:, 1] / len(seeds)
    return p_tr, p_evals


def fit_predict_spline_logistic(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    X_eval_dfs: list[pd.DataFrame],
    feats: list[str],
    C: float = 0.05,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit Quantile + B-Spline + Pairwise-Interaction L2 Logistic Regression."""
    cont_cols = [c for c in feats if not c.startswith("CAT_")]
    cat_cols = [c for c in feats if c.startswith("CAT_")]
    col_pos = {c: i for i, c in enumerate(cont_cols)}

    # Clip extreme 0.1%-99.9% quantiles computed strictly from X_tr_df
    tr_clean = X_tr_df[feats].replace([np.inf, -np.inf], np.nan).copy()
    ev_cleans = [df[feats].replace([np.inf, -np.inf], np.nan).copy() for df in X_eval_dfs]
    for c in cont_cols:
        q001, q999 = np.nanquantile(tr_clean[c].values, [0.001, 0.999])
        tr_clean[c] = tr_clean[c].clip(q001, q999)
        for ev in ev_cleans:
            ev[c] = ev[c].clip(q001, q999)

    imp = SimpleImputer(strategy="median", add_indicator=True)
    qt = QuantileTransformer(n_quantiles=600, output_distribution="uniform", random_state=42)
    sp_tf = SplineTransformer(n_knots=8, degree=2, include_bias=False)

    X_tr_imp = imp.fit_transform(tr_clean[cont_cols].values)
    X_tr_q = qt.fit_transform(X_tr_imp)
    X_tr_sp = sp_tf.fit_transform(X_tr_q[:, : len(cont_cols)])
    inter_tr = np.column_stack([X_tr_q[:, col_pos[a]] * X_tr_q[:, col_pos[b]] for a, b in SPLINE_TOP_INTERACTIONS])
    X_tr_full = np.hstack([X_tr_sp, X_tr_q[:, len(cont_cols) :], inter_tr, tr_clean[cat_cols].values])

    clf = LogisticRegression(C=C, max_iter=600, solver="lbfgs", random_state=42)
    clf.fit(X_tr_full, y_tr)
    p_tr = clf.predict_proba(X_tr_full)[:, 1]

    p_evals = []
    for ev in ev_cleans:
        X_ev_imp = imp.transform(ev[cont_cols].values)
        X_ev_q = qt.transform(X_ev_imp)
        X_ev_sp = sp_tf.transform(X_ev_q[:, : len(cont_cols)])
        inter_ev = np.column_stack([X_ev_q[:, col_pos[a]] * X_ev_q[:, col_pos[b]] for a, b in SPLINE_TOP_INTERACTIONS])
        X_ev_full = np.hstack([X_ev_sp, X_ev_q[:, len(cont_cols) :], inter_ev, ev[cat_cols].values])
        p_evals.append(clf.predict_proba(X_ev_full)[:, 1])

    return p_tr, p_evals


def logit_blend(preds: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted average in log-odds space mapped back to calibrated probabilities in (0, 1)."""
    eps = 1e-6
    z = np.zeros_like(preds[0], dtype=np.float64)
    for p, w in zip(preds, weights):
        z += w * logit(np.clip(p, eps, 1.0 - eps))
    return expit(z)


def main() -> None:
    t0 = time.time()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    tr, te = prepare_feature_frames()
    print(f"Prepared features in {time.time() - t0:.1f}s | train={tr.shape}, test={te.shape}", flush=True)

    y = tr["TARGET"].values
    fechas = tr["FECHA"].values
    groups = tr["PSEUDO_CLIENT_ID"].values
    sp = get_oot_split(tr, july_weight=1.0, exclude_july=False)
    val_idx = sp["val_idx"]
    val_pos = {idx: pos for pos, idx in enumerate(val_idx)}
    prior_cids = set(groups[fechas < "2025-08-31"])
    unseen_mask = np.array([g not in prior_cids for g in groups[val_idx]])

    xgb_main_params = dict(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=550,
        subsample=0.8,
        colsample_bytree=0.45,
        reg_alpha=5.0,
        reg_lambda=110.0,
        tree_method="hist",
        n_jobs=16,
    )
    xgb_lag_params = dict(
        n_estimators=1000,
        learning_rate=0.02,
        max_depth=6,
        min_child_weight=200,
        subsample=0.8,
        colsample_bytree=0.45,
        reg_alpha=3.0,
        reg_lambda=35.0,
        tree_method="hist",
        n_jobs=16,
    )

    # =========================================================================
    # 1. 5-Fold Client-Disjoint OOT August Evaluation (Zero client leakage)
    # =========================================================================
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(tr, y, groups))

    oof_dis_main = np.zeros(len(val_idx), dtype=np.float64)
    oof_dis_lag = np.zeros(len(val_idx), dtype=np.float64)
    oof_dis_spline = np.zeros(len(val_idx), dtype=np.float64)
    tr_aucs_main, tr_aucs_lag, tr_aucs_spline = [], [], []

    X_main_all = tr[PRUNED_MAIN_FEATURES].astype(np.float32)
    X_lag_all = tr[PRUNED_LAG1_FEATURES].astype(np.float32)

    t_cv = time.time()
    for fi, (f_tr, f_va) in enumerate(folds):
        f_tr_mayjul = f_tr[fechas[f_tr] < "2025-08-31"]
        f_tr_junjul = f_tr[(fechas[f_tr] >= "2025-06-30") & (fechas[f_tr] < "2025-08-31")]
        f_va_aug = f_va[fechas[f_va] == "2025-08-31"]
        pos = [val_pos[i] for i in f_va_aug]

        p_tr_m, [p_va_m] = fit_predict_xgb_bag(
            X_main_all.iloc[f_tr_mayjul], y[f_tr_mayjul], [X_main_all.iloc[f_va_aug]], xgb_main_params, [42]
        )
        oof_dis_main[pos] = p_va_m
        tr_aucs_main.append(roc_auc_score(y[f_tr_mayjul], p_tr_m))

        p_tr_l, [p_va_l] = fit_predict_xgb_bag(
            X_lag_all.iloc[f_tr_junjul], y[f_tr_junjul], [X_lag_all.iloc[f_va_aug]], xgb_lag_params, [42]
        )
        oof_dis_lag[pos] = p_va_l
        tr_aucs_lag.append(roc_auc_score(y[f_tr_junjul], p_tr_l))

        p_tr_s, [p_va_s] = fit_predict_spline_logistic(
            tr.iloc[f_tr_mayjul], y[f_tr_mayjul], [tr.iloc[f_va_aug]], PRUNED_MAIN_FEATURES, C=0.05
        )
        oof_dis_spline[pos] = p_va_s
        tr_aucs_spline.append(roc_auc_score(y[f_tr_mayjul], p_tr_s))
        print(f"  Disjoint Fold {fi + 1}/5 done ({time.time() - t_cv:.1f}s)", flush=True)

    print("\n=== 5-Fold Client-Disjoint OOT August Summary ===", flush=True)
    for name, tr_list, oof_arr in [
        ("XGB_Main (May-Jul)", tr_aucs_main, oof_dis_main),
        ("XGB_Lag1 (Jun+Jul)", tr_aucs_lag, oof_dis_lag),
        ("SplineLogistic", tr_aucs_spline, oof_dis_spline),
    ]:
        da = roc_auc_score(y[val_idx], oof_arr)
        ua = roc_auc_score(y[val_idx][unseen_mask], oof_arr[unseen_mask])
        tm = float(np.mean(tr_list))
        print(f"  {name:20s} | Tr={tm:.5f} | DisjointAug={da:.5f} | Unseen={ua:.5f} | Gap={tm - da:.5f}", flush=True)

    # Optimize Modeler B blend weights on 5-fold DisjointAug (logit vs rank)
    best_auc, best_w = -1.0, (0.40, 0.55, 0.05)
    for wm in np.linspace(0.30, 0.50, 5):
        for ws in [0.00, 0.05, 0.08, 0.10]:
            wl = round(1.0 - wm - ws, 4)
            if wl <= 0:
                continue
            cand = logit_blend([oof_dis_main, oof_dis_lag, oof_dis_spline], [float(wm), float(wl), float(ws)])
            auc = roc_auc_score(y[val_idx], cand)
            if auc > best_auc:
                best_auc = auc
                best_w = (float(wm), float(wl), float(ws))

    oof_dis_blend = logit_blend([oof_dis_main, oof_dis_lag, oof_dis_spline], list(best_w))
    rank_dis_blend = (
        best_w[0] * (rankdata(oof_dis_main) / len(val_idx))
        + best_w[1] * (rankdata(oof_dis_lag) / len(val_idx))
        + best_w[2] * (rankdata(oof_dis_spline) / len(val_idx))
    )
    print(
        f"  ModelerB Blend w={best_w} | Logit DisjointAug={roc_auc_score(y[val_idx], oof_dis_blend):.5f} "
        f"(Unseen={roc_auc_score(y[val_idx][unseen_mask], oof_dis_blend[unseen_mask]):.5f}) | "
        f"Rank DisjointAug={roc_auc_score(y[val_idx], rank_dis_blend):.5f}",
        flush=True,
    )

    # =========================================================================
    # 2. Standard OOT August (3-seed bagged full May-Jul / Jun+Jul -> Aug)
    # =========================================================================
    t_oot = time.time()
    mayjul_idx = np.flatnonzero(fechas < "2025-08-31")
    junjul_idx = np.flatnonzero((fechas >= "2025-06-30") & (fechas < "2025-08-31"))

    p_tr_oot_m, [oof_std_main] = fit_predict_xgb_bag(
        X_main_all.iloc[mayjul_idx], y[mayjul_idx], [X_main_all.iloc[val_idx]], xgb_main_params, SEEDS
    )
    p_tr_oot_l, [oof_std_lag] = fit_predict_xgb_bag(
        X_lag_all.iloc[junjul_idx], y[junjul_idx], [X_lag_all.iloc[val_idx]], xgb_lag_params, SEEDS
    )
    p_tr_oot_s, [oof_std_spline] = fit_predict_spline_logistic(
        tr.iloc[mayjul_idx], y[mayjul_idx], [tr.iloc[val_idx]], PRUNED_MAIN_FEATURES, C=0.05
    )
    oof_std_blend = logit_blend([oof_std_main, oof_std_lag, oof_std_spline], list(best_w))

    print(f"\n=== Standard OOT August Summary (3-seed bagged, {time.time() - t_oot:.1f}s) ===", flush=True)
    for name, p_tr, y_t, oof_arr in [
        ("XGB_Main (3 seeds)", p_tr_oot_m, y[mayjul_idx], oof_std_main),
        ("XGB_Lag1 (3 seeds)", p_tr_oot_l, y[junjul_idx], oof_std_lag),
        ("SplineLogistic", p_tr_oot_s, y[mayjul_idx], oof_std_spline),
        ("ModelerB_Blend", None, None, oof_std_blend),
    ]:
        va_auc = roc_auc_score(y[val_idx], oof_arr)
        ua = roc_auc_score(y[val_idx][unseen_mask], oof_arr[unseen_mask])
        if p_tr is not None:
            tr_a = roc_auc_score(y_t, p_tr)
            print(f"  {name:20s} | Tr={tr_a:.5f} | StdOOT Aug={va_auc:.5f} | Unseen={ua:.5f} | Gap={tr_a - va_auc:.5f}", flush=True)
        else:
            print(f"  {name:20s} | StdOOT Aug={va_auc:.5f} | Unseen={ua:.5f}", flush=True)

    # =========================================================================
    # 3. Full Train -> September Test Predictions (3-seed bagged)
    # =========================================================================
    t_te = time.time()
    mayaug_idx = np.flatnonzero(fechas <= "2025-08-31")
    junaug_idx = np.flatnonzero((fechas >= "2025-06-30") & (fechas <= "2025-08-31"))

    X_te_main = te[PRUNED_MAIN_FEATURES].astype(np.float32)
    X_te_lag = te[PRUNED_LAG1_FEATURES].astype(np.float32)

    p_full_m, [test_main] = fit_predict_xgb_bag(
        X_main_all.iloc[mayaug_idx], y[mayaug_idx], [X_te_main], xgb_main_params, SEEDS
    )
    p_full_l, [test_lag] = fit_predict_xgb_bag(
        X_lag_all.iloc[junaug_idx], y[junaug_idx], [X_te_lag], xgb_lag_params, SEEDS
    )
    p_full_s, [test_spline] = fit_predict_spline_logistic(
        tr.iloc[mayaug_idx], y[mayaug_idx], [te], PRUNED_MAIN_FEATURES, C=0.05
    )
    test_blend = logit_blend([test_main, test_lag, test_spline], list(best_w))
    print(
        f"\n=== September Test Predictions ({time.time() - t_te:.1f}s) ==="
        f"\n  XGB_Main   mean={test_main.mean():.4f} std={test_main.std():.4f} (FullTr AUC={roc_auc_score(y[mayaug_idx], p_full_m):.5f})"
        f"\n  XGB_Lag1   mean={test_lag.mean():.4f} std={test_lag.std():.4f} (FullTr AUC={roc_auc_score(y[junaug_idx], p_full_l):.5f})"
        f"\n  SplineLog  mean={test_spline.mean():.4f} std={test_spline.std():.4f} (FullTr AUC={roc_auc_score(y[mayaug_idx], p_full_s):.5f})"
        f"\n  ModB_Blend mean={test_blend.mean():.4f} std={test_blend.std():.4f} min={test_blend.min():.5f} max={test_blend.max():.5f}",
        flush=True,
    )

    # Save all OOF and Test arrays
    np.save(OUTPUTS_DIR / "oof_xgb_main_disjoint.npy", oof_dis_main)
    np.save(OUTPUTS_DIR / "oof_xgb_lag1_disjoint.npy", oof_dis_lag)
    np.save(OUTPUTS_DIR / "oof_spline_disjoint.npy", oof_dis_spline)
    np.save(OUTPUTS_DIR / "oof_xgb_disjoint.npy", oof_dis_blend)

    np.save(OUTPUTS_DIR / "oof_xgb_main.npy", oof_std_main)
    np.save(OUTPUTS_DIR / "oof_xgb_lag1.npy", oof_std_lag)
    np.save(OUTPUTS_DIR / "oof_spline.npy", oof_std_spline)
    np.save(OUTPUTS_DIR / "oof_xgb.npy", oof_std_blend)

    np.save(OUTPUTS_DIR / "test_xgb_main.npy", test_main)
    np.save(OUTPUTS_DIR / "test_xgb_lag1.npy", test_lag)
    np.save(OUTPUTS_DIR / "test_spline.npy", test_spline)
    np.save(OUTPUTS_DIR / "test_xgb.npy", test_blend)

    meta = {
        "blend_weights": {"xgb_main": best_w[0], "xgb_lag1": best_w[1], "spline_logistic": best_w[2]},
        "disjoint_aug_auc": {
            "xgb_main": float(roc_auc_score(y[val_idx], oof_dis_main)),
            "xgb_lag1": float(roc_auc_score(y[val_idx], oof_dis_lag)),
            "spline_logistic": float(roc_auc_score(y[val_idx], oof_dis_spline)),
            "modeler_b_blend": float(roc_auc_score(y[val_idx], oof_dis_blend)),
        },
        "std_oot_aug_auc": {
            "xgb_main": float(roc_auc_score(y[val_idx], oof_std_main)),
            "xgb_lag1": float(roc_auc_score(y[val_idx], oof_std_lag)),
            "spline_logistic": float(roc_auc_score(y[val_idx], oof_std_spline)),
            "modeler_b_blend": float(roc_auc_score(y[val_idx], oof_std_blend)),
        },
        "n_features_main": len(PRUNED_MAIN_FEATURES),
        "n_features_lag1": len(PRUNED_LAG1_FEATURES),
        "seeds": SEEDS,
    }
    (OUTPUTS_DIR / "xgb_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved all Modeler B OOF/test arrays & xgb_meta.json to {OUTPUTS_DIR}. Total time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
