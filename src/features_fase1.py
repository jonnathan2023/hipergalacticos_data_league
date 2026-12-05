"""Phase 1 modular, leak-free feature engineering for Data League 2026 - Reto 1.

Builds on Daniel's proven domain base (`SELECTED_FEATURES` + all 5 native categoricals)
and adds verified high-leverage blocks cleanly partitioned for paired ablation testing:
  1. `PROFILE_LINK_FEATS`: INGRESO_CHANGED (86-94% target signal), DELTA/RATIO_1M_INGRESO,
     DEMO_CHANGED, PROFILE_DENSITY_MONTH (collision cluster indicator), HAS_LAG1, LINK_SCORE.
  2. `CALENDAR_DECODED_FEATS`: exact Oracle MONTHS_BETWEEN day-of-origination decoding (`k/31`)
     invariant across 30-day (Jun/Sep) and 31-day (May/Jul/Aug) months + integer floor tenures.
  3. `TRAJECTORY_AMORT_FEATS`: active-month-aware m6/m12/m24 tranche means, slopes, peak ratios,
     chained S(t-6)/S(t-12), and theoretical French amortization residual vs AVANCE_MONTO_MAX.
  4. `PANEL_EVENT_FEATS`: 1-month & fixed <=3m panel events (CREORI reset, DESEM/CREDITS jumps,
     unexpected balance jump, exact SALCAP(t)-SV(t-1), lag2 balance/card/consumo rolling deltas).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    CAT_COLS,
    DATE_COL,
    TARGET_COL,
    clean_base_features,
    load_raw_data,
)
from src.entity_resolver import resolve_entities  # noqa: E402
from src.model_lgbm import (  # noqa: E402
    LAG1_FEATURES as BASE_LAG1_FEATS,
    SELECTED_FEATURES as DANIEL_BASE_FEATS,
)

# Start from Daniel's 94 pruned domain features, explicitly adding the 2 dropped native categoricals
EXTRA_BASE_CATS = ["NIVEL_EDUCATIVO", "PEOR_CALIFICACION_RCC_ULT12M"]
HYGIENE_BASE_FEATS: list[str] = list(dict.fromkeys(DANIEL_BASE_FEATS + EXTRA_BASE_CATS))

PROFILE_LINK_FEATS: list[str] = [
    "HAS_LAG1",
    "LINK_SCORE",
    "PROFILE_DENSITY_MONTH",
    "IS_COLLISION_CLUSTER",
    "INGRESO_CHANGED",
    "INGRESO_UP_FLAG",
    "DELTA_1M_INGRESO",
    "ABS_DELTA_1M_INGRESO",
    "RATIO_1M_INGRESO",
    "DEMO_CHANGED",
]

CALENDAR_DECODED_FEATS: list[str] = [
    "VIG_CREORI_DIA_ORIG",
    "VIG_CREORI_SIN_DIA",
    "VIG_CREORI_COS_DIA",
    "VIG_CREORI_IS_QUINCENA",
    "VIG_CREORI_IS_MONTHEND",
    "PRIMER_DESEM_DIA_ORIG",
    "PRIMER_DESEM_SIN_DIA",
    "PRIMER_DESEM_COS_DIA",
]

TRAJECTORY_AMORT_FEATS: list[str] = [
    "TRAJ_MEAN_T2_T5",
    "TRAJ_MEAN_6_11",
    "TRAJ_MEAN_12_23",
    "TRAJ_SLOPE_NOW_VS_T2_5",
    "TRAJ_SLOPE_T2_5_VS_6_11",
    "TRAJ_SLOPE_6_11_VS_12_23",
    "TRAJ_NOW_TO_PEAK_TRAMO",
    "TRAJ_S_TMINUS6",
    "TRAJ_DELTA_S_T0_T6",
    "TRAJ_RATIO_S_T0_T6",
    "TRAJ_S_TMINUS12",
    "TRAJ_DELTA_S_T0_T12",
    "AMORT_FRENCH_THEO_PCT",
    "AMORT_FRENCH_RESIDUAL",
    "INTEREST_TO_INCOME",
    "PAID_TO_PENDING_CUO",
]

PANEL_EVENT_FEATS: list[str] = [
    "EVT_CREORI_RESET",
    "EVT_DESEM_JUMP",
    "EVT_CREDITS_JUMP",
    "EVT_BAL_VS_PAYMENT",
    "EXT_DEBT_T1_EXACT",
    "DELTA_1M_EXT_DEBT_EXACT",
    "DELTA_1M_NRO_PRODUCTOS",
    "HAS_LAG2",
    "DELTA_2M_SALDO_VIGENTE",
    "SALDO_VS_MEAN_2M_PREV",
    "DELTA_2M_MTOUSO_TARJ",
    "DELTA_2M_NROENT_DIR_CON",
]


def _decode_oracle_day(series: pd.Series, fechas: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """Decode invariant day-of-month (1..31) from Oracle MONTHS_BETWEEN fractional k/31."""
    vals = series.values
    is_30d = np.isin(fechas, ["2025-06-30", "2025-09-30"])
    days_m = np.where(is_30d, 30.0, 31.0)
    frac = np.mod(vals, 1.0)
    k31 = np.round(frac * 31.0)
    is_eom = np.isclose(k31, 0.0) | np.isnan(vals)
    dia = np.where(np.isnan(vals), np.nan, np.where(k31 == 0.0, 31.0, days_m - k31))
    dia = np.clip(dia, 1.0, 31.0)
    rad = 2.0 * np.pi * (dia - 1.0) / 31.0
    out = {
        f"{prefix}_DIA_ORIG": dia.astype(np.float32),
        f"{prefix}_SIN_DIA": np.sin(rad).astype(np.float32),
        f"{prefix}_COS_DIA": np.cos(rad).astype(np.float32),
    }
    if prefix == "VIG_CREORI":
        out["VIG_CREORI_IS_QUINCENA"] = np.where(np.isnan(dia), np.nan, ((dia >= 13.0) & (dia <= 17.0)).astype(np.float32))
        out["VIG_CREORI_IS_MONTHEND"] = np.where(np.isnan(vals), np.nan, (is_eom | (dia >= 28.0)).astype(np.float32))
    return out


def build_fase1_frames(
    force_recompute_entities: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Build complete clean Phase 1 Train & Test DataFrames + entity resolution arrays."""
    tr_raw, te_raw, _ = load_raw_data()
    tr_str, te_str = clean_base_features(tr_raw, te_raw, cat_mode="str")
    ent_arrays, _ = resolve_entities(tr_str, te_str, force_recompute=force_recompute_entities)

    tr_cat, te_cat = clean_base_features(tr_raw, te_raw, cat_mode="category")
    n_tr = len(tr_cat)
    cat_dtypes = {c: tr_cat[c].dtype for c in CAT_COLS}

    df_all = pd.concat([tr_cat, te_cat], axis=0, ignore_index=True)
    fechas = df_all[DATE_COL].values
    prev_idx = ent_arrays["prev_idx"]
    lag2_idx = ent_arrays["lag2_idx"]
    has_lag1 = ent_arrays["has_lag1"]
    link_score = ent_arrays["link_score"]

    # Preserve raw fractional Oracle tenures BEFORE flooring for calendar decoding
    vig_raw = df_all["MESES_VIG_CREORI_MIN"].copy()
    ent_raw = df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"].copy()

    # Base floor matching Daniel's stability setup (calibrated in ablation vs decoded calendar)
    df_all["MESES_VIG_CREORI_MIN"] = np.floor(vig_raw)
    df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"] = np.floor(ent_raw)

    cols: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 0. Daniel's Proven Base Domain Features (recomputed cleanly)
    # ------------------------------------------------------------------
    for w, std_c, cv_c in [
        ("6M", "SALDO_STDDEV_ENT_ULT6M", "SALDO_COEF_VAR_ENT_ULT6M"),
        ("12M", "SALDO_STDDEV_ENT_ULT12M", "SALDO_COEF_VAR_ENT_ULT12M"),
        ("24M", "SALDO_STDDEV_ENT_ULT24M", "SALDO_COEF_VAR_ENT_ULT24M"),
    ]:
        cv_v = df_all[cv_c].values
        safe_cv = np.where(cv_v > 1e-6, cv_v, 1.0)
        cols[f"IMPLIED_MEAN_SALDO_{w}"] = np.where(cv_v > 1e-6, df_all[std_c].values / safe_cv, df_all["SALDO_VIGENTE"].values)
    sv = df_all["SALDO_VIGENTE"].values
    salcap = df_all["SALCAP_TOT_RCC"].values
    ing = df_all["INGRESO"].values
    sow = df_all["SOW_ENT"].values
    tarj = df_all["MTOUSO_TARJETA_RCC"].values
    cons3 = df_all["SALDO_CONSUMO_PROM_RCC_ULT3M"].values
    conv12 = df_all["SALDO_CONVENIO_PROM_RCC_ULT12M"].values
    prom_inc = df_all["PROM_INC_RCC_ULT60M"].values
    m6, m12, m24 = cols["IMPLIED_MEAN_SALDO_6M"], cols["IMPLIED_MEAN_SALDO_12M"], cols["IMPLIED_MEAN_SALDO_24M"]

    cols["SALDO_VIG_TO_MEAN_6M"] = sv / (m6 + 1.0)
    cols["SALDO_VIG_TO_MEAN_12M"] = sv / (m12 + 1.0)
    cols["SALDO_VIG_TO_MEAN_24M"] = sv / (m24 + 1.0)
    cols["MEAN_6M_TO_12M"] = m6 / (m12 + 1.0)
    cols["SALDO_ACCEL_6M"] = (sv - m6) / (m12 + 100.0)
    cols["STDDEV_RATIO_6M_24M"] = df_all["SALDO_STDDEV_ENT_ULT6M"].values / (df_all["SALDO_STDDEV_ENT_ULT24M"].values + 1.0)
    cols["CV_RATIO_6M_24M"] = df_all["SALDO_COEF_VAR_ENT_ULT6M"].values / (df_all["SALDO_COEF_VAR_ENT_ULT24M"].values + 0.01)
    cols["CV_DIFF_6M_12M"] = df_all["SALDO_COEF_VAR_ENT_ULT6M"].values - df_all["SALDO_COEF_VAR_ENT_ULT12M"].values

    cols["EXT_SALDO_RCC"] = salcap - sv
    cols["EXT_SALDO_RCC_POS"] = np.maximum(cols["EXT_SALDO_RCC"], 0.0)
    cols["IMPLIED_EXT_SALDO_SOW"] = salcap * (1.0 - sow / 100.0)
    cols["IMPLIED_ENT_SALDO_SOW"] = salcap * (sow / 100.0)
    cols["ENT_RECENT_DELTA_PROXY"] = sv - cols["IMPLIED_ENT_SALDO_SOW"]
    cols["RATIO_SALDO_VIG_TO_RCC"] = sv / (salcap + 1.0)
    cols["SOW_DISCREPANCY"] = cols["RATIO_SALDO_VIG_TO_RCC"] * 100.0 - sow
    cols["CARD_SHARE_OF_CONSUMO"] = tarj / (cons3 + 1.0)
    cols["NON_CARD_CONSUMO_3M"] = cons3 - tarj
    cols["CONVENIO_SHARE_RCC"] = conv12 / (salcap + 1.0)
    cols["AVG_DEBT_PER_ENTITY"] = salcap / np.maximum(df_all["NROENT_TOT_RCC"].values, 1.0)
    cols["AVG_CARD_PER_ENTITY"] = tarj / np.maximum(df_all["NROENT_USO_TARJ_RCC"].values, 1.0)
    cols["CONSUMO3M_ENTITY_RATIO"] = df_all["NROENT_DIR_CONSUMO_RCC_3M"].values / np.maximum(df_all["NROENT_TOT_RCC"].values, 1.0)
    cols["CMAC_TREND"] = df_all["SALDO_CMAC_ENTRE_SALDOTOT"].values - df_all["SALDO_CMAC_ENTRE_SALDOTOT_3M"].values
    cols["RCC_GROWTH_AMOUNT"] = salcap * (df_all["RATIOSALDO_RCC_3M"].values / 100.0 - 1.0)
    cols["CONSUMO_SHARE_RCC"] = cons3 / (salcap + 1.0)
    cols["MORTGAGE_OTHER_DEBT_EST"] = np.maximum(salcap - cons3 - conv12, 0.0)
    cols["EXT_DEBT_PER_OTHER_ENT"] = cols["EXT_SALDO_RCC_POS"] / np.maximum(df_all["NROENT_TOT_RCC"].values - 1.0, 1.0)

    cols["DTI_RCC"] = salcap / (ing + 1.0)
    cols["DTI_ENT"] = sv / (ing + 1.0)
    cols["DTI_EXT"] = cols["EXT_SALDO_RCC_POS"] / (ing + 1.0)
    cols["CARD_TO_INCOME"] = tarj / (ing + 1.0)
    cols["CONSUMO_3M_TO_INCOME"] = cons3 / (ing + 1.0)
    cols["TICKET_TO_INCOME"] = df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"].values / (ing + 1.0)
    cols["PROM_INC_TO_INCOME"] = prom_inc / (ing + 1.0)
    cols["PROM_INC_TO_RCC"] = prom_inc / (salcap + 1.0)
    cols["CARD_TO_PROM_INC_RCC"] = tarj / (prom_inc + 1.0)
    mp_max = df_all["MESES_PENDIENTES_MAX"].values
    est_payment = sv / np.maximum(mp_max, 1.0)
    cols["PAYMENT_TO_INCOME"] = est_payment / (ing + 1.0)

    cols["PLAZO_MIN_ORI_MESES"] = df_all["PLAZO_MESES_MIN_ORI"].values / 30.4375
    cols["AVANCE_DIFF"] = df_all["AVANCE_MONTO_MAX"].values - df_all["AVANCE_CUO_TOT"].values
    cuo_pag = df_all["NRO_CUO_PAG_MIN"].values
    cols["REMAINING_TERM_RATIO"] = mp_max / np.maximum(mp_max + cuo_pag, 1.0)
    cols["TOTAL_TERM_EST"] = mp_max + cuo_pag
    cols["IMPLIED_DISB_COUNT_TOTAL"] = df_all["MONTO_DESEMBOLSADO_ENT"].values / (df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"].values + 1.0)
    cols["DESEM_PER_ACTIVE_MONTH"] = df_all["NRO_DESEMBOLSOS_ENT_ULT60M"].values / np.maximum(df_all["NRO_MESES_ACTIVO_ENT_ULT60M"].values, 1.0)
    ent_floor = df_all["ANTIGUEDAD_PRIMER_DESEM_ENT"].values
    cols["DESEM_FREQ_60M"] = df_all["NRO_DESEMBOLSOS_ENT_ULT60M"].values / np.maximum(np.minimum(ent_floor, 60.0), 1.0)
    cols["ACTIVE_DENSITY_60M"] = df_all["NRO_MESES_ACTIVO_ENT_ULT60M"].values / np.maximum(np.minimum(ent_floor, 60.0), 1.0)
    cols["SALDO_TO_MONTO_DESEM"] = sv / (df_all["MONTO_DESEMBOLSADO_ENT"].values + 1.0)
    cols["SALDO_TO_TICKET"] = sv / (df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"].values + 1.0)
    cols["TICKET_TO_PROM_INC_RCC"] = df_all["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"].values / (prom_inc + 1.0)
    cols["SALDO_PER_CREDIT_ENT"] = sv / np.maximum(df_all["NRO_CREDITOS_ACTUAL_ENT"].values, 1.0)
    orig_principal = sv / np.maximum(1.0 - df_all["AVANCE_MONTO_MAX"].values / 100.0, 0.05)
    cols["PAID_DOWN_AMOUNT_EST"] = np.maximum(orig_principal - sv, 0.0)
    cols["TENURE_SPAN_ENT"] = ent_floor - df_all["MESES_VIG_CREORI_MIN"].values
    cols["ELAPSED_TERM_FRAC"] = df_all["MESES_VIG_CREORI_MIN"].values / np.maximum(cols["PLAZO_MIN_ORI_MESES"], 1.0)
    cols["AGE_AT_SF_START"] = df_all["EDAD"].values - df_all["ANTIGUEDAD_SF_CAPPED"].values / 12.0
    cols["TASA_SPREAD_ENT"] = df_all["TASA_MAX_ENT"].values - df_all["TASA_MIN_ENT"].values

    # Base 12 lag1 features (using clean 1-to-1 prev_idx)
    valid1 = prev_idx != -1
    sp1 = np.maximum(prev_idx, 0)
    for c in [
        "SALDO_VIGENTE",
        "SOW_ENT",
        "SALCAP_TOT_RCC",
        "NROENT_DIR_CONSUMO_RCC_3M",
        "MTOUSO_TARJETA_RCC",
        "RATIOSALDO_RCC_3M",
        "SALDO_CONSUMO_PROM_RCC_ULT3M",
        "NROENT_USO_TARJ_RCC",
        "AVANCE_MONTO_MAX",
    ]:
        v = df_all[c].values
        cols[f"DELTA_1M_{c}"] = np.where(valid1, v - v[sp1], np.nan)
    cols["RATIO_1M_SALDO_VIGENTE"] = np.where(valid1, sv / (sv[sp1] + 10.0), np.nan)
    cols["RATIO_1M_SALCAP_TOT_RCC"] = np.where(valid1, salcap / (salcap[sp1] + 10.0), np.nan)
    cols["RATIO_1M_MTOUSO_TARJ"] = np.where(valid1, (tarj + 10.0) / (tarj[sp1] + 10.0), np.nan)

    # ------------------------------------------------------------------
    # 1. PROFILE_LINK_FEATS (INGRESO_CHANGED + collision density)
    # ------------------------------------------------------------------
    cols["HAS_LAG1"] = has_lag1.astype(np.float32)
    cols["LINK_SCORE"] = np.where(valid1, link_score, np.nan).astype(np.float32)

    prof_dens = df_all.groupby([DATE_COL, "PSEUDO_CLIENT_ID"])[DATE_COL].transform("count").values
    cols["PROFILE_DENSITY_MONTH"] = prof_dens.astype(np.float32)
    cols["IS_COLLISION_CLUSTER"] = (prof_dens > 1).astype(np.float32)

    ing_p = ing[sp1]
    both_ing_ok = valid1 & (~np.isnan(ing)) & (~np.isnan(ing_p))
    d_ing = np.where(both_ing_ok, ing - ing_p, np.nan)
    cols["INGRESO_CHANGED"] = np.where(valid1, np.where(both_ing_ok & (np.abs(d_ing) > 1.0), 1.0, 0.0), np.nan).astype(np.float32)
    cols["INGRESO_UP_FLAG"] = np.where(valid1, np.where(both_ing_ok & (d_ing > 1.0), 1.0, 0.0), np.nan).astype(np.float32)
    cols["DELTA_1M_INGRESO"] = d_ing.astype(np.float32)
    cols["ABS_DELTA_1M_INGRESO"] = np.abs(d_ing).astype(np.float32)
    cols["RATIO_1M_INGRESO"] = np.where(both_ing_ok, (ing + 10.0) / (np.maximum(ing_p, 0.0) + 10.0), np.nan).astype(np.float32)

    ec_s = df_all["ESTADO_CIVIL"].astype(str).values
    tv_s = df_all["TIPO_VIVIENDA"].astype(str).values
    ne_s = df_all["NIVEL_EDUCATIVO"].astype(str).values
    demo_chg = (
        (ec_s != ec_s[sp1])
        | (tv_s != tv_s[sp1])
        | ((ne_s != ne_s[sp1]) & (ne_s != "__MISSING__") & (ne_s[sp1] != "__MISSING__"))
    )
    cols["DEMO_CHANGED"] = np.where(valid1, demo_chg.astype(np.float32), np.nan).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. CALENDAR_DECODED_FEATS (invariant day of month from k/31)
    # ------------------------------------------------------------------
    cols.update(_decode_oracle_day(vig_raw, fechas, "VIG_CREORI"))
    cols.update(_decode_oracle_day(ent_raw, fechas, "PRIMER_DESEM"))

    # ------------------------------------------------------------------
    # 3. TRAJECTORY_AMORT_FEATS (active-month-aware m6/m12/m24 + French amort)
    # ------------------------------------------------------------------
    sv_t1_proxy = np.where(valid1, sv[sp1], np.maximum(cols["IMPLIED_ENT_SALDO_SOW"], 0.0))
    n_act60 = df_all["NRO_MESES_ACTIVO_ENT_ULT60M"].values
    ok6 = (~np.isnan(ent_raw.values)) & (ent_raw.values >= 6.0) & (n_act60 >= 6.0) & (df_all["SALDO_COEF_VAR_ENT_ULT6M"].values > 1e-6)
    ok12 = (~np.isnan(ent_raw.values)) & (ent_raw.values >= 12.0) & (n_act60 >= 12.0) & (df_all["SALDO_COEF_VAR_ENT_ULT12M"].values > 1e-6)
    ok24 = (~np.isnan(ent_raw.values)) & (ent_raw.values >= 24.0) & (n_act60 >= 24.0) & (df_all["SALDO_COEF_VAR_ENT_ULT24M"].values > 1e-6)

    tramo_2_5 = np.where(ok6, np.maximum((6.0 * m6 - sv - sv_t1_proxy) / 4.0, 0.0), np.nan)
    tramo_6_11 = np.where(ok12 & ok6, np.maximum((12.0 * m12 - 6.0 * m6) / 6.0, 0.0), np.nan)
    tramo_12_23 = np.where(ok24 & ok12, np.maximum((24.0 * m24 - 12.0 * m12) / 12.0, 0.0), np.nan)

    cols["TRAJ_MEAN_T2_T5"] = tramo_2_5.astype(np.float32)
    cols["TRAJ_MEAN_6_11"] = tramo_6_11.astype(np.float32)
    cols["TRAJ_MEAN_12_23"] = tramo_12_23.astype(np.float32)
    cols["TRAJ_SLOPE_NOW_VS_T2_5"] = ((sv - tramo_2_5) / (m6 + 100.0)).astype(np.float32)
    cols["TRAJ_SLOPE_T2_5_VS_6_11"] = ((tramo_2_5 - tramo_6_11) / (m12 + 100.0)).astype(np.float32)
    cols["TRAJ_SLOPE_6_11_VS_12_23"] = ((tramo_6_11 - tramo_12_23) / (m24 + 100.0)).astype(np.float32)

    stacked_tr = np.vstack([sv, np.nan_to_num(tramo_2_5, nan=-1.0), np.nan_to_num(tramo_6_11, nan=-1.0), np.nan_to_num(tramo_12_23, nan=-1.0)])
    peak_tr = np.max(stacked_tr, axis=0)
    cols["TRAJ_NOW_TO_PEAK_TRAMO"] = (sv / (peak_tr + 10.0)).astype(np.float32)

    ok_t6 = valid1 & ok6 & ok6[sp1] & (ent_raw.values >= 7.0)
    s_t6 = np.where(ok_t6, np.maximum(sv - 6.0 * (m6 - m6[sp1]), 0.0), np.nan)
    cols["TRAJ_S_TMINUS6"] = s_t6.astype(np.float32)
    cols["TRAJ_DELTA_S_T0_T6"] = (sv - s_t6).astype(np.float32)
    cols["TRAJ_RATIO_S_T0_T6"] = ((sv + 10.0) / (s_t6 + 10.0)).astype(np.float32)

    ok_t12 = valid1 & ok12 & ok12[sp1] & (ent_raw.values >= 13.0)
    s_t12 = np.where(ok_t12, np.maximum(sv - 12.0 * (m12 - m12[sp1]), 0.0), np.nan)
    cols["TRAJ_S_TMINUS12"] = s_t12.astype(np.float32)
    cols["TRAJ_DELTA_S_T0_T12"] = (sv - s_t12).astype(np.float32)

    # Theoretical French amortization vs AVANCE_MONTO_MAX
    tea = np.clip(df_all["TASA_MAXIMA_ACTUAL_ENT"].values / 100.0, 0.0, 2.0)
    rm = np.power(1.0 + tea, 1.0 / 12.0) - 1.0
    n_tot = np.maximum(cols["TOTAL_TERM_EST"], 1.0)
    k_cuo = np.clip(cuo_pag, 0.0, n_tot)
    low_r = np.isnan(rm) | (rm < 1e-5)
    rm_safe = np.where(low_r, 0.01, rm)
    num_f = np.power(1.0 + rm_safe, k_cuo) - 1.0
    den_f = np.maximum(np.power(1.0 + rm_safe, n_tot) - 1.0, 1e-8)
    theo_frac = np.where(low_r, k_cuo / n_tot, num_f / den_f)
    theo_pct = np.clip(100.0 * theo_frac, 0.0, 100.0)
    cols["AMORT_FRENCH_THEO_PCT"] = np.where(np.isnan(mp_max) | np.isnan(cuo_pag), np.nan, theo_pct).astype(np.float32)
    cols["AMORT_FRENCH_RESIDUAL"] = (df_all["AVANCE_MONTO_MAX"].values - cols["AMORT_FRENCH_THEO_PCT"]).astype(np.float32)

    cols["INTEREST_TO_INCOME"] = ((sv * rm) / (ing + 1.0)).astype(np.float32)
    cols["PAID_TO_PENDING_CUO"] = (cuo_pag / np.maximum(mp_max, 1.0)).astype(np.float32)

    # ------------------------------------------------------------------
    # 4. PANEL_EVENT_FEATS (1m & fixed <=3m window events)
    # ------------------------------------------------------------------
    vig_fl = df_all["MESES_VIG_CREORI_MIN"].values
    cols["EVT_CREORI_RESET"] = np.where(valid1, (vig_fl < vig_fl[sp1]).astype(np.float32), np.nan).astype(np.float32)

    desem60 = df_all["NRO_DESEMBOLSOS_ENT_ULT60M"].values
    cred_act = df_all["NRO_CREDITOS_ACTUAL_ENT"].values
    prod_tot = df_all["NRO_PRODUCTOS_ENT_ULTTOTAL"].values
    cols["EVT_DESEM_JUMP"] = np.where(valid1, desem60 - desem60[sp1], np.nan).astype(np.float32)
    cols["EVT_CREDITS_JUMP"] = np.where(valid1, cred_act - cred_act[sp1], np.nan).astype(np.float32)
    cols["DELTA_1M_NRO_PRODUCTOS"] = np.where(valid1, prod_tot - prod_tot[sp1], np.nan).astype(np.float32)

    cols["EVT_BAL_VS_PAYMENT"] = np.where(valid1, (sv - sv[sp1]) / (est_payment + 50.0), np.nan).astype(np.float32)

    ext_exact_t1 = np.where(valid1, salcap - sv[sp1], np.nan)
    cols["EXT_DEBT_T1_EXACT"] = ext_exact_t1.astype(np.float32)

    # Lag2 (fixed 3m panel window: t, t-1, t-2)
    valid2 = lag2_idx != -1
    sp2 = np.maximum(lag2_idx, 0)
    cols["HAS_LAG2"] = valid2.astype(np.float32)
    cols["DELTA_1M_EXT_DEBT_EXACT"] = np.where(valid2, ext_exact_t1 - ext_exact_t1[sp1], np.nan).astype(np.float32)
    cols["DELTA_2M_SALDO_VIGENTE"] = np.where(valid2, sv - sv[sp2], np.nan).astype(np.float32)
    cols["SALDO_VS_MEAN_2M_PREV"] = np.where(valid2, sv - 0.5 * (sv[sp1] + sv[sp2]), np.nan).astype(np.float32)
    cols["DELTA_2M_MTOUSO_TARJ"] = np.where(valid2, tarj - tarj[sp2], np.nan).astype(np.float32)
    n_dir = df_all["NROENT_DIR_CONSUMO_RCC_3M"].values
    cols["DELTA_2M_NROENT_DIR_CON"] = np.where(valid2, n_dir - n_dir[sp2], np.nan).astype(np.float32)

    # Combine cleanly without DataFrame fragmentation
    new_df = pd.DataFrame(cols, index=df_all.index)
    keep_old = [c for c in df_all.columns if c not in new_df.columns]
    df_all = pd.concat([df_all[keep_old], new_df], axis=1)

    tr_out = df_all.iloc[:n_tr].copy()
    te_out = df_all.iloc[n_tr:].drop(columns=[TARGET_COL], errors="ignore").reset_index(drop=True)
    for c, dt in cat_dtypes.items():
        tr_out[c] = tr_out[c].astype(dt)
        te_out[c] = te_out[c].astype(dt)

    return tr_out, te_out, ent_arrays


if __name__ == "__main__":
    tr_f1, te_f1, _ = build_fase1_frames()
    print(f"Built Fase 1 frames cleanly: train={tr_f1.shape}, test={te_f1.shape}")
