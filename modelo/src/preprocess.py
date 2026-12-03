"""Fase 1: Preprocesamiento limpio, reconstruccion de CLIENT_KEY, bloques de
features financieras y longitudinales causales, y auditoria pre-modelado.

REGLAS ANTI-LEAKAGE:
- No usa TARGET en ninguna transformacion ni feature.
- No calcula estadisticas agregadas sobre Val_OOT (Ago) ni Test (Sep).
- Corrige PLAZO_MESES_MIN_ORI (dias -> meses) y capea ANTIGÜEDAD_SF (<= 225).
- Deltas longitudinales (t vs t-1) estrictamente hacia atras y sin usar TARGET.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PROC_DIR = ROOT / "modelo" / "processed"
REPORTS_DIR = ROOT / "modelo" / "reports"

TRAIN_MONTHS = ["2025-05-31", "2025-06-30", "2025-07-31"]
VAL_MONTH = "2025-08-31"
TEST_MONTH = "2025-09-30"

FECHA_TO_IDX = {
    "2025-05-31": 0,
    "2025-06-30": 1,
    "2025-07-31": 2,
    "2025-08-31": 3,
    "2025-09-30": 4,
}


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula estadistico KS entre dos arreglos numericos ignorando NaNs."""
    a = np.sort(a[~np.isnan(a)])
    b = np.sort(b[~np.isnan(b)])
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def assign_client_keys(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Reconstruye CLIENT_KEY garantizando cero colisiones dentro del mismo mes."""
    out = df.copy()
    m_idx = out["FECHA"].map(FECHA_TO_IDX)
    sf_orig = out["ANTIGÜEDAD_SF"] - m_idx
    desem_orig = (out["ANTIGUEDAD_PRIMER_DESEM_ENT"] - m_idx).round(0)

    has_base = (
        out["GENERO"].notna()
        & out["INGRESO"].notna()
        & sf_orig.notna()
        & desem_orig.notna()
    )

    base_key = pd.Series(index=out.index, dtype="object")
    base_key.loc[has_base] = (
        out.loc[has_base, "GENERO"].astype(str)
        + "|"
        + out.loc[has_base, "INGRESO"].round(2).astype(str)
        + "|"
        + sf_orig.loc[has_base].astype(int).astype(str)
        + "|"
        + desem_orig.loc[has_base].astype(int).astype(str)
    )

    # Detectar llaves que colisionan en el mismo mes (distintas personas con misma llave base)
    month_counts = out.assign(_bk=base_key).groupby(["FECHA", "_bk"])["_bk"].transform("count")
    ambiguous_mask = has_base & (month_counts > 1)

    # Intentar desambiguar colisiones usando atributos extra estables (ESTADO_CIVIL, TIPO_VIVIENDA, PLAZO_MESES_MIN_ORI)
    ext_key = (
        base_key.fillna("")
        + "|"
        + out["ESTADO_CIVIL"].fillna("_").astype(str)
        + "|"
        + out["TIPO_VIVIENDA"].fillna("_").astype(str)
        + "|"
        + out["PLAZO_MESES_MIN_ORI"].astype(str)
    )
    ext_counts = out.assign(_ek=ext_key).groupby(["FECHA", "_ek"])["_ek"].transform("count")

    final_key = pd.Series(index=out.index, dtype="object")
    clean_base = has_base & (~ambiguous_mask)
    clean_ext = ambiguous_mask & (ext_counts == 1)

    final_key.loc[clean_base] = "K1_" + base_key.loc[clean_base]
    final_key.loc[clean_ext] = "K2_" + ext_key.loc[clean_ext]
    # Filas sin llave o aun ambiguas reciben ID propio por registro (no se mezclan con nadie)
    fallback_mask = final_key.isna()
    final_key.loc[fallback_mask] = "ROW_" + out.loc[fallback_mask, "ID_REGISTRO"].astype(str)

    out["CLIENT_KEY"] = final_key
    out["m_idx"] = m_idx

    # Auditoria fisica rapida en pares Jul->Ago vinculados
    jul = out[out["FECHA"] == "2025-07-31"].set_index("CLIENT_KEY")
    ago = out[out["FECHA"] == "2025-08-31"].set_index("CLIENT_KEY")
    common = jul.index.intersection(ago.index)
    d_edad = ago.loc[common, "EDAD"] - jul.loc[common, "EDAD"]
    d_act = ago.loc[common, "NRO_MESES_ACTIVO_ENT_ULT60M"] - jul.loc[common, "NRO_MESES_ACTIVO_ENT_ULT60M"]

    audit = {
        "total_rows": int(len(out)),
        "clean_k1_rows": int(clean_base.sum()),
        "disambiguated_k2_rows": int(clean_ext.sum()),
        "singleton_row_fallback": int(fallback_mask.sum()),
        "unique_client_keys": int(out["CLIENT_KEY"].nunique()),
        "same_month_collisions_after_fix": int(
            (out.groupby(["FECHA", "CLIENT_KEY"]).size() > 1).sum()
        ),
        "jul_ago_matched_pairs": int(len(common)),
        "jul_ago_edad_ok_pct": round(float(d_edad.isin([0, 1]).mean() * 100), 4),
        "jul_ago_meses_activo_ok_pct": round(float(d_act.isin([0, 1]).mean() * 100), 4),
    }
    return out, audit


def apply_base_cleaning_and_row_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Aplica limpieza fiel al diccionario y genera bloques transversales por fila."""
    out = df.copy()

    # 1. Banderas de nulidad informativa (antes de imputar o transformar)
    out["miss_desem_block"] = out["ANTIGUEDAD_PRIMER_DESEM_ENT"].isna().astype(np.int8)
    out["miss_prom_inc_rcc"] = out["PROM_INC_RCC_ULT60M"].isna().astype(np.int8)
    out["miss_ingreso"] = out["INGRESO"].isna().astype(np.int8)
    out["miss_nro_desem_60m"] = out["NRO_DESEMBOLSOS_ENT_ULT60M"].isna().astype(np.int8)
    out["miss_nivel_educativo"] = out["NIVEL_EDUCATIVO"].isna().astype(np.int8)
    out["miss_rcc_core"] = out["SALCAP_TOT_RCC"].isna().astype(np.int8)

    # 2. Correcciones del diccionario y neutralizacion de fuga temporal
    out["PLAZO_MIN_ORI_MESES"] = out["PLAZO_MESES_MIN_ORI"] / 30.4375
    out["ANTIGUEDAD_SF_CAPPED"] = np.minimum(out["ANTIGÜEDAD_SF"], 225.0)
    out["ANTIGUEDAD_SF_AT_CAP"] = (out["ANTIGÜEDAD_SF"] >= 226.0).astype(np.int8)
    out["es_avance_negativo"] = (out["AVANCE_MONTO_MAX"] < 0).astype(np.int8)

    # Categoricas limpias + escala ordinal RCC
    for c in ["NIVEL_EDUCATIVO", "TIPO_VIVIENDA", "ESTADO_CIVIL", "GENERO", "PEOR_CALIFICACION_RCC_ULT12M"]:
        out[c] = out[c].fillna("__MISSING__").astype(str)

    calif_map = {
        "0.NORMAL": 0,
        "1.CPP": 1,
        "2.DEFICIENTE": 2,
        "3.DUDOSO": 3,
        "4.EN PERDIDA": 4,
        "8.SIN CALIFICACION": -1,
    }
    out["PEOR_CALIF_RCC_ORD"] = out["PEOR_CALIFICACION_RCC_ULT12M"].map(calif_map).fillna(-1).astype(np.int8)
    out["es_normal_12m"] = (out["PEOR_CALIFICACION_RCC_ULT12M"] == "0.NORMAL").astype(np.int8)
    out["tiene_tarjeta_rcc"] = (out["NROENT_USO_TARJ_RCC"].fillna(0) > 0).astype(np.int8)
    out["tiene_convenio_rcc"] = (out["SALDO_CONVENIO_PROM_RCC_ULT12M"].fillna(0) > 0).astype(np.int8)
    out["tiene_atraso_rcc"] = (out["PEOR_ATRASO_RCC"].fillna(0) > 0).astype(np.int8)

    # Eliminar columnas crudas que inducen fuga de fecha o error de unidad
    out = out.drop(columns=["ANTIGÜEDAD_SF", "PLAZO_MESES_MIN_ORI"])

    # 3. Bloque 1: Capacidad financiera, competencia y mezcla de deuda
    out["DEUDA_EXT_RCC"] = np.maximum(out["SALCAP_TOT_RCC"] - out["SALDO_VIGENTE"], 0.0)
    out["FLAG_SALDO_ENT_GT_RCC"] = (out["SALDO_VIGENTE"] > out["SALCAP_TOT_RCC"]).fillna(False).astype(np.int8)
    out["DEUDA_EXT_POR_ENT"] = out["DEUDA_EXT_RCC"] / np.maximum(out["NROENT_TOT_RCC"] - 1.0, 1.0)
    out["SALCAP_SOBRE_INGRESO"] = out["SALCAP_TOT_RCC"] / (out["INGRESO"] + 1.0)
    out["SALDO_VIG_SOBRE_INGRESO"] = out["SALDO_VIGENTE"] / (out["INGRESO"] + 1.0)
    out["TARJETA_SOBRE_INGRESO"] = out["MTOUSO_TARJETA_RCC"] / (out["INGRESO"] + 1.0)
    out["CUOTA_EST_MENSUAL"] = out["SALDO_VIGENTE"] / np.maximum(out["MESES_PENDIENTES_MAX"], 1.0)
    out["CUOTA_SOBRE_INGRESO"] = out["CUOTA_EST_MENSUAL"] / (out["INGRESO"] + 1.0)
    out["TARJETA_SHARE_DEUDA"] = out["MTOUSO_TARJETA_RCC"] / (out["SALCAP_TOT_RCC"] + 1.0)
    out["CONVENIO_SHARE_DEUDA"] = out["SALDO_CONVENIO_PROM_RCC_ULT12M"] / (out["SALCAP_TOT_RCC"] + 1.0)
    out["CONSUMO3M_SHARE_DEUDA"] = out["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (out["SALCAP_TOT_RCC"] + 1.0)
    out["ES_EXCLUSIVO_SOW100"] = (out["SOW_ENT"] >= 99.99).astype(np.int8)
    out["ES_SOLO_CMAC"] = (out["SALDO_CMAC_ENTRE_SALDOTOT"] >= 99.99).fillna(False).astype(np.int8)
    out["DEUDA_NO_CMAC_EST"] = out["SALCAP_TOT_RCC"] * (1.0 - out["SALDO_CMAC_ENTRE_SALDOTOT"] / 100.0)
    ratio_sow_calc = np.clip((out["SALDO_VIGENTE"] / (out["SALCAP_TOT_RCC"] + 1e-6)) * 100.0, 0.0, 100.0)
    out["DIFF_SOW_VS_SALDO_RATIO"] = out["SOW_ENT"] - ratio_sow_calc
    out["DIFF_SALDO_CONT_VS_RCC_ENT"] = out["SALDO_VIGENTE"] - (out["SOW_ENT"] / 100.0) * out["SALCAP_TOT_RCC"]

    # 4. Bloque 2: Tasas, plazos, ciclo de retanqueo y aceleracion
    out["TASA_SPREAD_ENT"] = out["TASA_MAX_ENT"] - out["TASA_MIN_ENT"]
    out["TASA_ACTUAL_VS_MIN"] = out["TASA_MAXIMA_ACTUAL_ENT"] - out["TASA_MIN_ENT"]
    out["TASA_ACTUAL_VS_MAX"] = out["TASA_MAXIMA_ACTUAL_ENT"] - out["TASA_MAX_ENT"]
    out["GAP_AVANCE_CUO_MONTO"] = out["AVANCE_CUO_TOT"] - out["AVANCE_MONTO_MAX"]
    out["RATIO_VIG_PLAZO_ORI"] = out["MESES_VIG_CREORI_MIN"] / np.maximum(out["PLAZO_MIN_ORI_MESES"], 1.0)
    out["PROX_FIN_CREDITO_3M"] = (out["MESES_PENDIENTES_MAX"] <= 3).fillna(False).astype(np.int8)
    out["DESEM_POR_PRODUCTO"] = out["MONTO_DESEMBOLSADO_ENT"] / np.maximum(out["NRO_PRODUCTOS_ENT_ULTTOTAL"], 1.0)
    out["FREQ_DESEM_ANUAL"] = out["NRO_DESEMBOLSOS_ENT_ULT60M"] / np.clip(out["ANTIGUEDAD_PRIMER_DESEM_ENT"] / 12.0, 0.25, 5.0)
    out["CANCELO_ENT_DIR_3M"] = np.maximum(out["NROENT_DIR_CONSUMO_RCC_3M"] - out["NROENT_TOT_RCC"], 0.0)
    out["DIFF_ANTIG_ENT_SF"] = out["ANTIGUEDAD_PRIMER_DESEM_ENT"] - out["ANTIGUEDAD_SF_CAPPED"]
    out["ACCEL_SALDO_STD_6_24"] = out["SALDO_STDDEV_ENT_ULT6M"] / (out["SALDO_STDDEV_ENT_ULT24M"] + 1.0)
    out["ACCEL_CV_6_24"] = out["SALDO_COEF_VAR_ENT_ULT6M"] / (out["SALDO_COEF_VAR_ENT_ULT24M"] + 1e-4)
    out["MIGRACION_CMAC_3M"] = out["SALDO_CMAC_ENTRE_SALDOTOT"] - out["SALDO_CMAC_ENTRE_SALDOTOT_3M"]

    block1_cols = [
        "DEUDA_EXT_RCC", "FLAG_SALDO_ENT_GT_RCC", "DEUDA_EXT_POR_ENT",
        "SALCAP_SOBRE_INGRESO", "SALDO_VIG_SOBRE_INGRESO", "TARJETA_SOBRE_INGRESO",
        "CUOTA_EST_MENSUAL", "CUOTA_SOBRE_INGRESO", "TARJETA_SHARE_DEUDA",
        "CONVENIO_SHARE_DEUDA", "CONSUMO3M_SHARE_DEUDA", "ES_EXCLUSIVO_SOW100",
        "ES_SOLO_CMAC", "DEUDA_NO_CMAC_EST", "DIFF_SOW_VS_SALDO_RATIO",
        "DIFF_SALDO_CONT_VS_RCC_ENT",
    ]
    block2_cols = [
        "TASA_SPREAD_ENT", "TASA_ACTUAL_VS_MIN", "TASA_ACTUAL_VS_MAX",
        "GAP_AVANCE_CUO_MONTO", "RATIO_VIG_PLAZO_ORI", "PROX_FIN_CREDITO_3M",
        "DESEM_POR_PRODUCTO", "FREQ_DESEM_ANUAL", "CANCELO_ENT_DIR_3M",
        "DIFF_ANTIG_ENT_SF", "ACCEL_SALDO_STD_6_24", "ACCEL_CV_6_24",
        "MIGRACION_CMAC_3M",
    ]
    hygiene_new_cols = [
        "miss_desem_block", "miss_prom_inc_rcc", "miss_ingreso",
        "miss_nro_desem_60m", "miss_nivel_educativo", "miss_rcc_core",
        "PLAZO_MIN_ORI_MESES", "ANTIGUEDAD_SF_CAPPED", "ANTIGUEDAD_SF_AT_CAP",
        "es_avance_negativo", "PEOR_CALIF_RCC_ORD", "es_normal_12m",
        "tiene_tarjeta_rcc", "tiene_convenio_rcc", "tiene_atraso_rcc",
    ]

    groups = {
        "hygiene_new": hygiene_new_cols,
        "block1_financial": block1_cols,
        "block2_cycle": block2_cols,
    }
    return out, groups


def add_causal_panel_deltas(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Calcula deltas t vs t-1 por CLIENT_KEY (solo hacia atras y sin TARGET)."""
    lag_source_cols = [
        "SALCAP_TOT_RCC",
        "SALDO_VIGENTE",
        "NROENT_TOT_RCC",
        "NROENT_USO_TARJ_RCC",
        "MTOUSO_TARJETA_RCC",
        "SOW_ENT",
        "NRO_DESEMBOLSOS_ENT_ULT60M",
        "RATIOSALDO_RCC_3M",
        "TASA_MAXIMA_ACTUAL_ENT",
    ]

    prev_df = df[["CLIENT_KEY", "m_idx"] + lag_source_cols].copy()
    prev_df["m_idx"] = prev_df["m_idx"] + 1  # alinear mes t-1 con mes t
    rename_map = {c: f"{c}__prev1" for c in lag_source_cols}
    prev_df = prev_df.rename(columns=rename_map)

    merged = df.merge(prev_df, on=["CLIENT_KEY", "m_idx"], how="left", validate="one_to_one")

    merged["has_prev_1m"] = merged["SALCAP_TOT_RCC__prev1"].notna().astype(np.int8)
    merged["d1_SALCAP_TOT_RCC"] = merged["SALCAP_TOT_RCC"] - merged["SALCAP_TOT_RCC__prev1"]
    merged["d1_SALCAP_PCT"] = merged["d1_SALCAP_TOT_RCC"] / (merged["SALCAP_TOT_RCC__prev1"] + 100.0)
    merged["d1_SALDO_VIGENTE"] = merged["SALDO_VIGENTE"] - merged["SALDO_VIGENTE__prev1"]
    merged["d1_NROENT_TOT_RCC"] = merged["NROENT_TOT_RCC"] - merged["NROENT_TOT_RCC__prev1"]
    merged["d1_NROENT_USO_TARJ_RCC"] = merged["NROENT_USO_TARJ_RCC"] - merged["NROENT_USO_TARJ_RCC__prev1"]
    merged["d1_MTOUSO_TARJETA_RCC"] = merged["MTOUSO_TARJETA_RCC"] - merged["MTOUSO_TARJETA_RCC__prev1"]
    merged["d1_SOW_ENT"] = merged["SOW_ENT"] - merged["SOW_ENT__prev1"]
    merged["d1_NRO_DESEMBOLSOS_ENT"] = merged["NRO_DESEMBOLSOS_ENT_ULT60M"] - merged["NRO_DESEMBOLSOS_ENT_ULT60M__prev1"]
    merged["d1_RATIOSALDO_RCC_3M"] = merged["RATIOSALDO_RCC_3M"] - merged["RATIOSALDO_RCC_3M__prev1"]
    merged["d1_TASA_MAXIMA_ACTUAL_ENT"] = merged["TASA_MAXIMA_ACTUAL_ENT"] - merged["TASA_MAXIMA_ACTUAL_ENT__prev1"]

    # Eliminar columnas crudas prev1 para mantener espacio compacto (se conservan los deltas)
    merged = merged.drop(columns=list(rename_map.values()))

    panel_cols = [
        "has_prev_1m",
        "d1_SALCAP_TOT_RCC",
        "d1_SALCAP_PCT",
        "d1_SALDO_VIGENTE",
        "d1_NROENT_TOT_RCC",
        "d1_NROENT_USO_TARJ_RCC",
        "d1_MTOUSO_TARJETA_RCC",
        "d1_SOW_ENT",
        "d1_NRO_DESEMBOLSOS_ENT",
        "d1_RATIOSALDO_RCC_3M",
        "d1_TASA_MAXIMA_ACTUAL_ENT",
    ]
    return merged, panel_cols


def audit_processed_features(
    df: pd.DataFrame, feature_cols: list[str], new_cols: list[str]
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Audita infinitos, correlacion en Train_Base/Val_OOT y drift KS hacia Test."""
    tr = df[df["FECHA"].isin(TRAIN_MONTHS)]
    va = df[df["FECHA"] == VAL_MONTH]
    te = df[df["FECHA"] == TEST_MONTH]

    num_feats = [c for c in feature_cols if df[c].dtype != "object"]
    inf_counts = {c: int(np.isinf(df[c].to_numpy(dtype=float)).sum()) for c in num_feats}
    inf_nonzero = {k: v for k, v in inf_counts.items() if v > 0}

    rows = []
    for c in new_cols:
        if df[c].dtype == "object":
            continue
        s_tr = tr[c].to_numpy(dtype=float)
        s_va = va[c].to_numpy(dtype=float)
        s_te = te[c].to_numpy(dtype=float)

        corr_tr = float(tr[c].corr(tr["TARGET"])) if tr[c].nunique() > 1 else 0.0
        corr_va = float(va[c].corr(va["TARGET"])) if va[c].nunique() > 1 else 0.0
        rows.append(
            {
                "feature": c,
                "null_pct_tr": round(float(tr[c].isna().mean() * 100), 2),
                "null_pct_va": round(float(va[c].isna().mean() * 100), 2),
                "null_pct_te": round(float(te[c].isna().mean() * 100), 2),
                "corr_tr": round(corr_tr, 4),
                "corr_va": round(corr_va, 4),
                "same_sign": bool((corr_tr == 0 and corr_va == 0) or (corr_tr * corr_va > 0)),
                "ks_tr_vs_val": round(ks_statistic(s_tr, s_va), 4),
                "ks_tr_vs_test": round(ks_statistic(s_tr, s_te), 4),
                "ks_val_vs_test": round(ks_statistic(s_va, s_te), 4),
            }
        )

    audit_df = pd.DataFrame(rows).sort_values("corr_tr", key=lambda s: s.abs(), ascending=False)
    summary = {
        "n_train_rows": int(len(tr) + len(va)),
        "n_train_base_rows": int(len(tr)),
        "n_val_oot_rows": int(len(va)),
        "n_test_rows": int(len(te)),
        "n_total_features": int(len(feature_cols)),
        "n_new_features": int(len(new_cols)),
        "inf_columns": inf_nonzero,
        "has_prev_1m_rate_by_month": df.groupby("FECHA")["has_prev_1m"].mean().round(4).to_dict(),
    }
    return audit_df, summary


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "entrenamiento.csv", low_memory=False)
    test = pd.read_csv(DATA_DIR / "prueba.csv", low_memory=False)
    test["TARGET"] = np.nan

    full = pd.concat([train, test], ignore_index=True)

    # 1. Reconstruir CLIENT_KEY
    full, client_audit = assign_client_keys(full)

    # 2. Limpieza y bloques transversales
    full, groups = apply_base_cleaning_and_row_features(full)

    # 3. Deltas causales del panel (t vs t-1, sin TARGET)
    full, panel_cols = add_causal_panel_deltas(full)
    groups["block3_panel_deltas"] = panel_cols

    meta_cols = ["ID_REGISTRO", "FECHA", "TARGET", "CLIENT_KEY", "m_idx"]
    feature_cols = [c for c in full.columns if c not in meta_cols]
    new_cols = (
        groups["hygiene_new"]
        + groups["block1_financial"]
        + groups["block2_cycle"]
        + groups["block3_panel_deltas"]
    )
    raw_kept_cols = [c for c in feature_cols if c not in new_cols]
    groups["raw_kept"] = raw_kept_cols

    # 4. Auditoria pre-modelado
    audit_df, proc_summary = audit_processed_features(full, feature_cols, new_cols)
    proc_summary["client_key_audit"] = client_audit
    proc_summary["feature_groups_counts"] = {k: len(v) for k, v in groups.items()}

    # 5. Guardar datasets separados (sin mezclar train y test) y metadatos de grupos
    train_proc = full[full["FECHA"] != TEST_MONTH].copy()
    train_proc["TARGET"] = train_proc["TARGET"].astype(np.int8)
    test_proc = full[full["FECHA"] == TEST_MONTH].drop(columns=["TARGET"]).copy()

    # Verificar orden exacto de Test contra prueba.csv
    assert (test_proc["ID_REGISTRO"].values == test["ID_REGISTRO"].values).all(), "Orden alterado en Test"

    train_proc.to_pickle(PROC_DIR / "train_processed.pkl")
    test_proc.to_pickle(PROC_DIR / "test_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2, ensure_ascii=False)

    audit_df.to_csv(REPORTS_DIR / "preprocess_feature_audit.csv", index=False, encoding="utf-8")
    with open(REPORTS_DIR / "preprocess_summary.json", "w", encoding="utf-8") as f:
        json.dump(proc_summary, f, indent=2, ensure_ascii=False)

    print("=== RESUMEN PREPROCESAMIENTO ===")
    print(json.dumps(proc_summary, indent=2, ensure_ascii=False))
    print("\n=== TOP 20 NUEVAS FEATURES (CORRELACION Y DRIFT KS) ===")
    print(audit_df.head(20).to_string(index=False))
    print("\n=== FEATURES CON MAYOR DRIFT KS (Train_Base vs Test) ===")
    print(audit_df.sort_values("ks_tr_vs_test", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
