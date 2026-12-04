"""Fase 1 (v2): Preprocesamiento limpio sin fugas sutiles detectadas en auditoria forense.

Correcciones respecto a v1:
1. Reconstruccion de CLIENT_KEY por Union-Find (componentes conexas) combinando llave base
   y firma contractual estable, con mascara de bits por mes para garantizar 0 colisiones
   en un mismo mes y eliminar los 2,514 clientes partidos entre folds de CV.
2. Neutralizacion de fuga calendario 30 vs 31 dias en MESES_VIG_CREORI_MIN y
   ANTIGUEDAD_PRIMER_DESEM_ENT mediante np.floor() antes de derivar ratios.
3. Incorporacion de bloque algebraico exacto de historia de saldos:
   MEAN_SALDO_{6M,12M,24M} = SALDO_STDDEV / SALDO_COEF_VAR y sus razones de trayectoria,
   disponibles en todos los meses (incluido Mayo) y clientes nuevos sin nulos artificiales.
4. Deltas t vs t-1 (block3_panel_deltas) guardados por separado para evaluacion controlada
   sin contaminar por defecto la matriz transversal limpia.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PROC_DIR = ROOT / "modelo" / "processed_v2"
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


class ConstrainedUnionFind:
    """Union-Find con bitmask de meses y chequeo de coherencia fisica por componente."""

    def __init__(self, n: int, m_idx: np.ndarray, edad: np.ndarray, sf_orig: np.ndarray) -> None:
        self.parent = np.arange(n, dtype=np.int32)
        self.size = np.ones(n, dtype=np.int32)
        self.month_mask = (1 << m_idx).astype(np.int32)
        self.edad_min = np.where(np.isnan(edad), 999.0, edad).astype(np.float32)
        self.edad_max = np.where(np.isnan(edad), -999.0, edad).astype(np.float32)
        self.sf_min = np.where(np.isnan(sf_orig), 9999.0, sf_orig).astype(np.float32)
        self.sf_max = np.where(np.isnan(sf_orig), -9999.0, sf_orig).astype(np.float32)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = int(p[x])
        return x

    def union(self, u: int, v: int, max_edad_span: float = 1.0, max_sf_span: float = 1.0) -> bool:
        ru = self.find(u)
        rv = self.find(v)
        if ru == rv:
            return False
        # Regla 1: Cero colisiones dentro del mismo mes
        if (self.month_mask[ru] & self.month_mask[rv]) != 0:
            return False
        # Regla 2: Coherencia fisica en edad y antiguedad SF
        new_emin = min(self.edad_min[ru], self.edad_min[rv])
        new_emax = max(self.edad_max[ru], self.edad_max[rv])
        if new_emax >= 0 and new_emin <= 200 and (new_emax - new_emin) > max_edad_span:
            return False
        new_smin = min(self.sf_min[ru], self.sf_min[rv])
        new_smax = max(self.sf_max[ru], self.sf_max[rv])
        if new_smax >= -100 and new_smin <= 1000 and (new_smax - new_smin) > max_sf_span:
            return False

        if self.size[ru] < self.size[rv]:
            ru, rv = rv, ru
        self.parent[rv] = ru
        self.size[ru] += self.size[rv]
        self.month_mask[ru] |= self.month_mask[rv]
        self.edad_min[ru] = new_emin
        self.edad_max[ru] = new_emax
        self.sf_min[ru] = new_smin
        self.sf_max[ru] = new_smax
        return True


def _link_by_signature(
    uf: ConstrainedUnionFind,
    sig_series: pd.Series,
    fechas: pd.Series,
    valid_mask: pd.Series,
    max_edad_span: float = 1.0,
    max_sf_span: float = 1.0,
    test_attach_only: bool = False,
) -> int:
    """Agrupa filas con misma firma unica por mes y las enlaza mediante Union-Find seguro."""
    df_tmp = pd.DataFrame({"sig": sig_series, "fecha": fechas, "valid": valid_mask})
    sub = df_tmp[df_tmp["valid"]].copy()
    cnt_pm = sub.groupby(["fecha", "sig"], observed=False)["sig"].transform("count")
    sub = sub[cnt_pm == 1]

    groups: dict[str, list[int]] = defaultdict(list)
    for row_idx, key in zip(sub.index.to_numpy(), sub["sig"].to_numpy()):
        groups[key].append(int(row_idx))

    fechas_arr = fechas.to_numpy()
    merges = 0
    for idxs in groups.values():
        if len(idxs) < 2 or len(idxs) > 5:
            continue
        if test_attach_only:
            # Solo enlazar Test (fecha == TEST_MONTH) contra raiz unica ya consolidada en Train (sin unir dos raices de Train)
            tr_roots = {uf.find(i) for i in idxs if fechas_arr[i] != TEST_MONTH}
            te_idxs = [i for i in idxs if fechas_arr[i] == TEST_MONTH]
            if len(tr_roots) == 1 and len(te_idxs) == 1:
                tr_rep = next(i for i in idxs if fechas_arr[i] != TEST_MONTH)
                if uf.union(tr_rep, te_idxs[0], max_edad_span=max_edad_span, max_sf_span=max_sf_span):
                    merges += 1
        else:
            base = idxs[0]
            for nxt in idxs[1:]:
                if uf.union(base, nxt, max_edad_span=max_edad_span, max_sf_span=max_sf_span):
                    merges += 1
    return merges


def assign_client_keys_v2(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Reconstruye CLIENT_KEY v2 mediante Union-Find sin colisiones y sin particion entre folds."""
    out = df.reset_index(drop=True).copy()
    m_idx = out["FECHA"].map(FECHA_TO_IDX).to_numpy(dtype=np.int32)
    out["m_idx"] = m_idx

    sf_orig = out["ANTIGÜEDAD_SF"] - m_idx
    desem_floor = np.floor(out["ANTIGUEDAD_PRIMER_DESEM_ENT"])
    desem_orig = desem_floor - m_idx

    uf = ConstrainedUnionFind(
        len(out),
        m_idx=m_idx,
        edad=out["EDAD"].to_numpy(dtype=np.float32),
        sf_orig=sf_orig.to_numpy(dtype=np.float32),
    )

    # Firma 1: llave base v1 corregida con floor() en desem_orig
    valid_k1 = (
        out["GENERO"].notna()
        & out["INGRESO"].notna()
        & sf_orig.notna()
        & desem_orig.notna()
    )
    sig_k1 = (
        out["GENERO"].astype(str)
        + "|"
        + out["INGRESO"].round(2).astype(str)
        + "|"
        + sf_orig.fillna(-999).round(0).astype(int).astype(str)
        + "|"
        + desem_orig.fillna(-999).round(0).astype(int).astype(str)
    )
    is_train = out["FECHA"] != TEST_MONTH
    merges_k1 = _link_by_signature(uf, sig_k1, out["FECHA"], valid_k1 & is_train, max_edad_span=1.0, max_sf_span=0.0)

    # Firma 2: huella contractual invariante (sin INGRESO ni ANTIGUEDAD_PRIMER_DESEM_ENT)
    plazo_meses = (out["PLAZO_MESES_MIN_ORI"] / 30.4375).round(2)
    valid_alt = (
        out["GENERO"].notna()
        & out["ESTADO_CIVIL"].notna()
        & out["TIPO_VIVIENDA"].notna()
        & out["MONTO_DESEMBOLSADO_ENT"].notna()
        & out["TASA_MIN_ENT"].notna()
        & out["TASA_MAX_ENT"].notna()
        & plazo_meses.notna()
    )
    sig_alt = (
        out["GENERO"].astype(str)
        + "|"
        + out["ESTADO_CIVIL"].astype(str)
        + "|"
        + out["TIPO_VIVIENDA"].astype(str)
        + "|"
        + out["MONTO_DESEMBOLSADO_ENT"].round(0).astype(str)
        + "|"
        + out["TASA_MIN_ENT"].round(2).astype(str)
        + "|"
        + out["TASA_MAX_ENT"].round(2).astype(str)
        + "|"
        + plazo_meses.astype(str)
    )
    merges_alt = _link_by_signature(uf, sig_alt, out["FECHA"], valid_alt & is_train, max_edad_span=1.0, max_sf_span=1.0)

    # Firma 3: demografica + ingreso + SF (por si cambio MONTO/TASA y falto desem_orig)
    valid_k3 = (
        out["GENERO"].notna()
        & out["INGRESO"].notna()
        & sf_orig.notna()
        & out["ESTADO_CIVIL"].notna()
        & out["TIPO_VIVIENDA"].notna()
    )
    sig_k3 = (
        out["GENERO"].astype(str)
        + "|"
        + out["INGRESO"].round(2).astype(str)
        + "|"
        + sf_orig.fillna(-999).round(0).astype(int).astype(str)
        + "|"
        + out["ESTADO_CIVIL"].astype(str)
        + "|"
        + out["TIPO_VIVIENDA"].astype(str)
    )
    merges_k3 = _link_by_signature(uf, sig_k3, out["FECHA"], valid_k3 & is_train, max_edad_span=1.0, max_sf_span=0.0)

    # Paso 4: enlazar Sep (Test) solo hacia raices ya cerradas de Train (nunca afecta CV ni clusters de Train)
    merges_te = 0
    merges_te += _link_by_signature(uf, sig_k1, out["FECHA"], valid_k1, max_edad_span=1.0, max_sf_span=0.0, test_attach_only=True)
    merges_te += _link_by_signature(uf, sig_alt, out["FECHA"], valid_alt, max_edad_span=1.0, max_sf_span=1.0, test_attach_only=True)
    merges_te += _link_by_signature(uf, sig_k3, out["FECHA"], valid_k3, max_edad_span=1.0, max_sf_span=0.0, test_attach_only=True)

    roots = np.array([uf.find(i) for i in range(len(out))], dtype=np.int32)
    out["CLIENT_KEY"] = pd.Series(roots).map(lambda r: f"CL_{r}")

    # Auditoria fisica en pares Jul->Ago vinculados
    jul = out[out["FECHA"] == "2025-07-31"].set_index("CLIENT_KEY")
    ago = out[out["FECHA"] == "2025-08-31"].set_index("CLIENT_KEY")
    common = jul.index.intersection(ago.index)
    d_edad = ago.loc[common, "EDAD"] - jul.loc[common, "EDAD"]
    d_act = ago.loc[common, "NRO_MESES_ACTIVO_ENT_ULT60M"] - jul.loc[common, "NRO_MESES_ACTIVO_ENT_ULT60M"]

    # Verificar cuantas firmas alt_sig siguen teniendo >1 CLIENT_KEY
    cnt_alt = out.assign(_a=sig_alt).groupby(["FECHA", "_a"])["_a"].transform("count")
    clean_alt = out[valid_alt & (cnt_alt == 1)].assign(_a=sig_alt[valid_alt & (cnt_alt == 1)])
    split_alt = int((clean_alt.groupby("_a")["CLIENT_KEY"].nunique() > 1).sum())

    audit = {
        "total_rows": int(len(out)),
        "merges_k1": int(merges_k1),
        "merges_alt_contract": int(merges_alt),
        "merges_k3_demog_ing": int(merges_k3),
        "unique_client_keys": int(out["CLIENT_KEY"].nunique()),
        "same_month_collisions_after_fix": int((out.groupby(["FECHA", "CLIENT_KEY"]).size() > 1).sum()),
        "remaining_split_clean_alt_sigs": split_alt,
        "jul_ago_matched_pairs": int(len(common)),
        "jul_ago_edad_ok_pct": round(float(d_edad.isin([0, 1]).mean() * 100), 4),
        "jul_ago_meses_activo_ok_pct": round(float(d_act.isin([0, 1]).mean() * 100), 4),
    }
    return out, audit


def apply_clean_features_v2(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Limpia variables calendario y construye bloques transversales + medias algebraicas."""
    out = df.copy()

    # 1. Banderas de nulidad informativa
    out["miss_desem_block"] = out["ANTIGUEDAD_PRIMER_DESEM_ENT"].isna().astype(np.int8)
    out["miss_prom_inc_rcc"] = out["PROM_INC_RCC_ULT60M"].isna().astype(np.int8)
    out["miss_ingreso"] = out["INGRESO"].isna().astype(np.int8)
    out["miss_nro_desem_60m"] = out["NRO_DESEMBOLSOS_ENT_ULT60M"].isna().astype(np.int8)
    out["miss_nivel_educativo"] = out["NIVEL_EDUCATIVO"].isna().astype(np.int8)
    out["miss_rcc_core"] = out["SALCAP_TOT_RCC"].isna().astype(np.int8)

    # 2. Neutralizacion de fuga calendario 30/31 dias y correcciones del diccionario
    out["MESES_VIG_CREORI_MIN"] = np.floor(out["MESES_VIG_CREORI_MIN"])
    out["ANTIGUEDAD_PRIMER_DESEM_ENT"] = np.floor(out["ANTIGUEDAD_PRIMER_DESEM_ENT"])
    out["PLAZO_MIN_ORI_MESES"] = out["PLAZO_MESES_MIN_ORI"] / 30.4375
    out["ANTIGUEDAD_SF_CAPPED"] = np.minimum(out["ANTIGÜEDAD_SF"], 225.0)
    out["ANTIGUEDAD_SF_AT_CAP"] = (out["ANTIGÜEDAD_SF"] >= 226.0).astype(np.int8)
    out["es_avance_negativo"] = (out["AVANCE_MONTO_MAX"] < 0).astype(np.int8)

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

    out = out.drop(columns=["ANTIGÜEDAD_SF", "PLAZO_MESES_MIN_ORI"])

    # 3. Bloque 1: Capacidad financiera y mezcla de deuda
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

    # 4. Bloque 2: Tasas, plazos, ciclo de retanqueo (ya sobre fechas floor sin fuga 30/31d)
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

    # 5. Bloque 2B (Algebraico exacto): Medias reales de saldo 6M, 12M, 24M sin fuga temporal
    for win in ["6M", "12M", "24M"]:
        sd = out[f"SALDO_STDDEV_ENT_ULT{win}"]
        cv = out[f"SALDO_COEF_VAR_ENT_ULT{win}"]
        out[f"MEAN_SALDO_{win}"] = np.where(sd.notna() & cv.notna() & (cv > 1e-4), sd / cv, np.nan)

    out["SALDO_VIG_VS_MEAN6M"] = out["SALDO_VIGENTE"] / (out["MEAN_SALDO_6M"] + 10.0)
    out["SALDO_VIG_MINUS_MEAN6M"] = out["SALDO_VIGENTE"] - out["MEAN_SALDO_6M"]
    out["MEAN6M_VS_MEAN12M"] = out["MEAN_SALDO_6M"] / (out["MEAN_SALDO_12M"] + 10.0)
    out["MEAN12M_VS_MEAN24M"] = out["MEAN_SALDO_12M"] / (out["MEAN_SALDO_24M"] + 10.0)
    out["MEAN6M_VS_MEAN24M"] = out["MEAN_SALDO_6M"] / (out["MEAN_SALDO_24M"] + 10.0)
    out["MEAN_SALDO_6M_SOBRE_INGRESO"] = out["MEAN_SALDO_6M"] / (out["INGRESO"] + 1.0)
    out["SLOPE_SALDO_6_12"] = out["MEAN_SALDO_6M"] - out["MEAN_SALDO_12M"]
    out["SLOPE_SALDO_6_24"] = out["MEAN_SALDO_6M"] - out["MEAN_SALDO_24M"]
    out["VOLATILITY_RATIO_6_12"] = out["SALDO_STDDEV_ENT_ULT6M"] / (out["SALDO_STDDEV_ENT_ULT12M"] + 1.0)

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
    algebraic_cols = [
        "MEAN_SALDO_6M", "MEAN_SALDO_12M", "MEAN_SALDO_24M",
        "SALDO_VIG_VS_MEAN6M", "SALDO_VIG_MINUS_MEAN6M",
        "MEAN6M_VS_MEAN12M", "MEAN12M_VS_MEAN24M", "MEAN6M_VS_MEAN24M",
        "MEAN_SALDO_6M_SOBRE_INGRESO", "SLOPE_SALDO_6_12", "SLOPE_SALDO_6_24",
        "VOLATILITY_RATIO_6_12",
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
        "block2b_algebraic": algebraic_cols,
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
    prev_df["m_idx"] = prev_df["m_idx"] + 1
    rename_map = {c: f"{c}__prev1" for c in lag_source_cols}
    prev_df = prev_df.rename(columns=rename_map)

    merged = df.merge(prev_df, on=["CLIENT_KEY", "m_idx"], how="left", validate="one_to_one")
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

    merged = merged.drop(columns=list(rename_map.values()))
    panel_cols = [
        "d1_SALCAP_TOT_RCC", "d1_SALCAP_PCT", "d1_SALDO_VIGENTE",
        "d1_NROENT_TOT_RCC", "d1_NROENT_USO_TARJ_RCC", "d1_MTOUSO_TARJETA_RCC",
        "d1_SOW_ENT", "d1_NRO_DESEMBOLSOS_ENT", "d1_RATIOSALDO_RCC_3M",
        "d1_TASA_MAXIMA_ACTUAL_ENT",
    ]
    return merged, panel_cols


def audit_processed_features(
    df: pd.DataFrame, feature_cols: list[str], new_cols: list[str]
) -> tuple[pd.DataFrame, dict[str, object]]:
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
        "n_test_rows": int(len(te)),
        "n_total_features": int(len(feature_cols)),
        "inf_columns": inf_nonzero,
    }
    return audit_df, summary


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "entrenamiento.csv", low_memory=False)
    test = pd.read_csv(DATA_DIR / "prueba.csv", low_memory=False)
    test["TARGET"] = np.nan

    full = pd.concat([train, test], ignore_index=True)

    full, client_audit = assign_client_keys_v2(full)
    full, groups = apply_clean_features_v2(full)
    full, panel_cols = add_causal_panel_deltas(full)
    groups["block3_panel_deltas"] = panel_cols

    meta_cols = ["ID_REGISTRO", "FECHA", "TARGET", "CLIENT_KEY", "m_idx"]
    feature_cols = [c for c in full.columns if c not in meta_cols]
    new_cols = (
        groups["hygiene_new"]
        + groups["block1_financial"]
        + groups["block2_cycle"]
        + groups["block2b_algebraic"]
        + groups["block3_panel_deltas"]
    )
    groups["raw_kept"] = [c for c in feature_cols if c not in new_cols]

    audit_df, proc_summary = audit_processed_features(full, feature_cols, new_cols)
    proc_summary["client_key_v2_audit"] = client_audit
    proc_summary["feature_groups_counts"] = {k: len(v) for k, v in groups.items()}

    train_proc = full[full["FECHA"] != TEST_MONTH].copy()
    train_proc["TARGET"] = train_proc["TARGET"].astype(np.int8)
    test_proc = full[full["FECHA"] == TEST_MONTH].drop(columns=["TARGET"]).copy()

    assert (test_proc["ID_REGISTRO"].values == test["ID_REGISTRO"].values).all(), "Orden alterado en Test"
    assert client_audit["same_month_collisions_after_fix"] == 0, "Colisiones detectadas!"

    train_proc.to_pickle(PROC_DIR / "train_processed.pkl")
    test_proc.to_pickle(PROC_DIR / "test_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2, ensure_ascii=False)

    audit_df.to_csv(REPORTS_DIR / "preprocess_v2_feature_audit.csv", index=False, encoding="utf-8")
    with open(REPORTS_DIR / "preprocess_v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(proc_summary, f, indent=2, ensure_ascii=False)

    print("=== RESUMEN PREPROCESAMIENTO V2 (SIN FUGAS) ===", flush=True)
    print(json.dumps(proc_summary, indent=2, ensure_ascii=False), flush=True)
    print("\n=== TOP 15 ALGEBRAICAS Y NUEVAS POR CORRELACION ===", flush=True)
    print(audit_df[audit_df["feature"].isin(groups["block2b_algebraic"])].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
