"""EDA y auditoria de calidad contra data/diccionario.xlsx.

Separa estrictamente:
- Train_Base: cortes 2025-05-31, 2025-06-30, 2025-07-31
- Val_OOT:    corte 2025-08-31
- Test:       corte 2025-09-30 (prueba.csv)

Los umbrales de outliers y estadisticos de referencia se estiman sobre Train_Base
y se contrastan contra Val_OOT y Test sin usar etiquetas de Test.
"""

from __future__ import annotations

import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "modelo" / "reports"

TRAIN_MONTHS = ["2025-05-31", "2025-06-30", "2025-07-31"]
VAL_MONTH = "2025-08-31"
TEST_MONTH = "2025-09-30"


def load_dictionary(xlsx_path: Path) -> tuple[str, pd.DataFrame]:
    """Lee el objetivo y la tabla de variables desde diccionario.xlsx."""
    with zipfile.ZipFile(xlsx_path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root:
                shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("t")))

        sheet_root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows: list[list[str | None]] = []
        for row in sheet_root.iter():
            if row.tag.endswith("row"):
                vals: list[str | None] = []
                for c in row:
                    t = c.attrib.get("t")
                    v = None
                    for child in c:
                        if child.tag.endswith("v"):
                            v = child.text
                        elif child.tag.endswith("is"):
                            v = "".join(x.text or "" for x in child.iter() if x.tag.endswith("t"))
                    if t == "s" and v is not None:
                        v = shared[int(v)]
                    vals.append(v)
                if any(x is not None for x in vals):
                    rows.append(vals)

    target_desc = rows[1][0] if len(rows) > 1 else ""
    header_idx = next(i for i, r in enumerate(rows) if len(r) >= 3 and r[0] == "N°")
    table_rows = [r[:3] for r in rows[header_idx + 1 :] if len(r) >= 3 and r[1]]
    dict_df = pd.DataFrame(table_rows, columns=["nro", "variable", "descripcion"])
    return target_desc or "", dict_df


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula el estadistico Kolmogorov-Smirnov de dos muestras."""
    a = np.sort(a[~np.isnan(a)])
    b = np.sort(b[~np.isnan(b)])
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def inspect_raw_tokens(csv_path: Path, sample_cols: list[str]) -> dict[str, dict[str, int]]:
    """Cuenta tokens crudos ('NA', '', 'NULL', 'N/A') antes del parseo automatico."""
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    special_tokens = ["", "NA", "N/A", "NULL", "null", "NaN", "nan", "None", " "]
    found: dict[str, dict[str, int]] = {}
    for col in sample_cols:
        if col not in raw.columns:
            continue
        s = raw[col]
        counts = {}
        for tok in special_tokens:
            cnt = int((s == tok).sum())
            if cnt > 0:
                counts[repr(tok)] = cnt
        ws_cnt = int((s.str.strip() != s).sum())
        if ws_cnt > 0:
            counts["leading_trailing_space"] = ws_cnt
        if counts:
            found[col] = counts
    return found


def check_dictionary_coherence(
    df: pd.DataFrame, split_name: str, dict_vars: list[str]
) -> list[dict[str, object]]:
    """Verifica reglas de negocio y consistencia semantica segun diccionario.xlsx."""
    checks: list[dict[str, object]] = []

    def add_check(rule: str, mask: pd.Series, detail: str = "") -> None:
        valid_n = int(mask.notna().sum()) if mask.dtype != bool else len(df)
        cnt = int(mask.fillna(False).sum())
        pct = round(cnt / len(df) * 100, 4) if len(df) else 0.0
        checks.append(
            {
                "split": split_name,
                "rule": rule,
                "violations": cnt,
                "pct_rows": pct,
                "checked_rows": valid_n,
                "detail": detail,
            }
        )

    # Rangos declarados o implicitos en el diccionario
    add_check("EDAD < 18 o EDAD > 92 (diccionario: 18 a 92)", (df["EDAD"] < 18) | (df["EDAD"] > 92))
    add_check("GENERO fuera de {M, F}", ~df["GENERO"].isin(["M", "F"]))
    add_check("MESES_PENDIENTES_MAX < 0", df["MESES_PENDIENTES_MAX"] < 0)
    add_check("AVANCE_MONTO_MAX < 0 (advertido en diccionario)", df["AVANCE_MONTO_MAX"] < 0)
    add_check("AVANCE_MONTO_MAX > 100", df["AVANCE_MONTO_MAX"] > 100)
    add_check("AVANCE_CUO_TOT < 0", df["AVANCE_CUO_TOT"] < 0)
    add_check("AVANCE_CUO_TOT > 100", df["AVANCE_CUO_TOT"] > 100)
    add_check("NRO_MESES_ACTIVO_ENT_ULT60M fuera de [0, 60]", (df["NRO_MESES_ACTIVO_ENT_ULT60M"] < 0) | (df["NRO_MESES_ACTIVO_ENT_ULT60M"] > 60))
    add_check("SOW_ENT fuera de [0, 100]", (df["SOW_ENT"] < 0) | (df["SOW_ENT"] > 100))
    add_check("SALDO_CMAC_ENTRE_SALDOTOT fuera de [0, 100]", (df["SALDO_CMAC_ENTRE_SALDOTOT"] < 0) | (df["SALDO_CMAC_ENTRE_SALDOTOT"] > 100))
    add_check("SALDO_CMAC_ENTRE_SALDOTOT_3M fuera de [0, 100]", (df["SALDO_CMAC_ENTRE_SALDOTOT_3M"] < 0) | (df["SALDO_CMAC_ENTRE_SALDOTOT_3M"] > 100))
    add_check("INGRESO <= 0", df["INGRESO"] <= 0)
    add_check("SALDO_VIGENTE <= 0", df["SALDO_VIGENTE"] <= 0)
    add_check("PEOR_ATRASO_RCC < 0", df["PEOR_ATRASO_RCC"] < 0)

    # Consistencia cruzada entre variables
    add_check("TASA_MIN_ENT > TASA_MAX_ENT", df["TASA_MIN_ENT"] > df["TASA_MAX_ENT"])
    add_check(
        "TASA_MAXIMA_ACTUAL_ENT > TASA_MAX_ENT (con TASA_MAX_ENT no nula)",
        df["TASA_MAX_ENT"].notna() & (df["TASA_MAXIMA_ACTUAL_ENT"] > df["TASA_MAX_ENT"]),
    )
    add_check(
        "TASA_MAXIMA_ACTUAL_ENT < TASA_MIN_ENT (con TASA_MIN_ENT no nula)",
        df["TASA_MIN_ENT"].notna() & (df["TASA_MAXIMA_ACTUAL_ENT"] < df["TASA_MIN_ENT"]),
    )
    add_check(
        "SALDO_VIGENTE > SALCAP_TOT_RCC (entidad > sistema financiero)",
        df["SALCAP_TOT_RCC"].notna() & (df["SALDO_VIGENTE"] > df["SALCAP_TOT_RCC"]),
        detail="Posible por intereses/otros conceptos en SALDO_VIGENTE vs SALCAP",
    )
    add_check(
        "NROENT_USO_TARJ_RCC > NROENT_TOT_RCC",
        df["NROENT_TOT_RCC"].notna() & (df["NROENT_USO_TARJ_RCC"] > df["NROENT_TOT_RCC"]),
    )
    add_check(
        "NROENT_DIR_CONSUMO_RCC_3M > NROENT_TOT_RCC",
        df["NROENT_TOT_RCC"].notna() & (df["NROENT_DIR_CONSUMO_RCC_3M"] > df["NROENT_TOT_RCC"]),
        detail="Ventana 3M puede incluir entidades ya canceladas al cierre actual",
    )
    add_check(
        "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL > MONTO_DESEMBOLSADO_ENT",
        df["MONTO_DESEMBOLSADO_ENT"].notna()
        & (df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] > df["MONTO_DESEMBOLSADO_ENT"] + 1e-6),
    )
    add_check(
        "ANTIGUEDAD_PRIMER_DESEM_ENT > ANTIGÜEDAD_SF",
        df["ANTIGUEDAD_PRIMER_DESEM_ENT"].notna()
        & df["ANTIGÜEDAD_SF"].notna()
        & (df["ANTIGUEDAD_PRIMER_DESEM_ENT"] > df["ANTIGÜEDAD_SF"]),
    )
    add_check(
        "PLAZO_MESES_MIN_ORI > 120 (inconsistencia de unidad: dias vs meses)",
        df["PLAZO_MESES_MIN_ORI"] > 120,
        detail="Diccionario dice plazo minimo original; valores corresponden a dias (~30.4x meses)",
    )
    add_check(
        "NRO_CREDITOS_ACTUAL_ENT > NRO_PRODUCTOS_ENT_ULTTOTAL",
        df["NRO_PRODUCTOS_ENT_ULTTOTAL"].notna()
        & (df["NRO_CREDITOS_ACTUAL_ENT"] > df["NRO_PRODUCTOS_ENT_ULTTOTAL"]),
        detail="Posible tener >1 credito del mismo tipo de producto",
    )
    add_check(
        "PEOR_CALIFICACION_RCC_ULT12M == 8.SIN CALIFICACION (no listada en diccionario)",
        df["PEOR_CALIFICACION_RCC_ULT12M"] == "8.SIN CALIFICACION",
    )
    return checks


def missing_diagnostics(
    train_base: pd.DataFrame, val_oot: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Diagnostica valores faltantes y su tasa de TARGET en Train_Base y Val_OOT."""
    rows = []
    for col in feature_cols:
        tr_na = train_base[col].isna()
        va_na = val_oot[col].isna()
        te_na = test[col].isna()
        if tr_na.sum() == 0 and va_na.sum() == 0 and te_na.sum() == 0:
            continue
        tr_rate_na = float(train_base.loc[tr_na, "TARGET"].mean()) if tr_na.any() else float("nan")
        tr_rate_ok = float(train_base.loc[~tr_na, "TARGET"].mean())
        va_rate_na = float(val_oot.loc[va_na, "TARGET"].mean()) if va_na.any() else float("nan")
        va_rate_ok = float(val_oot.loc[~va_na, "TARGET"].mean())
        rows.append(
            {
                "variable": col,
                "train_na": int(tr_na.sum()),
                "train_na_pct": round(float(tr_na.mean()) * 100, 3),
                "train_target_na": round(tr_rate_na, 4) if not np.isnan(tr_rate_na) else None,
                "train_target_ok": round(tr_rate_ok, 4),
                "val_na": int(va_na.sum()),
                "val_na_pct": round(float(va_na.mean()) * 100, 3),
                "val_target_na": round(va_rate_na, 4) if not np.isnan(va_rate_na) else None,
                "val_target_ok": round(va_rate_ok, 4),
                "test_na": int(te_na.sum()),
                "test_na_pct": round(float(te_na.mean()) * 100, 3),
            }
        )
    return pd.DataFrame(rows).sort_values("train_na", ascending=False)


def outlier_and_drift_diagnostics(
    train_base: pd.DataFrame, val_oot: pd.DataFrame, test: pd.DataFrame, num_cols: list[str]
) -> pd.DataFrame:
    """Calcula colas, outliers (IQR y percentiles en Train_Base) y drift KS hacia Val/Test."""
    rows = []
    for col in num_cols:
        s_tr = train_base[col].dropna().to_numpy(dtype=float)
        s_va = val_oot[col].dropna().to_numpy(dtype=float)
        s_te = test[col].dropna().to_numpy(dtype=float)

        q = np.quantile(s_tr, [0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999])
        p001, p01, q1, med, q3, p99, p999 = q
        iqr = q3 - q1
        iqr_low = q1 - 1.5 * iqr
        iqr_high = q3 + 1.5 * iqr
        ext_high = q3 + 3.0 * iqr

        tr_iqr_out = float(np.mean((s_tr < iqr_low) | (s_tr > iqr_high)) * 100)
        tr_ext_high = float(np.mean(s_tr > ext_high) * 100)
        va_ext_high = float(np.mean(s_va > ext_high) * 100)
        te_ext_high = float(np.mean(s_te > ext_high) * 100)

        va_out_p999 = int(np.sum(s_va > p999))
        te_out_p999 = int(np.sum(s_te > p999))
        va_out_max = int(np.sum(s_va > s_tr.max()))
        te_out_max = int(np.sum(s_te > s_tr.max()))

        skew = float(pd.Series(s_tr).skew())
        zero_pct = float(np.mean(s_tr == 0) * 100)
        neg_pct = float(np.mean(s_tr < 0) * 100)

        rows.append(
            {
                "variable": col,
                "tr_min": round(float(s_tr.min()), 3),
                "tr_p01": round(float(p01), 3),
                "tr_p50": round(float(med), 3),
                "tr_p99": round(float(p99), 3),
                "tr_p999": round(float(p999), 3),
                "tr_max": round(float(s_tr.max()), 3),
                "tr_skew": round(skew, 2),
                "tr_zero_pct": round(zero_pct, 2),
                "tr_neg_pct": round(neg_pct, 2),
                "tr_iqr_out_pct": round(tr_iqr_out, 2),
                "tr_ext3iqr_high_pct": round(tr_ext_high, 2),
                "val_ext3iqr_high_pct": round(va_ext_high, 2),
                "test_ext3iqr_high_pct": round(te_ext_high, 2),
                "val_gt_tr_p999": va_out_p999,
                "test_gt_tr_p999": te_out_p999,
                "val_gt_tr_max": va_out_max,
                "test_gt_tr_max": te_out_max,
                "ks_tr_vs_val": round(ks_statistic(s_tr, s_va), 4),
                "ks_tr_vs_test": round(ks_statistic(s_tr, s_te), 4),
                "ks_val_vs_test": round(ks_statistic(s_va, s_te), 4),
            }
        )
    return pd.DataFrame(rows)


def audit_panel_keys(train_base: pd.DataFrame, val_oot: pd.DataFrame, test: pd.DataFrame) -> dict[str, object]:
    """Audita la reconstruccion de CLIENT_KEY entre Train_Base, Val_OOT y Test."""
    fecha_idx = {
        "2025-05-31": 0,
        "2025-06-30": 1,
        "2025-07-31": 2,
        "2025-08-31": 3,
        "2025-09-30": 4,
    }
    frames = []
    for name, d in [("train_base", train_base), ("val_oot", val_oot), ("test", test)]:
        x = d.copy()
        x["_split"] = name
        frames.append(x)
    all_df = pd.concat(frames, ignore_index=True)
    all_df["m_idx"] = all_df["FECHA"].map(fecha_idx)
    all_df["sf_orig"] = all_df["ANTIGÜEDAD_SF"] - all_df["m_idx"]
    all_df["desem_orig"] = (all_df["ANTIGUEDAD_PRIMER_DESEM_ENT"] - all_df["m_idx"]).round(0)
    key1 = ["GENERO", "INGRESO", "sf_orig", "desem_orig"]

    per_month = {}
    for dt in sorted(fecha_idx):
        sub = all_df[all_df["FECHA"] == dt]
        non_null = sub.dropna(subset=key1)
        vc = non_null.groupby(key1).size()
        per_month[dt] = {
            "rows": int(len(sub)),
            "key1_non_null": int(len(non_null)),
            "unique_key1_rows": int((vc == 1).sum()),
            "collision_groups": int((vc > 1).sum()),
        }

    def unique_keys(sub: pd.DataFrame) -> set[tuple]:
        nn = sub.dropna(subset=key1)
        # Primero validar unicidad dentro de cada FECHA, luego unir clientes unicos entre cortes
        u_per_month = nn.drop_duplicates(subset=["FECHA"] + key1, keep=False)
        return set(map(tuple, u_per_month[key1].to_numpy()))

    tr_keys = unique_keys(all_df[all_df["_split"] == "train_base"])
    va_keys = unique_keys(all_df[all_df["_split"] == "val_oot"])
    te_keys = unique_keys(all_df[all_df["_split"] == "test"])

    return {
        "per_month": per_month,
        "overlap_train_base_in_val": len(tr_keys & va_keys),
        "val_total_unique_keys": len(va_keys),
        "overlap_train_base_in_test": len(tr_keys & te_keys),
        "overlap_val_in_test": len(va_keys & te_keys),
        "overlap_any_train_in_test": len((tr_keys | va_keys) & te_keys),
        "test_total_unique_keys": len(te_keys),
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_desc, dict_df = load_dictionary(DATA_DIR / "diccionario.xlsx")

    raw_train_tokens = inspect_raw_tokens(
        DATA_DIR / "entrenamiento.csv",
        ["ANTIGUEDAD_PRIMER_DESEM_ENT", "INGRESO", "NIVEL_EDUCATIVO", "TIPO_VIVIENDA", "PROM_INC_RCC_ULT60M"],
    )
    raw_test_tokens = inspect_raw_tokens(
        DATA_DIR / "prueba.csv",
        ["ANTIGUEDAD_PRIMER_DESEM_ENT", "INGRESO", "NIVEL_EDUCATIVO", "TIPO_VIVIENDA", "PROM_INC_RCC_ULT60M"],
    )

    train_full = pd.read_csv(DATA_DIR / "entrenamiento.csv", low_memory=False)
    test = pd.read_csv(DATA_DIR / "prueba.csv", low_memory=False)
    sub = pd.read_csv(DATA_DIR / "plantilla_envio.csv", low_memory=False)

    train_base = train_full[train_full["FECHA"].isin(TRAIN_MONTHS)].copy()
    val_oot = train_full[train_full["FECHA"] == VAL_MONTH].copy()

    dict_vars = dict_df["variable"].tolist()
    feature_cols = [c for c in test.columns if c not in ["ID_REGISTRO", "FECHA"]]
    cat_cols = [c for c in feature_cols if test[c].dtype == "object"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # 1. Comparacion esquema vs diccionario
    schema_diff = {
        "target_desc_dict": target_desc,
        "dict_var_count": len(dict_vars),
        "in_dict_not_in_train": sorted(set(dict_vars) - set(train_full.columns)),
        "in_train_not_in_dict": sorted(set(train_full.columns) - set(dict_vars)),
        "in_dict_not_in_test": sorted(set(dict_vars) - set(test.columns)),
        "in_test_not_in_dict": sorted(set(test.columns) - set(dict_vars)),
        "sub_rows": int(len(sub)),
        "sub_exact_id_order_match": bool((sub["ID_REGISTRO"].values == test["ID_REGISTRO"].values).all()),
        "raw_train_tokens": raw_train_tokens,
        "raw_test_tokens": raw_test_tokens,
    }

    # 2. Splits y tasas
    split_summary = []
    for dt in TRAIN_MONTHS + [VAL_MONTH]:
        s = train_full[train_full["FECHA"] == dt]
        split_summary.append(
            {
                "split": "Train_Base" if dt in TRAIN_MONTHS else "Val_OOT",
                "FECHA": dt,
                "rows": int(len(s)),
                "positives": int(s["TARGET"].sum()),
                "target_rate": round(float(s["TARGET"].mean()), 4),
            }
        )
    split_summary.append(
        {"split": "Test", "FECHA": TEST_MONTH, "rows": int(len(test)), "positives": None, "target_rate": None}
    )

    # 3. Coherencia con diccionario
    coherence = pd.DataFrame(
        check_dictionary_coherence(train_base, "Train_Base (May-Jul)", dict_vars)
        + check_dictionary_coherence(val_oot, "Val_OOT (Ago)", dict_vars)
        + check_dictionary_coherence(test, "Test (Sep)", dict_vars)
    )

    # 4. Nulos y co-ocurrencia
    miss_df = missing_diagnostics(train_base, val_oot, test, feature_cols)
    miss_cols = miss_df["variable"].tolist()
    tr_patterns = (
        train_base[miss_cols].isna().astype(int).value_counts().head(10).reset_index(name="count")
    )
    va_patterns = (
        val_oot[miss_cols].isna().astype(int).value_counts().head(10).reset_index(name="count")
    )
    te_patterns = (
        test[miss_cols].isna().astype(int).value_counts().head(10).reset_index(name="count")
    )

    # 5. Categoricas
    cat_tables = {}
    for c in cat_cols:
        tr_vc = train_base[c].fillna("__MISSING__").value_counts(normalize=True) * 100
        va_vc = val_oot[c].fillna("__MISSING__").value_counts(normalize=True) * 100
        te_vc = test[c].fillna("__MISSING__").value_counts(normalize=True) * 100
        tr_rate = train_base.assign(_v=train_base[c].fillna("__MISSING__")).groupby("_v")["TARGET"].mean()
        va_rate = val_oot.assign(_v=val_oot[c].fillna("__MISSING__")).groupby("_v")["TARGET"].mean()
        cat_tables[c] = pd.DataFrame(
            {
                "train_pct": tr_vc.round(3),
                "val_pct": va_vc.round(3),
                "test_pct": te_vc.round(3),
                "train_target": tr_rate.round(4),
                "val_target": va_rate.round(4),
            }
        ).fillna(0.0)

    # 6. Outliers y drift KS
    out_df = outlier_and_drift_diagnostics(train_base, val_oot, test, num_cols)

    # 7. Panel y colisiones
    panel_info = audit_panel_keys(train_base, val_oot, test)

    # Guardar artefactos CSV/JSON
    coherence.to_csv(REPORTS_DIR / "eda_coherencia_diccionario.csv", index=False, encoding="utf-8")
    miss_df.to_csv(REPORTS_DIR / "eda_faltantes.csv", index=False, encoding="utf-8")
    out_df.to_csv(REPORTS_DIR / "eda_outliers_drift.csv", index=False, encoding="utf-8")
    with open(REPORTS_DIR / "eda_resumen.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_diff": schema_diff,
                "split_summary": split_summary,
                "panel_info": panel_info,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Imprimir resumen legible en consola
    print("=== 1. ESQUEMA VS DICCIONARIO ===")
    print(json.dumps(schema_diff, indent=2, ensure_ascii=False))
    print("\n=== 2. SPLITS (TRAIN BASE / VAL OOT / TEST) ===")
    print(pd.DataFrame(split_summary).to_string(index=False))
    print("\n=== 3. INCONSISTENCIAS / REGLAS DEL DICCIONARIO (CON VIOLACIONES > 0) ===")
    viol = coherence[coherence["violations"] > 0]
    print(viol.to_string(index=False))
    print("\n=== 4. DATOS FALTANTES (TRAIN BASE vs VAL OOT vs TEST) ===")
    print(miss_df.to_string(index=False))
    print("\n=== 5. TOP OUTLIERS (>3*IQR EN TRAIN_BASE) Y DRIFT KS ===")
    top_out = out_df.sort_values("tr_ext3iqr_high_pct", ascending=False).head(15)
    print(
        top_out[
            [
                "variable",
                "tr_min",
                "tr_p50",
                "tr_p99",
                "tr_max",
                "tr_skew",
                "tr_ext3iqr_high_pct",
                "val_ext3iqr_high_pct",
                "test_ext3iqr_high_pct",
                "val_gt_tr_max",
                "test_gt_tr_max",
            ]
        ].to_string(index=False)
    )
    print("\n=== 6. TOP DRIFT KS (TRAIN_BASE vs VAL_OOT y vs TEST) ===")
    top_ks = out_df.sort_values("ks_tr_vs_test", ascending=False).head(12)
    print(
        top_ks[
            ["variable", "ks_tr_vs_val", "ks_tr_vs_test", "ks_val_vs_test", "tr_p50", "tr_p99", "tr_max"]
        ].to_string(index=False)
    )
    print("\n=== 7. CATEGORICAS ===")
    for c, tbl in cat_tables.items():
        print(f"\n-- {c} --")
        print(tbl.to_string())
    print("\n=== 8. AUDITORIA PANEL CLIENT_KEY ===")
    print(json.dumps(panel_info, indent=2, ensure_ascii=False))
    print("\n=== 9. TOP PATRONES DE NULIDAD EN TRAIN_BASE ===")
    print("Cols:", miss_cols)
    print("Train top patterns:\n", tr_patterns.to_string(index=False))
    print("Val top patterns:\n", va_patterns.to_string(index=False))
    print("Test top patterns:\n", te_patterns.to_string(index=False))


if __name__ == "__main__":
    main()
