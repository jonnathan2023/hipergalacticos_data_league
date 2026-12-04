"""Reusable data loading, base cleaning, OOT validation split, and submission verification
for Data League 2026 - Reto 1 (Metric: ROC-AUC).

Owned by @eda_cleaner. Designed for direct import by @model_lgbm and @model_xgb.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

ID_COL = "ID_REGISTRO"
DATE_COL = "FECHA"
TARGET_COL = "TARGET"
SUB_PROB_COL = "PROBABILIDAD"

ALL_MONTHS = [
    "2025-05-31",
    "2025-06-30",
    "2025-07-31",
    "2025-08-31",
    "2025-09-30",
]
TRAIN_MONTHS = ALL_MONTHS[:4]
SPIKE_MONTH = "2025-07-31"
OOT_VAL_MONTH = "2025-08-31"
TEST_MONTH = "2025-09-30"
MONTH_TO_IDX = {m: i for i, m in enumerate(ALL_MONTHS)}

NA_VALUES = ["", "NA", "na", "NaN", "nan", "NULL", "null", "N/A", "n/a", " "]

CAT_COLS = [
    "PEOR_CALIFICACION_RCC_ULT12M",
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
]

# 7 ENT loan-history columns whose "NA" missingness is 100% identical (274 train, 37 test)
ENT_HIST_NA_BLOCK = [
    "ANTIGUEDAD_PRIMER_DESEM_ENT",
    "MONTO_DESEMBOLSADO_ENT",
    "TASA_MIN_ENT",
    "PLAZO_PROM_MESES_ENT",
    "TASA_MAX_ENT",
    "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL",
    "NRO_PRODUCTOS_ENT_ULTTOTAL",
]

# RCC columns whose "NA" missingness is identical (5-6 train, 1-2 test)
RCC_NA_BLOCK = [
    "NROENT_USO_TARJ_RCC",
    "NROENT_TOT_RCC",
    "SALCAP_TOT_RCC",
    "NROENT_DIR_CONSUMO_RCC_3M",
    "MTOUSO_TARJETA_RCC",
    "RATIOSALDO_RCC_3M",
    "PEOR_ATRASO_RCC",
    "SALDO_CMAC_ENTRE_SALDOTOT",
    "SALDO_CMAC_ENTRE_SALDOTOT_3M",
    "SALDO_CONVENIO_PROM_RCC_ULT12M",
    "SALDO_CONSUMO_PROM_RCC_ULT3M",
]

ORDINAL_PEOR_CALIF_MAP = {
    "0.NORMAL": 0,
    "1.CPP": 1,
    "2.DEFICIENTE": 2,
    "3.DUDOSO": 3,
    "4.EN PERDIDA": 4,
    "8.SIN CALIFICACION": -1,
}

ORDINAL_NIVEL_EDUC_MAP = {
    "Iletrado": 0,
    "Inicial": 1,
    "Primaria": 2,
    "Secundaria": 3,
    "Técnica": 4,
    "Estudiante": 5,
    "Superior": 6,
    "Egresado": 7,
    "Bachiller": 8,
}

META_COLS = {ID_COL, DATE_COL, TARGET_COL, "MONTH_IDX", "PSEUDO_CLIENT_ID"}


def load_raw_data(
    data_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw train, test, and submission template with safe NA parsing and schema checks."""
    dpath = Path(data_dir) if data_dir is not None else DATA_DIR
    train = pd.read_csv(dpath / "entrenamiento.csv", na_values=NA_VALUES, keep_default_na=True)
    test = pd.read_csv(dpath / "prueba.csv", na_values=NA_VALUES, keep_default_na=True)
    sub = pd.read_csv(dpath / "plantilla_envio.csv")

    assert train.shape == (272730, 50), f"Unexpected train shape: {train.shape}"
    assert test.shape == (68248, 49), f"Unexpected test shape: {test.shape}"
    assert sub.shape == (68248, 2), f"Unexpected template shape: {sub.shape}"
    assert [c for c in train.columns if c != TARGET_COL] == list(test.columns), "Train/test column mismatch"
    assert (test[ID_COL].values == sub[ID_COL].values).all(), "Test ID_REGISTRO order differs from template"

    # Strip whitespace on string columns and enforce numeric dtypes on non-categorical features
    num_cols = [c for c in test.columns if c not in CAT_COLS and c not in (ID_COL, DATE_COL)]
    for df in (train, test):
        for c in [ID_COL, DATE_COL] + CAT_COLS:
            mask = df[c].notna()
            if mask.any():
                df.loc[mask, c] = df.loc[mask, c].astype(str).str.strip()
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
    train[TARGET_COL] = train[TARGET_COL].astype(np.int8)

    return train, test, sub


def build_pseudo_client_id(df: pd.DataFrame) -> pd.Series:
    """Reconstruct deterministic pseudo-client ID across monthly snapshots (May-Sep 2025).

    Uses static client profile + SBS/ENT origin cohort adjusted for Oracle MONTHS_BETWEEN.
    Achieves ~83.5% consecutive-month match rate and <2% same-month collision.
    IMPORTANT: Use for GroupKFold or leak-free feature deltas ONLY. NEVER build lag_TARGET
    because 2025-07-31 TARGET spans a 2-month window (artificial 0.824 AUC with Aug TARGET).
    """
    m_idx = df[DATE_COL].map(MONTH_TO_IDX).astype(float)
    sf_orig = (df["ANTIGÜEDAD_SF"] - m_idx).fillna(-999.0).round(0).astype(np.int64)

    # Coarse integer origin bucket of ENT first disbursement as secondary disambiguator
    raw31 = np.round((df["ANTIGUEDAD_PRIMER_DESEM_ENT"] - m_idx) * 31)
    is_30d = df[DATE_COL].isin(["2025-06-30", "2025-09-30"])
    is_int = np.isclose(df["ANTIGUEDAD_PRIMER_DESEM_ENT"].fillna(-1.0) % 1, 0.0, atol=1e-4)
    ent_orig31 = np.where(
        df["ANTIGUEDAD_PRIMER_DESEM_ENT"].isna(),
        -999999,
        raw31 + np.where(is_30d & (~is_int), 1, 0),
    ).astype(np.int64)

    key_df = pd.DataFrame(
        {
            "g": df["GENERO"].fillna("?").astype(str),
            "ing": df["INGRESO"].fillna(-1.0).round(2).astype(str),
            "sf": sf_orig.astype(str),
            "ec": df["ESTADO_CIVIL"].fillna("?").astype(str),
            "tv": df["TIPO_VIVIENDA"].fillna("?").astype(str),
            "ne": df["NIVEL_EDUCATIVO"].fillna("?").astype(str),
            "ent_na": df["ANTIGUEDAD_PRIMER_DESEM_ENT"].isna().astype(str),
            "ent_m": np.floor((ent_orig31 / 31.0) + 0.5).astype(np.int64).astype(str),
        },
        index=df.index,
    )
    # Note: ent_m can shift if new first desem? No, PRIMER_DESEM is first ever disbursement in ENT!
    # We use hash_pandas_object on the primary static + sf_orig tuple for maximum cross-month recall
    primary_df = key_df[["g", "ing", "sf", "ec", "tv", "ne"]]
    return pd.util.hash_pandas_object(primary_df, index=False).astype("uint64")


def clean_base_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_mode: Literal["category", "str", "ordinal"] = "category",
    fix_antiguedad_sf_drift: bool = True,
    add_missing_flags: bool = True,
    clip_negative_avance: bool = False,
    add_client_id: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply leak-free, train/test-consistent base cleaning for tree/linear models.

    Parameters
    ----------
    cat_mode : {"category", "str", "ordinal"}
        - "category": unified pd.Categorical across train+test (LightGBM / XGBoost enable_categorical=True)
        - "str": clean strings with "__MISSING__" sentinel (CatBoost)
        - "ordinal": integer codes 0..K-1 with -1 for missing (sklearn / MLP / linear)
    fix_antiguedad_sf_drift : bool
        Replaces the drifting SBS historical ceiling (226 in May -> 230 in Sep, KS=0.154)
        with `ANTIGUEDAD_SF_CAPPED` (capped at 225) + `ANTIGUEDAD_SF_AT_CAP` indicator.
    add_missing_flags : bool
        Adds deduplicated binary missingness flags for informative missing blocks.
    clip_negative_avance : bool
        Always adds `AVANCE_MONTO_MAX_IS_NEG`; if True, also clips `AVANCE_MONTO_MAX` at 0.0.
    add_client_id : bool
        Adds `PSEUDO_CLIENT_ID` column (excluded from `get_feature_columns`) for GroupKFold.
    """
    tr = train_df.copy()
    te = test_df.copy()

    for df in (tr, te):
        df["MONTH_IDX"] = df[DATE_COL].map(MONTH_TO_IDX).astype(np.int8)

        if add_client_id:
            df["PSEUDO_CLIENT_ID"] = build_pseudo_client_id(df)

        if add_missing_flags:
            df["MISS_ENT_HIST_BLOCK"] = df["ANTIGUEDAD_PRIMER_DESEM_ENT"].isna().astype(np.int8)
            df["MISS_NRO_DESEM_60M"] = df["NRO_DESEMBOLSOS_ENT_ULT60M"].isna().astype(np.int8)
            df["MISS_PROM_INC_RCC_60M"] = df["PROM_INC_RCC_ULT60M"].isna().astype(np.int8)
            df["MISS_INGRESO"] = df["INGRESO"].isna().astype(np.int8)
            df["MISS_NIVEL_EDUCATIVO"] = df["NIVEL_EDUCATIVO"].isna().astype(np.int8)
            df["MISS_TIPO_VIVIENDA"] = df["TIPO_VIVIENDA"].isna().astype(np.int8)
            df["MISS_RCC_BLOCK"] = df["SALCAP_TOT_RCC"].isna().astype(np.int8)
            feat_raw_cols = [c for c in te.columns if c not in (ID_COL, DATE_COL)]
            df["N_MISSING_RAW"] = df[feat_raw_cols].isna().sum(axis=1).astype(np.int8)

        # Negative AVANCE_MONTO_MAX indicator (244 train, 56 test; TARGET rate 16.4% vs 21.1%)
        df["AVANCE_MONTO_MAX_IS_NEG"] = (df["AVANCE_MONTO_MAX"] < 0).astype(np.int8)
        if clip_negative_avance:
            df["AVANCE_MONTO_MAX"] = df["AVANCE_MONTO_MAX"].clip(lower=0.0)

        # Domain-aligned ordinal encodings (useful alongside categoricals)
        df["PEOR_CALIF_ORD"] = (
            df["PEOR_CALIFICACION_RCC_ULT12M"].map(ORDINAL_PEOR_CALIF_MAP).fillna(-2).astype(np.int8)
        )
        df["NIVEL_EDUC_ORD"] = (
            df["NIVEL_EDUCATIVO"].map(ORDINAL_NIVEL_EDUC_MAP).fillna(-1).astype(np.int8)
        )

        # Neutralize the SBS historical truncation cap drift (226 + MONTH_IDX -> KS drops from 0.154 to ~0.004)
        if fix_antiguedad_sf_drift:
            sbs_cap = 226.0 + df["MONTH_IDX"].astype(float)
            df["ANTIGUEDAD_SF_AT_CAP"] = (df["ANTIGÜEDAD_SF"] >= sbs_cap).astype(np.int8)
            df["ANTIGUEDAD_SF_CAPPED"] = np.minimum(df["ANTIGÜEDAD_SF"], 225.0)

    # Consistent categorical encoding across train and test
    for c in CAT_COLS:
        tr_s = tr[c].fillna("__MISSING__").astype(str)
        te_s = te[c].fillna("__MISSING__").astype(str)
        categories = sorted(set(tr_s.unique()) | set(te_s.unique()))
        if cat_mode == "category":
            dtype = pd.CategoricalDtype(categories=categories, ordered=False)
            tr[c] = tr_s.astype(dtype)
            te[c] = te_s.astype(dtype)
        elif cat_mode == "str":
            tr[c] = tr_s
            te[c] = te_s
        elif cat_mode == "ordinal":
            cat_map = {v: (i if v != "__MISSING__" else -1) for i, v in enumerate(categories)}
            tr[c] = tr_s.map(cat_map).astype(np.int16)
            te[c] = te_s.map(cat_map).astype(np.int16)
        else:
            raise ValueError(f"Unknown cat_mode: {cat_mode}")

    return tr, te


def get_feature_columns(
    df: pd.DataFrame,
    drop_raw_antiguedad_sf: bool = True,
    extra_drop: list[str] | None = None,
) -> list[str]:
    """Return modeling feature columns, safely excluding ID, FECHA, TARGET, and metadata."""
    drop = set(META_COLS)
    if drop_raw_antiguedad_sf and "ANTIGUEDAD_SF_CAPPED" in df.columns:
        drop.add("ANTIGÜEDAD_SF")
    if extra_drop:
        drop.update(extra_drop)
    return [c for c in df.columns if c not in drop]


def get_oot_split(
    train_df: pd.DataFrame,
    july_weight: float = 1.0,
    exclude_july: bool = False,
) -> dict[str, np.ndarray]:
    """Return canonical Out-of-Time split: train on May-Jul 2025, validate on Aug 2025 (68,514 rows).

    Both @model_lgbm and @model_xgb MUST evaluate OOT ROC-AUC on `val_idx` (`FECHA == '2025-08-31'`)
    so validation scores and `oof_lgbm.npy` / `oof_xgb.npy` align 1-to-1.
    """
    fechas = train_df[DATE_COL].values
    val_mask = fechas == OOT_VAL_MONTH
    if exclude_july:
        tr_mask = (fechas < OOT_VAL_MONTH) & (fechas != SPIKE_MONTH)
    else:
        tr_mask = fechas < OOT_VAL_MONTH

    tr_idx = np.flatnonzero(tr_mask)
    val_idx = np.flatnonzero(val_mask)

    tr_weights = np.ones(len(tr_idx), dtype=np.float64)
    if not exclude_july and july_weight != 1.0:
        tr_weights[fechas[tr_idx] == SPIKE_MONTH] = float(july_weight)

    return {
        "tr_idx": tr_idx,
        "val_idx": val_idx,
        "tr_weights": tr_weights,
    }


def validate_submission(
    sub_path: Path | str,
    template_path: Path | str | None = None,
) -> dict[str, object]:
    """Strictly validate a submission CSV against `data/plantilla_envio.csv`."""
    spath = Path(sub_path)
    tpath = Path(template_path) if template_path is not None else (DATA_DIR / "plantilla_envio.csv")

    if not spath.exists():
        raise FileNotFoundError(f"Submission file not found: {spath}")

    tmpl = pd.read_csv(tpath)
    sub = pd.read_csv(spath)

    errors: list[str] = []
    if list(sub.columns) != [ID_COL, SUB_PROB_COL]:
        errors.append(f"Invalid columns: {list(sub.columns)} != {[ID_COL, SUB_PROB_COL]}")
    if len(sub) != len(tmpl):
        errors.append(f"Row count mismatch: {len(sub)} != {len(tmpl)}")
    if ID_COL in sub.columns and len(sub) == len(tmpl):
        if not (sub[ID_COL].values == tmpl[ID_COL].values).all():
            if set(sub[ID_COL]) == set(tmpl[ID_COL]):
                errors.append("ID_REGISTRO values match as a set, but row order differs from plantilla_envio.csv!")
            else:
                errors.append("ID_REGISTRO values do not match plantilla_envio.csv!")

    probs = pd.to_numeric(sub[SUB_PROB_COL], errors="coerce") if SUB_PROB_COL in sub.columns else pd.Series(dtype=float)
    n_nan = int(probs.isna().sum())
    n_inf = int(np.isinf(probs.dropna()).sum()) if len(probs) else 0
    if n_nan > 0:
        errors.append(f"PROBABILIDAD contains {n_nan} NaN/non-numeric values")
    if n_inf > 0:
        errors.append(f"PROBABILIDAD contains {n_inf} infinite values")

    p_min = float(probs.min()) if len(probs) and n_nan < len(probs) else float("nan")
    p_max = float(probs.max()) if len(probs) and n_nan < len(probs) else float("nan")
    p_std = float(probs.std()) if len(probs) and n_nan < len(probs) else float("nan")
    p_mean = float(probs.mean()) if len(probs) and n_nan < len(probs) else float("nan")
    n_unique = int(probs.nunique(dropna=True))

    if p_min < 0.0 or p_max > 1.0:
        errors.append(f"PROBABILIDAD out of [0, 1] bounds: min={p_min:.6f}, max={p_max:.6f}")
    if p_std < 1e-6 or n_unique < 10:
        errors.append(f"PROBABILIDAD appears degenerate/constant: std={p_std:.6e}, n_unique={n_unique}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "rows": len(sub),
        "min": p_min,
        "p01": float(probs.quantile(0.01)) if len(probs) else float("nan"),
        "median": float(probs.median()) if len(probs) else float("nan"),
        "mean": p_mean,
        "p99": float(probs.quantile(0.99)) if len(probs) else float("nan"),
        "max": p_max,
        "std": p_std,
        "n_unique": n_unique,
    }
