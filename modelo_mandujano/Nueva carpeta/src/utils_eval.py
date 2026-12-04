"""Utilidades compartidas para los scripts de análisis (paso1 ... paso5).

No se corre directamente: lo importan los demás scripts.
Contiene:
- Carga de las variables de model_lgbm.py (con caché en outputs/).
- Rezagos por PSEUDO_CLIENT_ID (mes anterior / mes siguiente).
- Target del mes anterior (LAG1_TARGET) sin la contaminación de julio.
- Folds disjuntos por cliente (los mismos que usa model_lgbm.py).
- Bootstrap pareado por cliente para comparar dos predicciones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    DATE_COL,
    OOT_VAL_MONTH,
    OUTPUTS_DIR,
    TARGET_COL,
    clean_base_features,
    load_raw_data,
)
from src.model_lgbm import build_lgbm_features  # noqa: E402

# Todo lo que generan estos scripts va a resultados/ (aparte de outputs/, que es del pipeline de tu amigo)
RESULTS_DIR = PROJECT_ROOT / "resultados"
EXP_DIR = RESULTS_DIR / "exp"
AUG_IDX = 3  # MONTH_IDX de 2025-08-31 (mayo = 0)


class _Tee:
    """Escribe a la vez en consola y en un archivo."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def start_log(name: str) -> Path:
    """Guarda todo lo que se imprime en resultados/<name>_salida.txt (además de mostrarlo en consola)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}_salida.txt"
    log_file = open(path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    print(f"[log] guardando salida en {path}")
    return path

# Variables de calendario cuyos decimales dependen de si el mes tiene 30 o 31 días
CALENDAR_COLS = ["MESES_VIG_CREORI_MIN", "ANTIGUEDAD_PRIMER_DESEM_ENT"]


def load_all_frames(round_calendar: bool = False, use_cache: bool = True) -> pd.DataFrame:
    """Devuelve train + test concatenados (columna _IS_TEST) con las variables de model_lgbm.py."""
    cache = RESULTS_DIR / f"features_lgbm_rc{int(round_calendar)}.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)

    tr_raw, te_raw, _ = load_raw_data()
    if round_calendar:
        for df in (tr_raw, te_raw):
            for c in CALENDAR_COLS:
                df[c] = df[c].round(0)
    tr, te = clean_base_features(tr_raw, te_raw, cat_mode="category")
    tr_fe, te_fe = build_lgbm_features(tr, te)
    allx = pd.concat([tr_fe.assign(_IS_TEST=0), te_fe.assign(_IS_TEST=1)], ignore_index=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    allx.to_pickle(cache)
    return allx


def split_frames(allx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa train y test conservando el orden original de filas."""
    tr = allx[allx["_IS_TEST"] == 0].drop(columns="_IS_TEST").reset_index(drop=True)
    te = allx[allx["_IS_TEST"] == 1].drop(columns="_IS_TEST").reset_index(drop=True)
    tr[TARGET_COL] = tr[TARGET_COL].astype(int)
    return tr, te


def lag_merge(df: pd.DataFrame, cols: list[str], lag: int, prefix: str) -> pd.DataFrame:
    """Trae `cols` del mismo PSEUDO_CLIENT_ID `lag` meses atrás (lag=1) o adelante (lag=-1).

    Solo usa filas con ID único dentro de su mes (como model_lgbm.py).
    Devuelve un DataFrame alineado a df.index con columnas `prefix+col` y `_SEEN`
    (1.0 si el cliente existe en ese mes, NaN si no).
    """
    cnt = df.groupby([DATE_COL, "PSEUDO_CLIENT_ID"])[DATE_COL].transform("size")
    uniq = df.loc[cnt == 1, ["MONTH_IDX", "PSEUDO_CLIENT_ID"] + cols].copy()
    uniq["MONTH_IDX"] = uniq["MONTH_IDX"].astype(int) + lag
    uniq["_SEEN"] = 1.0
    uniq = uniq.rename(columns={c: f"{prefix}{c}" for c in cols})

    left = df[["MONTH_IDX", "PSEUDO_CLIENT_ID"]].copy()
    left["MONTH_IDX"] = left["MONTH_IDX"].astype(int)
    out = left.merge(uniq, on=["MONTH_IDX", "PSEUDO_CLIENT_ID"], how="left")
    out = out.drop(columns=["MONTH_IDX", "PSEUDO_CLIENT_ID"])
    out.index = df.index
    out.loc[(cnt != 1).values, :] = np.nan
    return out


def add_lag_target(allx: pd.DataFrame) -> pd.DataFrame:
    """Agrega LAG1_TARGET (target del mes anterior) y HAS_LAG1 (cliente emparejado con el mes anterior).

    En agosto LAG1_TARGET queda NaN a propósito: y_Jul abarca agosto+septiembre y se solapa con y_Aug.
    En septiembre (test) LAG1_TARGET = y_Aug = desembolso durante septiembre: información legítima al corte.
    """
    out = allx.copy()
    m = lag_merge(out, [TARGET_COL], 1, "L1_")
    lag = m[f"L1_{TARGET_COL}"].values.astype(float)
    lag[out["MONTH_IDX"].values == AUG_IDX] = np.nan
    out["LAG1_TARGET"] = lag
    out["HAS_LAG1"] = m["_SEEN"].notna().astype(float).values
    return out


def aug_folds(tr: pd.DataFrame, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Los mismos folds de model_lgbm.py: GroupKFold por cliente sobre todo train, validando solo agosto."""
    f = tr[DATE_COL].values
    return [
        (ti, vi[f[vi] == OOT_VAL_MONTH])
        for ti, vi in GroupKFold(n_splits=n_splits).split(tr, tr[TARGET_COL], tr["PSEUDO_CLIENT_ID"])
    ]


def paired_boot(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap pareado por cliente de AUC(pred_a) - AUC(pred_b).

    Remuestrea clientes (no filas) con reemplazo; las dos predicciones se evalúan
    sobre la misma muestra, así el ruido común se cancela.
    """
    ug, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        diffs[i] = roc_auc_score(y, pred_a, sample_weight=w) - roc_auc_score(y, pred_b, sample_weight=w)
    return {
        "diff": float(diffs.mean()),
        "ic_lo": float(np.percentile(diffs, 2.5)),
        "ic_hi": float(np.percentile(diffs, 97.5)),
        "p_a_gana": float(np.mean(diffs > 0)),
    }


def fmt_boot(r: dict[str, float]) -> str:
    return f"{r['diff']:+.5f} IC95 [{r['ic_lo']:+.5f}, {r['ic_hi']:+.5f}] P(gana)={r['p_a_gana']:.2f}"
