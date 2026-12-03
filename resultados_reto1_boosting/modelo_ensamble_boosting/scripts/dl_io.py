"""
dl_io.py - Utilidades comunes de E/S y configuracion (Data League 2026 - Reto 1).

Este archivo se distribuye identico dentro de cada Skill para que cada una sea
independiente. NO asume nombres de columnas: todo se lee desde `dl_config.json`
(generado como borrador por la Skill data-audit y CONFIRMADO por el usuario)
o desde argumentos de linea de comandos.

Convencion de configuracion (dl_config.json):
{
  "train_paths": ["ruta/train.csv"],      # uno o varios archivos (csv/parquet), admite glob
  "test_paths":  ["ruta/test.csv"],       # archivo(s) del periodo a predecir (septiembre)
  "id_col": "<columna identificador>",
  "target_col": "<columna objetivo binaria>",
  "period_col": "<columna de periodo/mes>",   # o null si el periodo viene del nombre de archivo
  "period_from_filename_regex": null,        # p.ej. "(\\d{6})" si cada CSV es un mes
  "period_order": ["<p1>", "<p2>", "..."],   # orden cronologico explicito de los periodos de train
  "test_period": "<periodo de test>",
  "drop_cols": [],                           # columnas excluidas (fugas, ids secundarios, etc.)
  "cat_cols": [],                            # categoricas confirmadas
  "sep": null, "encoding": null, "decimal": ".",
  "submission": {"id_col": null, "pred_col": null, "sample_path": null}
}
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Iterable

import numpy as np
import pandas as pd

ARTIFACTS_DIR = os.environ.get("DL_ARTIFACTS", "artifacts")
SOURCE_COL = "__source_file"


# ----------------------------------------------------------------------------
# Configuracion
# ----------------------------------------------------------------------------
def load_config(path: str = "dl_config.json") -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta primero data-audit (audit.py) para generar el "
            "borrador y confirma manualmente id_col, target_col y period_col."
        )
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    pending = [k for k, v in cfg.items() if isinstance(v, str) and v.startswith("CONFIRMAR")]
    if pending:
        raise ValueError(
            f"Campos sin confirmar en {path}: {pending}. Edita el archivo tras revisar la auditoria."
        )
    return cfg


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


# ----------------------------------------------------------------------------
# Lectura de datos
# ----------------------------------------------------------------------------
def _expand(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        matches = sorted(glob.glob(p))
        out.extend(matches if matches else [p])
    return out


def read_any(path: str, sep=None, encoding=None, decimal=".", nrows=None) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=nrows)
    # CSV / TXT: deteccion de separador si no se indica
    kw = dict(sep=sep, encoding=encoding, decimal=decimal, nrows=nrows, low_memory=False)
    if sep is None:
        kw["sep"] = None
        kw["engine"] = "python"
        kw.pop("low_memory")
    try:
        return pd.read_csv(path, **kw)
    except UnicodeDecodeError:
        kw["encoding"] = "latin-1"
        return pd.read_csv(path, **kw)


def load_frames(paths, sep=None, encoding=None, decimal=".", period_regex=None,
                period_col=None, nrows=None) -> pd.DataFrame:
    files = _expand(paths)
    frames = []
    for fp in files:
        df = read_any(fp, sep=sep, encoding=encoding, decimal=decimal, nrows=nrows)
        df[SOURCE_COL] = os.path.basename(fp)
        if period_regex and (period_col is None or period_col not in df.columns):
            m = re.search(period_regex, os.path.basename(fp))
            if not m:
                raise ValueError(f"El regex {period_regex!r} no encontro periodo en {fp}")
            df[period_col or "__period"] = m.group(1)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No se encontraron archivos en {paths}")
    return pd.concat(frames, ignore_index=True, sort=False)


def load_train_test(cfg: dict, nrows=None):
    kw = dict(sep=cfg.get("sep"), encoding=cfg.get("encoding"), decimal=cfg.get("decimal", "."),
              period_regex=cfg.get("period_from_filename_regex"), period_col=cfg.get("period_col"),
              nrows=nrows)
    train = load_frames(cfg["train_paths"], **kw)
    test = load_frames(cfg["test_paths"], **kw) if cfg.get("test_paths") else None
    return train, test


# ----------------------------------------------------------------------------
# Periodos
# ----------------------------------------------------------------------------
def period_rank(series: pd.Series, order: list | None = None) -> pd.Series:
    """Devuelve un entero cronologico por fila. Si `order` se da, se respeta;
    si no, se intenta parsear como fecha/AAAAMM y se ordena."""
    if order:
        mapping = {str(p): i for i, p in enumerate(order)}
        r = series.astype(str).map(mapping)
        if r.isna().any():
            unk = sorted(series[r.isna()].astype(str).unique())[:10]
            raise ValueError(f"Periodos no presentes en period_order: {unk}")
        return r.astype(int)
    parsed = pd.to_datetime(series.astype(str), errors="coerce", format="mixed")
    if parsed.notna().all():
        uniq = sorted(parsed.unique())
        return parsed.map({u: i for i, u in enumerate(uniq)}).astype(int)
    uniq = sorted(series.astype(str).unique())
    return series.astype(str).map({u: i for i, u in enumerate(uniq)}).astype(int)


def feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    excl = {cfg.get("id_col"), cfg.get("target_col"), cfg.get("period_col"), SOURCE_COL,
            "__period", "__prank", "__is_test"}
    excl |= set(cfg.get("drop_cols", []))
    return [c for c in df.columns if c not in excl]


def infer_cat_cols(df: pd.DataFrame, cols: list[str], cfg: dict | None = None) -> list[str]:
    declared = set((cfg or {}).get("cat_cols", []))
    cats = [c for c in cols if c in declared or df[c].dtype == object
            or str(df[c].dtype) in ("category", "string", "str", "bool")]
    return cats


def ensure_dir(path: str = ARTIFACTS_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    return path


# ----------------------------------------------------------------------------
def make_temporal_folds(prank: np.ndarray, scheme: str = "expanding", min_train: int = 1,
                        gap: int = 0, max_train: int | None = None):
    """Devuelve lista de dicts {fold, train_ranks, val_rank, train_idx, val_idx}.

    prank: array entero con el rango cronologico de cada fila (0 = mes mas antiguo).
    scheme:
      - expanding: train = todos los meses < val - gap
      - sliding  : train = ultimos `max_train` meses antes de val - gap
      - last     : un solo fold, valida en el ultimo mes
    gap: meses de separacion entre train y validacion (usar 1 si el objetivo de un mes
         se conoce con retraso o se superpone con el mes siguiente).
    """
    prank = np.asarray(prank)
    uniq = np.sort(np.unique(prank))
    folds = []
    val_candidates = uniq[min_train + gap:]
    if scheme == "last":
        val_candidates = uniq[-1:]
    for k, v in enumerate(val_candidates):
        tr = [u for u in uniq if u <= v - 1 - gap]
        if scheme == "sliding" and max_train:
            tr = tr[-max_train:]
        if len(tr) < min_train:
            continue
        tr_idx = np.where(np.isin(prank, tr))[0]
        va_idx = np.where(prank == v)[0]
        assert prank[tr_idx].max() < v, "Fuga temporal: train contiene meses >= validacion"
        folds.append({"fold": len(folds), "train_ranks": [int(t) for t in tr], "val_rank": int(v),
                      "train_idx": tr_idx, "val_idx": va_idx})
    if not folds:
        raise ValueError("No se pudo construir ningun fold: revisa min_train/gap y numero de meses.")
    return folds


def folds_to_json(folds, rank_to_period: dict):
    return [{"fold": f["fold"], "train_periods": [rank_to_period[r] for r in f["train_ranks"]],
             "val_period": rank_to_period[f["val_rank"]], "n_train": int(len(f["train_idx"])),
             "n_val": int(len(f["val_idx"]))} for f in folds]


def folds_from_json(spec, period_series: pd.Series):
    """Reconstruye indices a partir de folds.json (para que todas las Skills usen los mismos folds)."""
    ps = period_series.astype(str).values
    out = []
    for f in spec:
        tr = np.where(np.isin(ps, [str(p) for p in f["train_periods"]]))[0]
        va = np.where(ps == str(f["val_period"]))[0]
        out.append({**f, "train_idx": tr, "val_idx": va})
    return out



def prepare_train(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Agrega __prank y ordena cronologicamente (estable)."""
    train = train.copy()
    train["__prank"] = period_rank(train[cfg["period_col"]], cfg.get("period_order"))
    return train.sort_values("__prank", kind="stable").reset_index(drop=True)


def get_folds(train: pd.DataFrame, cfg: dict, folds_json: str | None = "artifacts/cv/folds.json",
              scheme: str = "expanding", gap: int = 0, min_train: int = 1):
    """Usa folds.json de temporal-validation si existe (recomendado: mismos folds para todas
    las Skills). Si no existe, construye folds expanding por defecto. `train` debe venir de
    prepare_train()."""
    if folds_json and os.path.exists(folds_json):
        with open(folds_json, encoding="utf-8") as f:
            spec = json.load(f)["folds"]
        folds = folds_from_json(spec, train[cfg["period_col"]])
        src = folds_json
    else:
        r2p = dict(zip(train["__prank"], train[cfg["period_col"]].astype(str)))
        folds = make_temporal_folds(train["__prank"].values, scheme, min_train, gap)
        spec = folds_to_json(folds, r2p)
        folds = [{**s, "train_idx": f["train_idx"], "val_idx": f["val_idx"]} for s, f in zip(spec, folds)]
        src = f"construido ({scheme}, gap={gap})"
    for f in folds:
        if len(f["val_idx"]) == 0 or len(f["train_idx"]) == 0:
            raise ValueError(f"Fold vacio: {f.get('val_period')}")
        assert train["__prank"].values[f["train_idx"]].max() < train["__prank"].values[f["val_idx"]].min(), \
            "Fuga temporal detectada en folds"
    return folds, src


# ----------------------------------------------------------------------------
# Persistencia de tablas (parquet si hay pyarrow; si no, pickle)
# ----------------------------------------------------------------------------
def save_frame(df: pd.DataFrame, path_no_ext: str) -> str:
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    try:
        import pyarrow  # noqa: F401
        p = path_no_ext + ".parquet"
        df.to_parquet(p, index=False)
    except Exception:
        p = path_no_ext + ".pkl"
        df.to_pickle(p)
    return p


def load_frame(path_no_ext: str) -> pd.DataFrame:
    for ext, fn in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle), (".csv", pd.read_csv)):
        if os.path.exists(path_no_ext + ext):
            return fn(path_no_ext + ext)
    if os.path.exists(path_no_ext):
        return read_any(path_no_ext)
    raise FileNotFoundError(path_no_ext)


def load_modeling_data(cfg: dict, fe_dir: str = "artifacts/features"):
    """Si feature-engineering genero train_fe/test_fe, los usa (y respeta selected_features.json);
    si no, carga los datos crudos. Devuelve (train, test, feats, cats)."""
    sel_path = os.path.join(fe_dir, "selected_features.json")
    try:
        train = load_frame(os.path.join(fe_dir, "train_fe"))
        test = load_frame(os.path.join(fe_dir, "test_fe"))
        origin = "features"
    except FileNotFoundError:
        train, test = load_train_test(cfg)
        origin = "crudo"
    train = prepare_train(train, cfg)
    feats = feature_columns(train, cfg)
    if origin == "features" and os.path.exists(sel_path):
        with open(sel_path, encoding="utf-8") as f:
            sel = json.load(f)["selected"]
        feats = [c for c in sel if c in train.columns]
    if test is not None:
        feats = [c for c in feats if c in test.columns]
    cats = infer_cat_cols(train, feats, cfg)
    for c in cats:
        train[c] = train[c].astype(str).fillna("NA")
        if test is not None:
            test[c] = test[c].astype(str).fillna("NA")
    print(f"[datos] origen={origin} | train={train.shape} | test={None if test is None else test.shape} "
          f"| features={len(feats)} (cat={len(cats)})")
    return train, test, feats, cats


def save_predictions(name: str, oof_df: pd.DataFrame, test_df: pd.DataFrame | None,
                     out_dir: str = "artifacts/preds") -> None:
    """Formato comun para ensemble-optimization y roc-auc-analysis:
    oof_<name>.csv : id, periodo, target, pred  (solo filas de meses de validacion)
    test_<name>.csv: id, periodo, pred"""
    os.makedirs(out_dir, exist_ok=True)
    oof_df.to_csv(os.path.join(out_dir, f"oof_{name}.csv"), index=False)
    if test_df is not None:
        test_df.to_csv(os.path.join(out_dir, f"test_{name}.csv"), index=False)
