"""PASO 4 — Banco de experimentos con validación disjoint (mismo protocolo que model_lgbm.py).

Cada experimento entrena LightGBM con mayo-julio (o junio-julio) en 4 folds de clientes y predice
agosto en el 5.º fold. Luego se compara contra el experimento `base` con bootstrap pareado por cliente.
Los OOF se guardan en resultados/exp/oof_<experimento>.npy (los usa el paso 5).

Experimentos:
  base                    LGB_Reg de tu amigo con SELECTED + LAG1, mayo-julio
  semilla2                igual que base con otra semilla -> referencia de RUIDO
  julio05 / julio0        peso de julio 0.5 / 0 (julio tiene otra definición de target)
  redondeo                redondea MESES_VIG_CREORI_MIN y ANTIGUEDAD_PRIMER_DESEM_ENT a meses enteros
  vars_nuevas             + cambios mes a mes de desembolsos/créditos, tendencia de 2 meses, "visto antes"
  pca20 / pca40           SOLO componentes principales (ajustadas dentro de cada fold)
  base_pca10              base + 10 componentes principales
  top40                   solo las 40 primeras variables de SELECTED_FEATURES
  julio_corregido         reconstruye la etiqueta de julio a 1 mes usando y_Aug (descarta ambiguos)
  modelo_grande           árboles más grandes y más rondas
  julio_corregido_grande  las dos anteriores juntas
  jun_jul                 entrenando solo junio-julio (régimen de LGB_Lag1)

Uso:
  python src/paso4_experimentos.py                      # todos (tarda)
  python src/paso4_experimentos.py --exp base semilla2 julio05
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, OOT_VAL_MONTH, TARGET_COL  # noqa: E402
from src.model_lgbm import LAG1_FEATURES, SELECTED_FEATURES  # noqa: E402
from src.utils_eval import (  # noqa: E402
    EXP_DIR,
    aug_folds,
    fmt_boot,
    lag_merge,
    load_all_frames,
    paired_boot,
    split_frames,
    start_log,
)

FEATS = SELECTED_FEATURES + LAG1_FEATURES
MAY_JUL = {"2025-05-31", "2025-06-30", "2025-07-31"}
JUN_JUL = {"2025-06-30", "2025-07-31"}
JUL = "2025-07-31"

BASE_LGB = {"objective": "binary", "metric": "auc", "boosting_type": "gbdt", "subsample_freq": 1, "n_jobs": 8, "verbose": -1}
LGB_REG = {**BASE_LGB, "learning_rate": 0.035, "num_leaves": 23, "max_depth": 5, "min_child_samples": 500,
           "colsample_bytree": 0.50, "subsample": 0.75, "reg_alpha": 10.0, "reg_lambda": 60.0, "min_split_gain": 0.1}
LGB_LAG = {**BASE_LGB, "learning_rate": 0.035, "num_leaves": 23, "max_depth": 5, "min_child_samples": 450,
           "colsample_bytree": 0.50, "subsample": 0.75, "reg_alpha": 8.0, "reg_lambda": 50.0, "min_split_gain": 0.1}
LGB_BIG = {**BASE_LGB, "learning_rate": 0.035, "num_leaves": 48, "max_depth": 7, "min_child_samples": 250,
           "colsample_bytree": 0.50, "subsample": 0.75, "reg_alpha": 5.0, "reg_lambda": 30.0}
ROUNDS_REG, ROUNDS_LAG, ROUNDS_BIG = 885, 630, 1200

# ---------------------------------------------------------------------------
# Variables nuevas (con NaN cuando el mes anterior no existe en los datos)
# ---------------------------------------------------------------------------
NEW_D1 = ["NRO_DESEMBOLSOS_ENT_ULT60M", "MONTO_DESEMBOLSADO_ENT", "NRO_CREDITOS_ACTUAL_ENT",
          "NRO_PRODUCTOS_ENT_ULTTOTAL", "MESES_VIG_CREORI_MIN", "NRO_MESES_ACTIVO_ENT_ULT60M",
          "NROENT_TOT_RCC", "PEOR_CALIF_ORD", "INGRESO", "SALDO_CONVENIO_PROM_RCC_ULT12M",
          "TASA_MAXIMA_ACTUAL_ENT", "MESES_PENDIENTES_MAX"]
NEW_D2 = ["SALDO_VIGENTE", "SALCAP_TOT_RCC", "NROENT_DIR_CONSUMO_RCC_3M", "MTOUSO_TARJETA_RCC",
          "SOW_ENT", "SALDO_CONSUMO_PROM_RCC_ULT3M"]
NEW_FEATS = ([f"NEW_D1_{c}" for c in NEW_D1] + ["NEW_DESEM_ENT_1M", "SEEN_L1", "SEEN_L2"]
             + [f"NEW_D2_{c}" for c in NEW_D2])


def add_new_features(allx: pd.DataFrame) -> pd.DataFrame:
    """Cambios mes a mes y a 2 meses por cliente. OJO: SEEN_L1/SEEN_L2 = NaN si el mes previo no existe
    en los datos (mayo / mayo-junio). Marcarlos como 0 hace que el modelo aprenda algo falso."""
    out = allx.copy()
    m1 = lag_merge(out, NEW_D1, 1, "L1_")
    m2 = lag_merge(out, NEW_D2, 2, "L2_")
    for c in NEW_D1:
        out[f"NEW_D1_{c}"] = out[c].values - m1[f"L1_{c}"].values
    seen1 = m1["_SEEN"].notna()
    out["NEW_DESEM_ENT_1M"] = np.where(seen1, (out["NEW_D1_NRO_DESEMBOLSOS_ENT_ULT60M"] > 0).astype(float), np.nan)
    out["SEEN_L1"] = seen1.astype(float).values
    out["SEEN_L2"] = m2["_SEEN"].notna().astype(float).values
    for c in NEW_D2:
        out[f"NEW_D2_{c}"] = out[c].values - m2[f"L2_{c}"].values
    mi = out["MONTH_IDX"].values
    out.loc[mi == 0, "SEEN_L1"] = np.nan
    out.loc[mi <= 1, "SEEN_L2"] = np.nan
    return out


# ---------------------------------------------------------------------------
# PCA ajustado dentro de cada fold (sin fuga)
# ---------------------------------------------------------------------------
def make_pca_transform(n_comp: int, keep_original: bool) -> Callable:
    def _tf(x_tr: pd.DataFrame, x_va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        cats = [c for c in x_tr.columns if str(x_tr[c].dtype) == "category"]
        nums = [c for c in x_tr.columns if c not in cats]
        a = x_tr[nums].replace([np.inf, -np.inf], np.nan).astype(float)
        b = x_va[nums].replace([np.inf, -np.inf], np.nan).astype(float)
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            QuantileTransformer(n_quantiles=500, output_distribution="normal", subsample=100_000, random_state=0),
            PCA(n_components=n_comp, random_state=0),
        )
        sample = a.sample(min(80_000, len(a)), random_state=0)
        pipe.fit(sample)
        ev = pipe[-1].explained_variance_ratio_.sum()
        print(f"      PCA {n_comp} comp. -> varianza explicada {ev:.3f}", flush=True)
        cols = [f"PC{i}" for i in range(n_comp)]
        za = pd.DataFrame(pipe.transform(a), columns=cols, index=x_tr.index)
        zb = pd.DataFrame(pipe.transform(b), columns=cols, index=x_va.index)
        keep = list(x_tr.columns) if keep_original else cats
        return pd.concat([x_tr[keep], za], axis=1), pd.concat([x_va[keep], zb], axis=1)
    return _tf


# ---------------------------------------------------------------------------
# Julio corregido: etiqueta de 1 mes reconstruida con y_Aug
# ---------------------------------------------------------------------------
def relabel_july(tr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """y_Jul cubre ago+sep. Para filas de julio:
      y_Jul=0                         -> 0
      y_Jul=1 y en agosto y_Aug=0     -> 1 (desembolsó en agosto)
      y_Jul=1 y no aparece en agosto  -> 1 (quien toma crédito sale de la base)
      y_Jul=1 y en agosto y_Aug=1     -> ambiguo: peso 0
    Devuelve (y_nuevo, peso)."""
    f = tr[DATE_COL].values
    y = tr[TARGET_COL].values.astype(int).copy()
    nx = lag_merge(tr, [TARGET_COL], -1, "N_")
    seen = nx["_SEEN"].notna().values
    y_next = nx[f"N_{TARGET_COL}"].values
    jul = f == JUL
    amb = jul & (y == 1) & seen & (y_next == 1)
    w = np.where(amb, 0.0, 1.0)
    print(f"      julio: tasa original={y[jul].mean():.3f} | ambiguos={amb[jul].mean():.3f} | "
          f"tasa corregida={y[jul & ~amb].mean():.3f}", flush=True)
    return y, w


# ---------------------------------------------------------------------------
# Entrenamiento disjoint
# ---------------------------------------------------------------------------
def run_disjoint(tr, feats, months, params, rounds, folds, y_train=None, w_train=None,
                 transform=None, seeds=(42,)) -> np.ndarray:
    f = tr[DATE_COL].values
    y_all = tr[TARGET_COL].values if y_train is None else y_train
    w_all = np.ones(len(tr)) if w_train is None else w_train
    val_idx = np.flatnonzero(f == OOT_VAL_MONTH)
    pos = np.full(len(tr), -1)
    pos[val_idx] = np.arange(len(val_idx))
    oof = np.zeros(len(val_idx))
    for k, (ti, vi) in enumerate(folds):
        ti = ti[np.isin(f[ti], list(months))]
        ti = ti[w_all[ti] > 0]
        x_tr, x_va = tr.iloc[ti][feats], tr.iloc[vi][feats]
        if transform is not None:
            x_tr, x_va = transform(x_tr, x_va)
        for s in seeds:
            ds = lgb.Dataset(x_tr, y_all[ti], weight=w_all[ti])
            mdl = lgb.train({**params, "random_state": s}, ds, num_boost_round=rounds)
            oof[pos[vi]] += mdl.predict(x_va) / len(seeds)
        print(f"    fold {k + 1}/5 listo", flush=True)
    return oof


def main() -> None:
    all_names = ["base", "semilla2", "julio05", "julio0", "redondeo", "vars_nuevas", "pca20", "pca40",
                 "base_pca10", "top40", "julio_corregido", "modelo_grande", "julio_corregido_grande", "jun_jul"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=all_names, choices=all_names)
    args = ap.parse_args()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    start_log("paso4_" + "_".join(args.exp) if len(args.exp) <= 3 else "paso4")

    allx = add_new_features(load_all_frames())
    tr, _ = split_frames(allx)
    folds = aug_folds(tr)
    va = tr[DATE_COL].values == OOT_VAL_MONTH
    y_val = tr[TARGET_COL].values[va]
    g_val = tr["PSEUDO_CLIENT_ID"].values[va]
    f = tr[DATE_COL].values

    def spec(name: str) -> dict:
        if name == "base":
            return {}
        if name == "semilla2":
            return {"seeds": (7,)}
        if name == "julio05":
            return {"w_train": np.where(f == JUL, 0.5, 1.0)}
        if name == "julio0":
            return {"w_train": np.where(f == JUL, 0.0, 1.0)}
        if name == "redondeo":
            return {"tr": split_frames(load_all_frames(round_calendar=True))[0]}
        if name == "vars_nuevas":
            return {"feats": FEATS + NEW_FEATS}
        if name == "pca20":
            return {"transform": make_pca_transform(20, keep_original=False)}
        if name == "pca40":
            return {"transform": make_pca_transform(40, keep_original=False)}
        if name == "base_pca10":
            return {"transform": make_pca_transform(10, keep_original=True)}
        if name == "top40":
            return {"feats": SELECTED_FEATURES[:40]}
        if name in ("julio_corregido", "julio_corregido_grande"):
            y_new, w_new = relabel_july(tr)
            extra = {"params": LGB_BIG, "rounds": ROUNDS_BIG} if name.endswith("grande") else {}
            return {"y_train": y_new, "w_train": w_new, **extra}
        if name == "modelo_grande":
            return {"params": LGB_BIG, "rounds": ROUNDS_BIG}
        if name == "jun_jul":
            return {"months": JUN_JUL, "params": LGB_LAG, "rounds": ROUNDS_LAG}
        raise ValueError(name)

    # `base` siempre va primero: los demás se comparan contra él
    names = [n for n in args.exp if n != "base"]
    if "base" in args.exp or not (EXP_DIR / "oof_base.npy").exists():
        names = ["base"] + names
    base_oof = None
    for name in names:
        t0 = time.time()
        print(f"\n>>> {name}", flush=True)
        cfg = {"tr": tr, "feats": FEATS, "months": MAY_JUL, "params": LGB_REG, "rounds": ROUNDS_REG}
        cfg.update(spec(name))
        oof = run_disjoint(cfg.pop("tr"), cfg.pop("feats"), cfg.pop("months"), cfg.pop("params"),
                           cfg.pop("rounds"), folds, **cfg)
        np.save(EXP_DIR / f"oof_{name}.npy", oof)
        auc = roc_auc_score(y_val, oof)
        if name == "base":
            base_oof = oof
            print(f"  [{name}] AUC={auc:.5f} ({time.time() - t0:.0f}s)", flush=True)
            continue
        if base_oof is None:
            base_oof = np.load(EXP_DIR / "oof_base.npy")
        r = paired_boot(y_val, oof, base_oof, g_val)
        print(f"  [{name}] AUC={auc:.5f} | vs base {fmt_boot(r)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
