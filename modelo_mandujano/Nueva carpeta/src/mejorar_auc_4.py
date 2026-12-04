"""TODO EN UNO (parte 4) — modelos de otra familia que nunca se probaron.

El ensemble actual es todo boosting (LightGBM, CatBoost, XGBoost) + un logístico con splines.
Aquí se prueban dos familias distintas, que se equivocan en clientes distintos:
  extratrees  Bosque de árboles independientes y promediados (bagging, no boosting).
  mlp         Red neuronal pequeña (2 capas) sobre variables transformadas a escala normal.

Ambos usan julio corregido. Cada uno se valida en agosto (disjoint por cliente), se mezcla con la
base (ensemble + julio_corr_grande) con peso anidado y bootstrap pareado, y genera su submission
partiendo de sub_ranking (el que se subió). `final_todo4` junta los que ganen en >= 90 %.

Requiere haber corrido mejorar_auc.py y mejorar_auc_2.py antes.
Salidas: resultados/subs4/sub_<modelo>.csv (+ _lagy) y resultados/mejora4_salida.txt
Uso: botón ▶ en VS Code, o  python src/mejorar_auc_4.py   (~25 min)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, ID_COL, OUTPUTS_DIR, SUB_PROB_COL  # noqa: E402
from src.mejorar_auc_2 import FEATS, Ctx, clip_logit  # noqa: E402
from src.paso4_experimentos import MAY_JUL  # noqa: E402
from src.utils_eval import RESULTS_DIR, fmt_boot, paired_boot, start_log  # noqa: E402

AUG = "2025-08-31"


def to_matrix(x_fit: pd.DataFrame, x_list: list[pd.DataFrame], scale: bool) -> list[np.ndarray]:
    """Categorías -> códigos, inf -> NaN, imputación por mediana (y escala normal si scale). Se ajusta SOLO con x_fit."""
    def _num(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        for col in d.columns:
            if str(d[col].dtype) == "category":
                d[col] = d[col].cat.codes.astype(float)
        return d.replace([np.inf, -np.inf], np.nan).astype(float)

    a = _num(x_fit)
    # recorta extremos (0.1 % - 99.9 %) con cuantiles del entrenamiento
    lo, hi = a.quantile(0.001), a.quantile(0.999)
    steps = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(QuantileTransformer(n_quantiles=500, output_distribution="normal", subsample=100_000, random_state=0))
    z = a.clip(lo, hi, axis=1).values
    for s in steps:
        z = s.fit_transform(z)
    outs = []
    for df in x_list:
        m = _num(df).clip(lo, hi, axis=1).values
        for s in steps:
            m = s.transform(m)
        outs.append(m)
    return outs


def make_model(kind: str, seed: int):
    if kind == "extratrees":
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=100, max_features=0.3,
                                    n_jobs=-1, random_state=seed)
    return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=1024, learning_rate_init=1e-3,
                         max_iter=40, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
                         random_state=seed)


def fit_predict(kind: str, c: Ctx, idx: np.ndarray, x_eval: pd.DataFrame) -> np.ndarray:
    x_tr, x_ev = c.tr.iloc[idx][FEATS], x_eval[FEATS]
    m_tr, m_ev = to_matrix(x_tr, [x_tr, x_ev], scale=(kind == "mlp"))
    model = make_model(kind, 42).fit(m_tr, c.y_rel[idx])
    return model.predict_proba(m_ev)[:, 1]


def run_model(kind: str, c: Ctx, z_rank_test: np.ndarray, keep: dict) -> None:
    t0 = time.time()
    print(f"\n>>> {kind}", flush=True)
    pos = np.full(len(c.tr), -1)
    pos[np.flatnonzero(c.va)] = np.arange(c.va.sum())
    oof = np.zeros(c.va.sum())
    for k, (ti, vi) in enumerate(c.folds):
        ti = ti[np.isin(c.f[ti], list(MAY_JUL)) & (c.w_rel[ti] > 0)]
        oof[pos[vi]] = fit_predict(kind, c, ti, c.tr.iloc[vi])
        print(f"    fold {k + 1}/5 listo ({time.time() - t0:.0f}s)", flush=True)
    np.save(c.out_dir / f"oof_{kind}.npy", oof)

    ens = np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy")
    print(f"  {kind} solo AUC={roc_auc_score(c.y, oof):.5f} | Spearman vs ensemble={spearmanr(oof, ens)[0]:.4f} "
          f"(más bajo = más distinto)", flush=True)
    nested, w, ws = c.nested_blend(clip_logit(oof))
    r = c.report(kind, nested, extra=f"(peso={w:.2f}, por fold {np.round(ws, 2)})")

    full = np.flatnonzero(np.isin(c.f, list(MAY_JUL | {AUG})) & (c.w_rel > 0))
    test = fit_predict(kind, c, full, c.te)
    np.save(c.out_dir / f"test_{kind}.npy", test)
    z = (1 - w) * z_rank_test + w * clip_logit(test)
    c.write(kind, z)
    if r["p_a_gana"] >= 0.9 and w > 0:
        keep[kind] = z - z_rank_test
    print(f"  ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["extratrees", "mlp"], choices=["extratrees", "mlp"])
    args = ap.parse_args()
    start_log("mejora4")
    c = Ctx()
    c.out_dir = RESULTS_DIR / "subs4"
    c.out_dir.mkdir(parents=True, exist_ok=True)

    rank_sub = pd.read_csv(RESULTS_DIR / "subs2" / "sub_ranking.csv")
    assert (rank_sub[ID_COL].values == c.tmpl[ID_COL].values).all()
    z_rank_test = clip_logit(rank_sub[SUB_PROB_COL].values)

    keep: dict[str, np.ndarray] = {}
    for kind in args.modelos:
        try:
            run_model(kind, c, z_rank_test, keep)
        except Exception as e:  # si uno falla, sigue con el otro
            print(f"  !! {kind} falló: {type(e).__name__}: {e}", flush=True)

    print(f"\n>>> FINAL: sub_ranking + {list(keep)}", flush=True)
    if keep:
        c.write("final_todo4", z_rank_test + sum(keep.values()))
    else:
        print("  Ninguno ganó en >= 90 %: se mantiene sub_ranking_lagy.csv", flush=True)

    print("\n=== RESUMEN: cuánto suma cada modelo (validación en agosto) ===")
    for n, d, lo, hi, p in sorted(c.summary, key=lambda r: -r[1]):
        flag = "  <- mejora real" if lo > 0 else ("  <- probable" if p >= 0.9 else "")
        print(f"  {n:12s} {d:+.5f}  IC95 [{lo:+.5f}, {hi:+.5f}]  P(gana)={p:.2f}{flag}")
    print("\nLISTO. Pásale a Claude el archivo resultados/mejora4_salida.txt")


if __name__ == "__main__":
    main()
