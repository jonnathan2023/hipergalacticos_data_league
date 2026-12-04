"""TODO EN UNO (parte 5) — dos variantes de boosting que faltaban, con julio corregido.

  xgb   XGBoost (parámetros de XGB_Main de tu amigo) entrenado con la etiqueta de julio corregida.
  dart  LightGBM DART: apaga árboles al azar durante el entrenamiento (suele generalizar mejor).

Igual que mejorar_auc_4: validación disjoint en agosto, mezcla con la base (ensemble + julio_corr_grande)
con peso anidado y bootstrap pareado, y submission partiendo de sub_ranking.
`final_todo5` junta los que ganen en >= 90 %.

Requiere: xgboost instalado (pip install xgboost) y haber corrido mejorar_auc.py y mejorar_auc_2.py.
Salidas: resultados/subs5/sub_<modelo>.csv (+ _lagy) y resultados/mejora5_salida.txt
Uso: botón ▶ en VS Code, o  python src/mejorar_auc_5.py   (~30-40 min)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import ID_COL, OUTPUTS_DIR, SUB_PROB_COL  # noqa: E402
from src.mejorar_auc_2 import FEATS, Ctx, clip_logit  # noqa: E402
from src.paso4_experimentos import LGB_REG, MAY_JUL  # noqa: E402
from src.utils_eval import RESULTS_DIR, start_log  # noqa: E402

AUG = "2025-08-31"
SEEDS = (42, 1337, 2025)

XGB_PARAMS = dict(n_estimators=1000, learning_rate=0.03, max_depth=5, min_child_weight=550, subsample=0.8,
                  colsample_bytree=0.45, reg_alpha=5.0, reg_lambda=110.0, tree_method="hist", n_jobs=8)
LGB_DART = {**LGB_REG, "boosting_type": "dart", "learning_rate": 0.06, "drop_rate": 0.1, "skip_drop": 0.5}
DART_ROUNDS_OOT, DART_ROUNDS_TEST = 500, 530


def to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Categorías -> códigos; inf -> NaN (XGBoost maneja los NaN solo)."""
    d = df.copy()
    for col in d.columns:
        if str(d[col].dtype) == "category":
            d[col] = d[col].cat.codes.astype(float)
    return d.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def fit_predict(kind: str, c: Ctx, idx: np.ndarray, x_eval: pd.DataFrame, rounds: int, seeds) -> np.ndarray:
    pred = np.zeros(len(x_eval))
    for s in seeds:
        if kind == "xgb":
            import xgboost as xgb
            model = xgb.XGBClassifier(**XGB_PARAMS, random_state=s)
            model.fit(to_numeric(c.tr.iloc[idx][FEATS]), c.y_rel[idx], verbose=False)
            pred += model.predict_proba(to_numeric(x_eval[FEATS]))[:, 1] / len(seeds)
        else:
            ds = lgb.Dataset(c.tr.iloc[idx][FEATS], c.y_rel[idx])
            mdl = lgb.train({**LGB_DART, "random_state": s}, ds, num_boost_round=rounds)
            pred += mdl.predict(x_eval[FEATS]) / len(seeds)
    return pred


def run_model(kind: str, c: Ctx, z_rank_test: np.ndarray, keep: dict) -> None:
    t0 = time.time()
    print(f"\n>>> {kind}", flush=True)
    r_oot, r_test = (0, 0) if kind == "xgb" else (DART_ROUNDS_OOT, DART_ROUNDS_TEST)
    pos = np.full(len(c.tr), -1)
    pos[np.flatnonzero(c.va)] = np.arange(c.va.sum())
    oof = np.zeros(c.va.sum())
    for k, (ti, vi) in enumerate(c.folds):
        ti = ti[np.isin(c.f[ti], list(MAY_JUL)) & (c.w_rel[ti] > 0)]
        oof[pos[vi]] = fit_predict(kind, c, ti, c.tr.iloc[vi], r_oot, (42,))
        print(f"    fold {k + 1}/5 listo ({time.time() - t0:.0f}s)", flush=True)
    np.save(c.out_dir / f"oof_{kind}.npy", oof)

    ens = np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy")
    print(f"  {kind} solo AUC={roc_auc_score(c.y, oof):.5f} | Spearman vs ensemble={spearmanr(oof, ens)[0]:.4f}", flush=True)
    nested, w, ws = c.nested_blend(clip_logit(oof))
    r = c.report(kind, nested, extra=f"(peso={w:.2f}, por fold {np.round(ws, 2)})")

    full = np.flatnonzero(np.isin(c.f, list(MAY_JUL | {AUG})) & (c.w_rel > 0))
    test = fit_predict(kind, c, full, c.te, r_test, SEEDS)
    np.save(c.out_dir / f"test_{kind}.npy", test)
    z = (1 - w) * z_rank_test + w * clip_logit(test)
    c.write(kind, z)
    if r["p_a_gana"] >= 0.9 and w > 0:
        keep[kind] = z - z_rank_test
    print(f"  ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["xgb", "dart"], choices=["xgb", "dart"])
    args = ap.parse_args()
    start_log("mejora5")
    c = Ctx()
    c.out_dir = RESULTS_DIR / "subs5"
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
        c.write("final_todo5", z_rank_test + sum(keep.values()))
    else:
        print("  Ninguno ganó en >= 90 %: se mantiene sub_ranking_lagy.csv", flush=True)

    print("\n=== RESUMEN: cuánto suma cada modelo (validación en agosto) ===")
    for n, d, lo, hi, p in sorted(c.summary, key=lambda r: -r[1]):
        flag = "  <- mejora real" if lo > 0 else ("  <- probable" if p >= 0.9 else "")
        print(f"  {n:6s} {d:+.5f}  IC95 [{lo:+.5f}, {hi:+.5f}]  P(gana)={p:.2f}{flag}")
    print("\nLISTO. Pásale a Claude el archivo resultados/mejora5_salida.txt")


if __name__ == "__main__":
    main()
