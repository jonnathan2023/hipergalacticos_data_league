"""
ensemble.py - Ensamblado de modelos usando SOLO predicciones out-of-fold temporales.
El archivo de test nunca se usa para elegir modelos, pesos ni metodo.

    python ensemble.py --config dl_config.json                          # todos los oof_*.csv
    python ensemble.py --config dl_config.json --models catboost lightgbm xgboost --space rank

Metodos evaluados (todos con evaluacion honesta "fuera de mes"):
  mean      : promedio simple (rank / prob / logit)
  weighted  : pesos >=0 que suman 1, optimizados maximizando AUC medio por mes;
              evaluacion leave-one-month-out (pesos aprendidos sin el mes evaluado)
  best_single: mejor modelo individual elegido sin el mes evaluado (LOMO)
  hill      : seleccion greedy con reemplazo (Caruana 2004), misma evaluacion LOMO
  stack_fwd : regresion logistica sobre logit(preds), entrenada solo con meses ANTERIORES
              al mes evaluado (forward); el primer mes no se evalua
Regla de decision: se elige el metodo con mayor AUC fuera-de-mes; si su ventaja sobre `mean`
es < --min-gain, se prefiere `mean` (menos riesgo de sobreajuste).

Salidas: artifacts/ensemble/ensemble_report.csv, weights.json y artifacts/preds/test_ensemble.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import load_config, save_json  # noqa: E402


def transform(P: np.ndarray, groups: np.ndarray, space: str) -> np.ndarray:
    """rank: percentil dentro de cada mes (comparable entre meses y con test);
    logit: log-odds; prob: sin cambios."""
    if space == "rank":
        out = np.zeros_like(P, dtype=float)
        for gval in pd.unique(groups):
            m = groups == gval
            out[m] = pd.DataFrame(P[m]).rank(pct=True).values
        return out
    if space == "logit":
        return logit(np.clip(P, 1e-6, 1 - 1e-6))
    return P


def mean_auc(y, s, groups):
    return float(np.mean([roc_auc_score(y[groups == g], s[groups == g]) for g in pd.unique(groups)]))


def fit_weights(Z, y, groups, n_starts=8, seed=0):
    k = Z.shape[1]
    rng = np.random.RandomState(seed)

    def neg(theta):
        w = np.exp(theta) / np.exp(theta).sum()
        return -mean_auc(y, Z @ w, groups)
    best = None
    for s in range(n_starts):
        x0 = np.zeros(k) if s == 0 else rng.normal(0, 1, k)
        r = minimize(neg, x0, method="Nelder-Mead", options={"maxiter": 400 * k, "xatol": 1e-4, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    w = np.exp(best.x) / np.exp(best.x).sum()
    return w


def hill_climb(Z, y, groups, max_iter=50, tol=1e-5):
    k = Z.shape[1]
    counts = np.zeros(k)
    cur = None
    cur_auc = -1
    for _ in range(max_iter):
        best_j, best_auc = None, cur_auc
        for j in range(k):
            c = counts.copy()
            c[j] += 1
            auc = mean_auc(y, Z @ (c / c.sum()), groups)
            if auc > best_auc + tol:
                best_j, best_auc = j, auc
        if best_j is None:
            break
        counts[best_j] += 1
        cur_auc = best_auc
        cur = counts / counts.sum()
    return cur if cur is not None else np.ones(k) / k


def best_single(Z, y, groups):
    """Elige el mejor modelo individual (one-hot); evaluado con LOMO es una referencia justa."""
    w = np.zeros(Z.shape[1])
    w[int(np.argmax([mean_auc(y, Z[:, j], groups) for j in range(Z.shape[1])]))] = 1.0
    return w


def lomo(fitter, Z, y, groups):
    """Leave-one-month-out: pesos aprendidos con los otros meses, AUC en el mes excluido."""
    res = {}
    for gval in pd.unique(groups):
        tr = groups != gval
        w = fitter(Z[tr], y[tr], groups[tr])
        res[gval] = roc_auc_score(y[~tr], Z[~tr] @ w)
    return res


def stack_forward(Z, y, groups, order, C=1.0):
    res = {}
    for i, gval in enumerate(order):
        if i == 0:
            continue
        tr = np.isin(groups, order[:i])
        lr = LogisticRegression(C=C, max_iter=1000).fit(Z[tr], y[tr])
        res[gval] = roc_auc_score(y[groups == gval], lr.decision_function(Z[groups == gval]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--preds-dir", default="artifacts/preds")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--space", default="rank", choices=["rank", "logit", "prob"])
    ap.add_argument("--min-gain", type=float, default=0.0005)
    ap.add_argument("--out", default="artifacts/ensemble")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = load_config(a.config)
    idc, per, tgt = cfg["id_col"], cfg["period_col"], cfg["target_col"]

    names = [os.path.basename(f)[4:-4] for f in sorted(glob.glob(os.path.join(a.preds_dir, "oof_*.csv")))]
    names = [n for n in names if not n.startswith("ensemble") and (not a.models or n in a.models)]
    if len(names) < 2:
        sys.exit("Se necesitan al menos 2 modelos con oof_*.csv")
    oof = None
    for n in names:
        d = pd.read_csv(os.path.join(a.preds_dir, f"oof_{n}.csv")).rename(columns={"pred": n})
        oof = d if oof is None else oof.merge(d[[idc, per, n]], on=[idc, per], how="inner")
    sizes = {n: len(pd.read_csv(os.path.join(a.preds_dir, f"oof_{n}.csv"), usecols=[idc])) for n in names}
    if len(set(sizes.values())) > 1 or len(oof) != max(sizes.values()):
        print(f"[AVISO] Los OOF no cubren las mismas filas {sizes}; se usan {len(oof):,} filas comunes. "
              "Lo correcto es generar todos los modelos con el mismo folds.json.")
    y = oof[tgt].astype(int).values
    groups = oof[per].astype(str).values
    order = sorted(pd.unique(groups), key=str)
    Z = transform(oof[names].values, groups, a.space)

    single = {n: mean_auc(y, Z[:, j], groups) for j, n in enumerate(names)}
    print(f"# Ensamblado ({a.space}) | modelos {names} | meses OOF {order}\n")
    print("AUC medio por mes de cada modelo:", {k: round(v, 5) for k, v in single.items()})

    eq = np.ones(len(names)) / len(names)
    results = {
        "mean": {g: roc_auc_score(y[groups == g], Z[groups == g] @ eq) for g in order},
        "weighted": lomo(fit_weights, Z, y, groups),
        "hill": lomo(hill_climb, Z, y, groups),
    }
    if len(order) >= 2:
        results["stack_fwd"] = stack_forward(Z, y, groups, order)
    results["best_single"] = lomo(best_single, Z, y, groups)

    rows = []
    for k, r in results.items():
        common = [g for g in order if g in r]
        rows.append({"metodo": k, **{f"auc_{g}": r.get(g, np.nan) for g in order},
                     "auc_media_fuera_mes": np.mean([r[g] for g in common]),
                     "std": np.std([r[g] for g in common]), "meses_eval": len(common)})
    rep = pd.DataFrame(rows).sort_values("auc_media_fuera_mes", ascending=False)
    # comparacion justa del stacking: mismos meses que puede evaluar
    if "stack_fwd" in results:
        mm = list(results["stack_fwd"])
        print(f"(stack_fwd se evalua solo en {mm}; mean en esos meses = "
              f"{np.mean([results['mean'][g] for g in mm]):.5f})")
    rep.to_csv(os.path.join(a.out, "ensemble_report.csv"), index=False)
    print("\n" + rep.round(5).to_string(index=False))

    # Decision
    full_eval = rep[rep.meses_eval == len(order)].set_index("metodo").auc_media_fuera_mes
    chosen = full_eval.idxmax()
    if chosen not in ("mean",) and full_eval[chosen] - full_eval["mean"] < a.min_gain:
        chosen = "mean"
    if chosen == "best_single":
        w = best_single(Z, y, groups)
    elif chosen == "weighted":
        w = fit_weights(Z, y, groups)
    elif chosen == "hill":
        w = hill_climb(Z, y, groups)
    else:
        w = eq
    print(f"\n[decision] metodo={chosen} | pesos finales (ajustados con TODOS los meses OOF): "
          f"{ {n: round(float(v), 4) for n, v in zip(names, w)} }")
    if "stack_fwd" in rep.metodo.values:
        sf = rep.set_index("metodo").auc_media_fuera_mes["stack_fwd"]
        print(f"  stacking forward (meses evaluables) = {sf:.5f}; no se elige automaticamente por evaluarse en menos meses.")

    # Test: mismo espacio de transformacion; el test NO interviene en ninguna decision anterior
    tests = {}
    for n in names:
        p = os.path.join(a.preds_dir, f"test_{n}.csv")
        if os.path.exists(p):
            tests[n] = pd.read_csv(p).set_index(idc).pred
    if len(tests) == len(names):
        T = pd.DataFrame(tests)
        if T.isna().any().any():
            sys.exit("[ERROR] Hay nulos/ids no alineados en las predicciones de test")
        Zt = transform(T.values, np.zeros(len(T)), a.space)
        blend = Zt @ w
        if a.space == "logit":
            blend = expit(blend)
        blend = np.clip(blend, 0, 1)
        out = pd.DataFrame({idc: T.index, "pred": blend})
        out.to_csv(os.path.join(a.preds_dir, "test_ensemble.csv"), index=False)
        # OOF del ensamble con los pesos finales (in-sample para pesos => solo referencia)
        oof_out = oof[[idc, per, tgt]].copy()
        oof_out["pred"] = Z @ w if a.space != "logit" else expit(Z @ w)
        oof_out.to_csv(os.path.join(a.out, "oof_ensemble_insample.csv"), index=False)
        print(f"[OK] {a.preds_dir}/test_ensemble.csv ({len(out):,} filas). "
              f"Nota: con space=rank el score es un percentil (0-1], valido para ROC-AUC.")
    else:
        print("[AVISO] Faltan test_<modelo>.csv para algun modelo; no se genera test_ensemble.csv")
    save_json({"method": chosen, "space": a.space, "models": names, "weights": w.tolist(),
               "report": rep.to_dict("records")}, os.path.join(a.out, "weights.json"))


if __name__ == "__main__":
    main()
