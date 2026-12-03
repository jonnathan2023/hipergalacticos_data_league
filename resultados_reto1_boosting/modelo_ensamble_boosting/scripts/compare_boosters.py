"""
compare_boosters.py - LightGBM vs XGBoost vs CatBoost vs HistGradientBoosting con los MISMOS
folds temporales, mismas variables y misma regla de iteraciones finales.

    python compare_boosters.py --config dl_config.json --models auto --seeds 2
    python compare_boosters.py --config dl_config.json --models lightgbm xgboost --tune 40 --timeout 1800
    python compare_boosters.py --models catboost --params catboost=artifacts/catboost/best_params.json

Salidas:
  artifacts/boosting/comparison.csv  (AUC por mes, media, std, peor mes, tiempo, iteraciones)
  artifacts/boosting/oof_corr.csv    (correlacion de rangos entre OOF -> diversidad para ensamble)
  artifacts/boosting/<modelo>_params.json
  artifacts/preds/oof_<modelo>.csv, test_<modelo>.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import get_folds, load_config, load_modeling_data, save_json, save_predictions  # noqa: E402
from dl_models import available_models, final_fit_predict, fit_predict, scale_iterations  # noqa: E402


def space(name, t):
    """Espacios de busqueda razonables para datos tabulares de credito (decenas de miles a
    millones de filas). `t` es un trial de Optuna o un RandomState."""
    opt = hasattr(t, "suggest_float")
    f = (lambda n, lo, hi, log=False: t.suggest_float(n, lo, hi, log=log)) if opt else \
        (lambda n, lo, hi, log=False: float(np.exp(t.uniform(np.log(lo), np.log(hi)))) if log else float(t.uniform(lo, hi)))
    i = (lambda n, lo, hi: t.suggest_int(n, lo, hi)) if opt else (lambda n, lo, hi: int(t.randint(lo, hi + 1)))
    if name == "lightgbm":
        return {"learning_rate": f("learning_rate", 0.01, 0.1, True), "num_leaves": i("num_leaves", 15, 127),
                "min_child_samples": i("min_child_samples", 20, 500), "colsample_bytree": f("colsample_bytree", 0.4, 1.0),
                "subsample": f("subsample", 0.6, 1.0), "reg_lambda": f("reg_lambda", 0.1, 50, True),
                "reg_alpha": f("reg_alpha", 1e-3, 10, True), "min_split_gain": f("min_split_gain", 0.0, 1.0),
                "max_depth": i("max_depth", 4, 12)}
    if name == "xgboost":
        return {"learning_rate": f("learning_rate", 0.01, 0.1, True), "max_depth": i("max_depth", 3, 9),
                "min_child_weight": f("min_child_weight", 1, 100, True), "colsample_bytree": f("colsample_bytree", 0.4, 1.0),
                "subsample": f("subsample", 0.6, 1.0), "reg_lambda": f("reg_lambda", 0.1, 50, True),
                "reg_alpha": f("reg_alpha", 1e-3, 10, True), "gamma": f("gamma", 0.0, 5.0)}
    if name == "catboost":
        return {"learning_rate": f("learning_rate", 0.02, 0.12, True), "depth": i("depth", 4, 8),
                "l2_leaf_reg": f("l2_leaf_reg", 1, 30, True), "random_strength": f("random_strength", 0, 5),
                "bagging_temperature": f("bagging_temperature", 0, 2)}
    return {"learning_rate": f("learning_rate", 0.02, 0.15, True), "max_leaf_nodes": i("max_leaf_nodes", 15, 127),
            "min_samples_leaf": i("min_samples_leaf", 20, 500), "l2_regularization": f("l2_regularization", 0.01, 20, True)}


def cv(name, params, train, feats, cats, folds, y, seed, es):
    aucs, iters, oof = [], [], np.full(len(train), np.nan)
    for f in folds:
        tr, va = f["train_idx"], f["val_idx"]
        r = fit_predict(name, params, train.iloc[tr][feats], y[tr], train.iloc[va][feats], y[va], cats,
                        seed=seed, early_stopping_rounds=es)
        oof[va] = r["pred_va"]
        aucs.append(roc_auc_score(y[va], r["pred_va"]))
        iters.append(r["best_iter"])
    return np.array(aucs), iters, oof


def tune(name, train, feats, cats, folds, y, n, timeout, lam, es):
    if n <= 0:
        return {}, None
    best, best_s = {}, None
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def obj(t):
            auc, _, _ = cv(name, space(name, t), train, feats, cats, folds, y, 42, es)
            return auc.mean() - lam * auc.std()
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, multivariate=True))
        st.optimize(obj, n_trials=n, timeout=timeout)
        best, best_s = space(name, optuna.trial.FixedTrial(st.best_params)), st.best_value
    except ImportError:
        rng, t0 = np.random.RandomState(42), time.time()
        for _ in range(n):
            if time.time() - t0 > timeout:
                break
            p = space(name, rng)
            auc, _, _ = cv(name, p, train, feats, cats, folds, y, 42, es)
            s = auc.mean() - lam * auc.std()
            if best_s is None or s > best_s:
                best, best_s = p, s
    return best, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--folds", default="artifacts/cv/folds.json")
    ap.add_argument("--models", nargs="+", default=["auto"])
    ap.add_argument("--params", nargs="*", default=[], help="modelo=ruta.json con {'params': {...}}")
    ap.add_argument("--tune", type=int, default=0, help="trials de Optuna por modelo (0 = sin tuning)")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--lambda-std", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--es", type=int, default=200)
    ap.add_argument("--tag", default=None, help="sufijo para guardar variantes, p.ej. lightgbm_dart")
    ap.add_argument("--out", default="artifacts/boosting")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    av = available_models()
    models = [m for m in ("lightgbm", "xgboost", "catboost", "hgb") if av[m]] if a.models == ["auto"] else a.models
    missing = [m for m in models if not av.get(m)]
    if missing:
        print(f"[AVISO] No instalados, se omiten: {missing}")
        models = [m for m in models if av.get(m)]
    fixed = {}
    for kv in a.params:
        k, path = kv.split("=", 1)
        with open(path, encoding="utf-8") as fh:
            fixed[k] = json.load(fh).get("params", {})

    cfg = load_config(a.config)
    train, test, feats, cats = load_modeling_data(cfg)
    y = train[cfg["target_col"]].astype(int).values
    folds, src = get_folds(train, cfg, a.folds)
    print(f"[folds] {src} -> validacion en {[f['val_period'] for f in folds]}\n[modelos] {models}")
    idc, per, tgt = cfg["id_col"], cfg["period_col"], cfg["target_col"]
    va_idx = np.concatenate([f["val_idx"] for f in folds])

    rows, oofs = [], {}
    for m in models:
        t0 = time.time()
        params = fixed.get(m, {})
        if not params and a.tune:
            params, sc = tune(m, train, feats, cats, folds, y, a.tune, a.timeout, a.lambda_std, a.es)
            print(f"  [{m}] tuning -> score {sc}")
        mname = f"{m}_{a.tag}" if a.tag else m
        save_json({"params": params}, os.path.join(a.out, f"{mname}_params.json"))
        oof_acc, its, aucs_seed = np.zeros(len(train)), [], []
        for s in range(a.seeds):
            auc, it, oof = cv(m, params, train, feats, cats, folds, y, 100 + s, a.es)
            oof_acc += np.nan_to_num(oof)
            its += it
            aucs_seed.append(auc)
        oof = oof_acc / a.seeds
        per_fold = [roc_auc_score(y[f["val_idx"]], oof[f["val_idx"]]) for f in folds]
        n_iter = scale_iterations(its, len(train), len(folds[-1]["train_idx"]))
        test_df = None
        if test is not None:
            preds = [final_fit_predict(m, params, train[feats], y, test[feats], cats, n_iter, seed=500 + s)[0]
                     for s in range(a.seeds)]
            test_df = pd.DataFrame({idc: test[idc].values, per: test[per].values if per in test else None,
                                    "pred": np.mean(preds, 0)})
        save_predictions(mname, pd.DataFrame({idc: train[idc].values[va_idx], per: train[per].values[va_idx],
                                          tgt: y[va_idx], "pred": oof[va_idx]}), test_df)
        oofs[mname] = oof[va_idx]
        row = {"modelo": mname, **{f"auc_{f['val_period']}": v for f, v in zip(folds, per_fold)},
               "auc_media": np.mean(per_fold), "auc_std": np.std(per_fold), "auc_peor_mes": np.min(per_fold),
               "std_entre_semillas": float(np.mean(np.std(aucs_seed, 0))) if a.seeds > 1 else np.nan,
               "iter_final": n_iter, "seg": round(time.time() - t0, 1)}
        rows.append(row)
        print(f"  [{mname}] AUC por mes {np.round(per_fold, 4)} | media {row['auc_media']:.4f} | std {row['auc_std']:.4f} "
              f"| {row['seg']}s")

    comp = pd.DataFrame(rows)
    comp["score_estable"] = comp.auc_media - a.lambda_std * comp.auc_std
    comp = comp.sort_values("score_estable", ascending=False)
    comp.to_csv(os.path.join(a.out, f"comparison{'_' + a.tag if a.tag else ''}.csv"), index=False)
    print("\n# Comparacion (ordenado por media - lambda*std)\n" + comp.round(4).to_string(index=False))
    if len(oofs) > 1:
        corr = pd.DataFrame(oofs).rank().corr()
        corr.to_csv(os.path.join(a.out, "oof_corr.csv"))
        print("\n# Correlacion de rangos entre OOF (menor = mas diversidad para ensamblar)\n" + corr.round(4).to_string())
    print("\nSiguiente paso: roc-auc-analysis (significancia con DeLong/bootstrap) y ensemble-optimization.")


if __name__ == "__main__":
    main()
