"""
cb_optimize.py - CatBoost para clasificacion binaria con validacion temporal, Optuna,
early stopping, multi-semilla y SHAP nativo de CatBoost.

    python cb_optimize.py --config dl_config.json --trials 60 --timeout 3600 --seeds 3 --shap

Objetivo de Optuna:  mean(AUC por fold) - lambda_std * std(AUC por fold)
(premia estabilidad entre meses, no solo el promedio).

Salidas (artifacts/catboost/):
  baseline.json, optuna_trials.csv, best_params.json, cv_by_fold.csv,
  shap_importance.csv (+ shap_bar.png si hay matplotlib)
  y en artifacts/preds/: oof_catboost.csv, test_catboost.csv (formato comun)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import get_folds, load_config, load_modeling_data, save_json, save_predictions  # noqa: E402
from dl_models import fit_predict, final_fit_predict, scale_iterations  # noqa: E402

try:
    import catboost  # noqa: F401
except Exception:
    sys.exit("[ERROR] catboost no esta instalado en este entorno. Instalar con `pip install catboost` "
             "(en Claude.ai solo si la red del sandbox lo permite) o ejecutar este script en local/Colab.")


def search_space(trial_or_rng, use_optuna=True):
    if use_optuna:
        t = trial_or_rng
        p = {
            "depth": t.suggest_int("depth", 4, 8),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": t.suggest_float("random_strength", 0.0, 5.0),
            "bagging_temperature": t.suggest_float("bagging_temperature", 0.0, 2.0),
            "rsm": t.suggest_float("rsm", 0.5, 1.0),
            "border_count": t.suggest_categorical("border_count", [128, 254]),
            "one_hot_max_size": t.suggest_categorical("one_hot_max_size", [2, 4, 10]),
            "auto_class_weights": t.suggest_categorical("auto_class_weights", ["None", "SqrtBalanced"]),
        }
    else:
        r = trial_or_rng
        p = {
            "depth": int(r.randint(4, 9)),
            "learning_rate": float(np.exp(r.uniform(np.log(0.02), np.log(0.12)))),
            "l2_leaf_reg": float(np.exp(r.uniform(np.log(1), np.log(30)))),
            "random_strength": float(r.uniform(0, 5)),
            "bagging_temperature": float(r.uniform(0, 2)),
            "rsm": float(r.uniform(0.5, 1.0)),
            "border_count": int(r.choice([128, 254])),
            "one_hot_max_size": int(r.choice([2, 4, 10])),
            "auto_class_weights": str(r.choice(["None", "SqrtBalanced"])),
        }
    if p["auto_class_weights"] == "None":
        p.pop("auto_class_weights")
    return p


def run_cv(train, test, feats, cats, folds, y, params, seed, es, want_test=False, report=None):
    aucs, iters, oof = [], [], np.full(len(train), np.nan)
    for k, f in enumerate(folds):
        tr, va = f["train_idx"], f["val_idx"]
        r = fit_predict("catboost", params, train.iloc[tr][feats], y[tr], train.iloc[va][feats], y[va],
                        cats, seed=seed, early_stopping_rounds=es)
        oof[va] = r["pred_va"]
        aucs.append(roc_auc_score(y[va], r["pred_va"]))
        iters.append(r["best_iter"])
        if report is not None:
            report(k, float(np.mean(aucs)))
    return np.array(aucs), iters, oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--folds", default="artifacts/cv/folds.json")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--timeout", type=int, default=3600, help="segundos maximos para Optuna")
    ap.add_argument("--lambda-std", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=3, help="semillas para OOF/test finales")
    ap.add_argument("--es", type=int, default=200, help="early stopping rounds")
    ap.add_argument("--shap", action="store_true")
    ap.add_argument("--name", default="catboost")
    ap.add_argument("--out", default="artifacts/catboost")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = load_config(a.config)
    train, test, feats, cats = load_modeling_data(cfg)
    y = train[cfg["target_col"]].astype(int).values
    folds, src = get_folds(train, cfg, a.folds)
    print(f"[folds] {src}: " + ", ".join(f"{'+'.join(map(str, f['train_periods']))}->{f['val_period']}" for f in folds))

    # 1) Baseline
    t0 = time.time()
    b_auc, b_it, _ = run_cv(train, test, feats, cats, folds, y, {}, 42, a.es)
    base_score = b_auc.mean() - a.lambda_std * b_auc.std()
    print(f"\nBaseline CatBoost: AUC por fold {np.round(b_auc, 4)} | media {b_auc.mean():.4f} "
          f"| std {b_auc.std():.4f} | iters {b_it} | {time.time() - t0:.0f}s")
    save_json({"auc": b_auc.tolist(), "iters": b_it}, os.path.join(a.out, "baseline.json"))

    # 2) Optuna (o busqueda aleatoria si Optuna no esta disponible)
    trials = []
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            p = search_space(trial, True)

            def rep(k, v):
                trial.report(v, k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            auc, it, _ = run_cv(train, test, feats, cats, folds, y, p, 42, a.es, report=rep)
            trial.set_user_attr("aucs", auc.tolist())
            trial.set_user_attr("iters", it)
            return auc.mean() - a.lambda_std * auc.std()

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0))
        study.enqueue_trial({"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 5.0, "random_strength": 1.0,
                             "bagging_temperature": 0.5, "rsm": 1.0, "border_count": 254,
                             "one_hot_max_size": 2, "auto_class_weights": "None"})
        study.optimize(objective, n_trials=a.trials, timeout=a.timeout, gc_after_trial=True)
        for t in study.trials:
            trials.append({"n": t.number, "estado": str(t.state).split(".")[-1], "score": t.value,
                           **t.params, "aucs": t.user_attrs.get("aucs")})
        best = search_space(optuna.trial.FixedTrial(study.best_params), True)
        best_score = study.best_value
        motor = "optuna-TPE"
    except ImportError:
        rng = np.random.RandomState(42)
        best, best_score, t_start = {}, base_score, time.time()
        for n in range(a.trials):
            if time.time() - t_start > a.timeout:
                break
            p = search_space(rng, False)
            auc, it, _ = run_cv(train, test, feats, cats, folds, y, p, 42, a.es)
            sc = auc.mean() - a.lambda_std * auc.std()
            trials.append({"n": n, "estado": "COMPLETE", "score": sc, **p, "aucs": auc.tolist()})
            if sc > best_score:
                best, best_score = p, sc
        motor = "busqueda aleatoria (optuna no instalado)"
    pd.DataFrame(trials).to_csv(os.path.join(a.out, "optuna_trials.csv"), index=False)
    if best_score <= base_score:
        print(f"\n[{motor}] Ningun trial supero al baseline ({base_score:.4f}); se mantienen parametros por defecto.")
        best = {}
    else:
        print(f"\n[{motor}] mejor score {best_score:.4f} vs baseline {base_score:.4f}\nParametros: {best}")
    save_json({"params": best, "score": best_score, "baseline_score": base_score, "lambda_std": a.lambda_std,
               "motor": motor}, os.path.join(a.out, "best_params.json"))

    # 3) Multi-semilla: OOF y test finales
    oof_sum, aucs_all, iters_all = np.zeros(len(train)), [], []
    for s in range(a.seeds):
        auc, it, oof = run_cv(train, test, feats, cats, folds, y, best, 1000 + s, a.es)
        oof_sum += np.nan_to_num(oof)
        aucs_all.append(auc)
        iters_all += it
    oof = oof_sum / a.seeds
    va_idx = np.concatenate([f["val_idx"] for f in folds])
    rows = []
    for k, f in enumerate(folds):
        rows.append({"val": f["val_period"], "auc_ensemble_semillas": roc_auc_score(y[f["val_idx"]], oof[f["val_idx"]]),
                     "auc_semilla_media": float(np.mean([au[k] for au in aucs_all])),
                     "auc_semilla_std": float(np.std([au[k] for au in aucs_all]))})
    cvdf = pd.DataFrame(rows)
    cvdf.to_csv(os.path.join(a.out, "cv_by_fold.csv"), index=False)
    print("\nCV final por mes:\n" + cvdf.round(4).to_string(index=False))
    print(f"AUC medio: {cvdf.auc_ensemble_semillas.mean():.4f} | std: {cvdf.auc_ensemble_semillas.std(ddof=0):.4f}")

    n_iter = scale_iterations(iters_all, len(train), len(folds[-1]["train_idx"]))
    print(f"Iteraciones modelo final: {n_iter} (mediana best_iter={int(np.median(iters_all))})")
    idc, per, tgt = cfg["id_col"], cfg["period_col"], cfg["target_col"]
    oof_df = pd.DataFrame({idc: train[idc].values[va_idx], per: train[per].values[va_idx],
                           tgt: y[va_idx], "pred": oof[va_idx]})
    test_df, model = None, None
    if test is not None:
        preds = []
        for s in range(a.seeds):
            p, model = final_fit_predict("catboost", best, train[feats], y, test[feats], cats, n_iter, seed=2000 + s)
            preds.append(p)
        test_df = pd.DataFrame({idc: test[idc].values, per: test[per].values if per in test else None,
                                "pred": np.mean(preds, axis=0)})
    save_predictions(a.name, oof_df, test_df)
    print(f"[OK] artifacts/preds/oof_{a.name}.csv y test_{a.name}.csv")

    # 4) SHAP (nativo de CatBoost, sin dependencia de `shap`)
    if a.shap:
        from catboost import Pool
        f = folds[-1]
        r = fit_predict("catboost", best, train.iloc[f["train_idx"]][feats], y[f["train_idx"]],
                        train.iloc[f["val_idx"]][feats], y[f["val_idx"]], cats, seed=7, early_stopping_rounds=a.es)
        Xs = train.iloc[f["val_idx"]][feats].sample(min(len(f["val_idx"]), 20000), random_state=0)
        for c in cats:
            Xs[c] = Xs[c].astype(str)
        sv = r["model"].get_feature_importance(Pool(Xs, cat_features=cats), type="ShapValues")[:, :-1]
        imp = pd.DataFrame({"variable": feats, "mean_abs_shap": np.abs(sv).mean(0),
                            "mean_shap": sv.mean(0),
                            "corr_valor_shap": [pd.Series(pd.to_numeric(Xs[c], errors="coerce").values).corr(pd.Series(sv[:, i]), method="spearman")
                                                if c not in cats else np.nan for i, c in enumerate(feats)]})
        imp = imp.sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(os.path.join(a.out, "shap_importance.csv"), index=False)
        print("\nTop 20 SHAP (mes de validacion " + str(f["val_period"]) + "):\n" + imp.head(20).round(5).to_string(index=False))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            top = imp.head(25)[::-1]
            plt.figure(figsize=(8, 9))
            plt.barh(top.variable, top.mean_abs_shap, color="#3b6ea5")
            plt.xlabel("media |SHAP| (log-odds)")
            plt.title("Importancia SHAP - CatBoost")
            plt.tight_layout()
            plt.savefig(os.path.join(a.out, "shap_bar.png"), dpi=130)
        except Exception as e:  # pragma: no cover
            print(f"(sin grafico: {e})")


if __name__ == "__main__":
    main()
