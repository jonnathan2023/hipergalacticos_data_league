"""
dl_models.py - Fabrica de modelos de boosting con importacion perezosa.

Si una libreria (catboost, lightgbm, xgboost) no esta instalada en el entorno, la funcion
`available_models()` lo reporta y el resto del flujo sigue con las disponibles.
HistGradientBoosting (scikit-learn) siempre esta disponible como referencia.

Interfaz comun:
    fit_predict(name, params, Xtr, ytr, Xva, yva, cat_cols, seed, early_stopping_rounds)
      -> (pred_va, best_iteration, model)
    predict(name, model, X, cat_cols) -> prob clase 1
"""
from __future__ import annotations

import importlib
import numpy as np
import pandas as pd


def available_models():
    out = {"hgb": True}
    for name, mod in (("catboost", "catboost"), ("lightgbm", "lightgbm"), ("xgboost", "xgboost")):
        try:
            importlib.import_module(mod)
            out[name] = True
        except Exception:
            out[name] = False
    return out


DEFAULTS = {
    "catboost": dict(iterations=3000, learning_rate=0.05, depth=6, l2_leaf_reg=5, random_strength=1,
                     bagging_temperature=0.5, border_count=254, eval_metric="AUC", loss_function="Logloss",
                     od_type="Iter", allow_writing_files=False, verbose=0, thread_count=-1),
    "lightgbm": dict(n_estimators=5000, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=0.0, metric="auc",
                     max_bin=255, objective="binary", verbose=-1, n_jobs=-1),
    "xgboost": dict(n_estimators=5000, learning_rate=0.03, max_depth=6, min_child_weight=10, subsample=0.8,
                    colsample_bytree=0.7, reg_lambda=5.0, tree_method="hist", eval_metric="auc",
                    enable_categorical=True, max_cat_to_onehot=1, n_jobs=-1),
    "hgb": dict(learning_rate=0.05, max_iter=2000, max_leaf_nodes=31, min_samples_leaf=100,
                l2_regularization=1.0, early_stopping=True, validation_fraction=None, n_iter_no_change=100,
                scoring="roc_auc"),
}


def _to_cat(X: pd.DataFrame, cat_cols, categories=None):
    X = X.copy()
    for c in cat_cols:
        if categories is not None:
            X[c] = pd.Categorical(X[c].astype(str), categories=categories[c])
        else:
            X[c] = X[c].astype(str).astype("category")
    return X


def _hgb_prep(X, cat_cols, cats=None, max_card=250):
    """HGB admite hasta ~255 categorias por variable: las de mayor cardinalidad pasan a codigo
    ordinal numerico (aprendido en train)."""
    X = _to_cat(X, cat_cols, cats)
    if cats is None:
        cats = {c: X[c].cat.categories for c in cat_cols}
    for c in cat_cols:
        if len(cats[c]) > max_card:
            X[c] = X[c].cat.codes.astype(float).replace(-1, np.nan)
    return X, cats


def fit_predict(name, params, Xtr, ytr, Xva, yva, cat_cols, seed=42, early_stopping_rounds=200,
                Xte=None):
    """Entrena con early stopping sobre (Xva, yva). Devuelve dict con pred_va, pred_te,
    best_iter y modelo. IMPORTANTE: el conjunto de early stopping es el mes de validacion
    del fold; para el modelo final se usa un numero fijo de iteraciones (ver final_fit)."""
    p = {**DEFAULTS[name], **(params or {})}
    if name == "catboost":
        from catboost import CatBoostClassifier, Pool
        p["random_seed"] = seed
        p["od_wait"] = early_stopping_rounds
        Xtr_, Xva_ = Xtr.copy(), Xva.copy()
        for c in cat_cols:
            Xtr_[c], Xva_[c] = Xtr_[c].astype(str), Xva_[c].astype(str)
        m = CatBoostClassifier(**p)
        m.fit(Pool(Xtr_, ytr, cat_features=cat_cols), eval_set=Pool(Xva_, yva, cat_features=cat_cols),
              use_best_model=True)
        best = int(m.get_best_iteration()) + 1
        pred = m.predict_proba(Xva_)[:, 1]
        pte = None
        if Xte is not None:
            Xte_ = Xte.copy()
            for c in cat_cols:
                Xte_[c] = Xte_[c].astype(str)
            pte = m.predict_proba(Xte_)[:, 1]
        return {"pred_va": pred, "pred_te": pte, "best_iter": best, "model": m}
    if name == "lightgbm":
        import lightgbm as lgb
        p["random_state"] = seed
        Xtr_ = _to_cat(Xtr, cat_cols)
        cats = {c: Xtr_[c].cat.categories for c in cat_cols}
        Xva_ = _to_cat(Xva, cat_cols, cats)
        m = lgb.LGBMClassifier(**p)
        m.fit(Xtr_, ytr, eval_set=[(Xva_, yva)], eval_metric="auc",
              callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        best = int(m.best_iteration_ or p["n_estimators"])
        pte = m.predict_proba(_to_cat(Xte, cat_cols, cats), num_iteration=best)[:, 1] if Xte is not None else None
        return {"pred_va": m.predict_proba(Xva_, num_iteration=best)[:, 1], "pred_te": pte,
                "best_iter": best, "model": m, "cats": cats}
    if name == "xgboost":
        import xgboost as xgb
        p["random_state"] = seed
        p["early_stopping_rounds"] = early_stopping_rounds
        Xtr_ = _to_cat(Xtr, cat_cols)
        cats = {c: Xtr_[c].cat.categories for c in cat_cols}
        Xva_ = _to_cat(Xva, cat_cols, cats)
        m = xgb.XGBClassifier(**p)
        m.fit(Xtr_, ytr, eval_set=[(Xva_, yva)], verbose=False)
        best = int(m.best_iteration) + 1
        rng = (0, best)
        pte = m.predict_proba(_to_cat(Xte, cat_cols, cats), iteration_range=rng)[:, 1] if Xte is not None else None
        return {"pred_va": m.predict_proba(Xva_, iteration_range=rng)[:, 1], "pred_te": pte,
                "best_iter": best, "model": m, "cats": cats}
    if name == "hgb":
        # HGB no acepta eval_set externo: se entrena con n iteraciones fijas y se evalua la curva
        # en validacion con staged_predict_proba para elegir best_iter (equivalente a early stopping).
        from sklearn.ensemble import HistGradientBoostingClassifier
        q = {**p, "early_stopping": False, "random_state": seed}
        q.pop("validation_fraction", None); q.pop("n_iter_no_change", None); q.pop("scoring", None)
        keep = [c for c in Xtr.columns if Xtr[c].notna().any()]  # HGB falla con columnas 100% nulas
        cat_cols = [c for c in cat_cols if c in keep]
        Xtr, Xva = Xtr[keep], Xva[keep]
        Xte = Xte[keep] if Xte is not None else None
        Xtr_, cats = _hgb_prep(Xtr, cat_cols)
        Xva_, _ = _hgb_prep(Xva, cat_cols, cats)
        m = HistGradientBoostingClassifier(categorical_features="from_dtype", **q)
        m.fit(Xtr_, ytr)
        from sklearn.metrics import roc_auc_score
        best, best_auc, best_pred, step = q["max_iter"], -1, None, 0
        for step, pr in enumerate(m.staged_predict_proba(Xva_), start=1):
            if step % 25 == 0 or step == m.n_iter_:
                auc = roc_auc_score(yva, pr[:, 1])
                if auc > best_auc:
                    best, best_auc, best_pred = step, auc, pr[:, 1]
                elif step - best >= early_stopping_rounds:
                    break
        pte = None
        if Xte is not None:
            Xte_, _ = _hgb_prep(Xte, cat_cols, cats)
            for s, pr in enumerate(m.staged_predict_proba(Xte_), start=1):
                if s == best:
                    pte = pr[:, 1]
                    break
        return {"pred_va": best_pred, "pred_te": pte, "best_iter": best, "model": m, "cats": cats}
    raise ValueError(name)


def final_fit_predict(name, params, X, y, Xte, cat_cols, n_iter, seed=42):
    """Reentrena con TODOS los meses de train y un numero FIJO de iteraciones (sin mirar test)."""
    p = {**DEFAULTS[name], **(params or {})}
    if name == "catboost":
        from catboost import CatBoostClassifier, Pool
        p.update(iterations=n_iter, random_seed=seed)
        p.pop("od_type", None); p.pop("od_wait", None)
        X_, T_ = X.copy(), Xte.copy()
        for c in cat_cols:
            X_[c], T_[c] = X_[c].astype(str), T_[c].astype(str)
        m = CatBoostClassifier(**p).fit(Pool(X_, y, cat_features=cat_cols))
        return m.predict_proba(T_)[:, 1], m
    if name == "lightgbm":
        import lightgbm as lgb
        p.update(n_estimators=n_iter, random_state=seed)
        X_ = _to_cat(X, cat_cols)
        cats = {c: X_[c].cat.categories for c in cat_cols}
        m = lgb.LGBMClassifier(**p).fit(X_, y)
        return m.predict_proba(_to_cat(Xte, cat_cols, cats))[:, 1], m
    if name == "xgboost":
        import xgboost as xgb
        p.update(n_estimators=n_iter, random_state=seed)
        X_ = _to_cat(X, cat_cols)
        cats = {c: X_[c].cat.categories for c in cat_cols}
        m = xgb.XGBClassifier(**p).fit(X_, y, verbose=False)
        return m.predict_proba(_to_cat(Xte, cat_cols, cats))[:, 1], m
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        q = {**p, "early_stopping": False, "random_state": seed, "max_iter": n_iter}
        q.pop("validation_fraction", None); q.pop("n_iter_no_change", None); q.pop("scoring", None)
        keep = [c for c in X.columns if X[c].notna().any()]
        cat_cols = [c for c in cat_cols if c in keep]
        X, Xte = X[keep], Xte[keep]
        X_, cats = _hgb_prep(X, cat_cols)
        m = HistGradientBoostingClassifier(categorical_features="from_dtype", **q).fit(X_, y)
        return m.predict_proba(_hgb_prep(Xte, cat_cols, cats)[0])[:, 1], m
    raise ValueError(name)


def scale_iterations(best_iters, n_rows_full, n_rows_last_fold_train):
    """Iteraciones para el modelo final: mediana de best_iter de los folds, escalada de forma
    conservadora por el aumento de datos (sqrt), con tope de +30%."""
    med = float(np.median(best_iters))
    factor = min(1.3, max(1.0, np.sqrt(n_rows_full / max(n_rows_last_fold_train, 1))))
    return int(round(med * factor))
