"""
temporal_cv.py - Validacion temporal para Data League 2026 (Reto 1).

Funciones reutilizables (importables desde las otras Skills):
    make_temporal_folds(periods_rank, scheme, min_train, gap, max_train)
    describe_folds(...)
Linea de comandos:
    python temporal_cv.py --config dl_config.json --scheme expanding --out artifacts/cv

Que hace la CLI:
 1. Construye folds cronologicos (expanding / sliding / last) sobre los meses de train.
 2. Entrena 2 baselines rapidos y deterministas (Regresion Logistica y
    HistGradientBoosting de scikit-learn) en cada fold y reporta AUC por mes.
 3. Validacion adversarial entre meses consecutivos y entre ultimo mes de train y test
    (si AUC adversarial >> 0.5 hay drift fuerte).
 4. Verifica que ninguna fila de validacion tenga periodo <= max periodo de su train.
 5. Guarda `folds.json` (definicion de folds que deben reutilizar TODAS las demas Skills).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import (feature_columns, folds_to_json, infer_cat_cols, load_config,  # noqa: E402
                   load_train_test, make_temporal_folds, period_rank, save_json)


# ----------------------------------------------------------------------------
def _baselines(num, cat):
    pre_lr = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                                  subsample=200_000, random_state=0)), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="NA"),
                              OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                             encoded_missing_value=-2)), cat),
    ], remainder="drop")
    lr = make_pipeline(pre_lr, LogisticRegression(max_iter=2000, C=0.1))
    pre_hgb = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-2), cat),
    ], remainder="drop")
    cat_mask = [False] * len(num) + [True] * len(cat)
    hgb = make_pipeline(pre_hgb, HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, early_stopping=False, categorical_features=cat_mask if cat else None,
        random_state=0))
    return {"logreg": lr, "hgb": hgb}


def adversarial_auc(a: pd.DataFrame, b: pd.DataFrame, feats, cat, id_col=None, seed=0, max_rows=100_000):
    """AUC de un clasificador que distingue A de B. ~0.5 = sin drift.
    Si el mismo id aparece en A y B (panel), se usa StratifiedGroupKFold por id: de lo contrario
    el modelo memoriza clientes y el AUC sale sesgado (incluso < 0.5).
    La importancia por permutacion se mide en el fold de validacion (fuera de muestra)."""
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    a = a.sample(min(len(a), max_rows), random_state=seed)
    b = b.sample(min(len(b), max_rows), random_state=seed)
    X = pd.concat([a[feats], b[feats]], ignore_index=True)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    num = [c for c in feats if c not in cat]
    model = _baselines(num, cat)["hgb"]
    oof = np.zeros(len(y))
    if id_col and id_col in a and id_col in b:
        groups = np.r_[a[id_col].astype(str).values, b[id_col].astype(str).values]
        splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, groups))
    else:
        splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y))
    for tr, va in splits:
        model.fit(X.iloc[tr], y[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    auc = roc_auc_score(y, oof)
    tr, va = splits[-1]
    model.fit(X.iloc[tr], y[tr])
    sub = va if len(va) <= 20_000 else np.random.RandomState(seed).choice(va, 20_000, replace=False)
    pi = permutation_importance(model, X.iloc[sub], y[sub], scoring="roc_auc", n_repeats=3, random_state=seed)
    top = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False).head(10)
    return auc, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--scheme", default="expanding", choices=["expanding", "sliding", "last"])
    ap.add_argument("--min-train", type=int, default=1)
    ap.add_argument("--gap", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--no-adversarial", action="store_true")
    ap.add_argument("--out", default="artifacts/cv")
    a = ap.parse_args()

    cfg = load_config(a.config)
    os.makedirs(a.out, exist_ok=True)
    train, test = load_train_test(cfg)
    per, tgt = cfg["period_col"], cfg["target_col"]
    train["__prank"] = period_rank(train[per], cfg.get("period_order"))
    rank_to_period = dict(zip(train["__prank"], train[per].astype(str)))
    train = train.sort_values("__prank", kind="stable").reset_index(drop=True)

    folds = make_temporal_folds(train["__prank"].values, a.scheme, a.min_train, a.gap, a.max_train)
    spec = folds_to_json(folds, rank_to_period)
    save_json({"scheme": a.scheme, "gap": a.gap, "min_train": a.min_train, "max_train": a.max_train,
               "folds": spec}, os.path.join(a.out, "folds.json"))

    feats = feature_columns(train, cfg)
    cat = infer_cat_cols(train, feats, cfg)
    for c in cat:
        train[c] = train[c].astype(str)
        if test is not None and c in test:
            test[c] = test[c].astype(str)
    num = [c for c in feats if c not in cat]
    y = train[tgt].astype(int).values

    print("# Validacion temporal\n")
    print(f"Esquema: {a.scheme} | gap={a.gap} | features={len(feats)} (num={len(num)}, cat={len(cat)})\n")
    rows = []
    for f in folds:
        tr, va = f["train_idx"], f["val_idx"]
        for name, model in _baselines(num, cat).items():
            model.fit(train.iloc[tr][feats], y[tr])
            p = model.predict_proba(train.iloc[va][feats])[:, 1]
            rows.append({"fold": f["fold"], "train": "+".join(rank_to_period[r] for r in f["train_ranks"]),
                         "val": rank_to_period[f["val_rank"]], "modelo": name,
                         "n_val": len(va), "tasa_pos_val": y[va].mean(), "auc": roc_auc_score(y[va], p)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "baseline_auc_by_fold.csv"), index=False)
    print(res.round(4).to_string(index=False))
    summ = res.groupby("modelo").auc.agg(["mean", "std", "min", "max"]).round(4)
    print("\nResumen (media, desviacion, peor mes, mejor mes):\n", summ.to_string())

    if not a.no_adversarial:
        print("\n# Validacion adversarial (AUC ~0.5 = distribuciones similares)\n")
        adv = []
        order = sorted(rank_to_period)
        for r0, r1 in zip(order[:-1], order[1:]):
            auc, top = adversarial_auc(train[train.__prank == r0], train[train.__prank == r1], feats, cat, cfg["id_col"])
            adv.append({"comparacion": f"{rank_to_period[r0]} vs {rank_to_period[r1]}", "auc_adv": auc,
                        "top_drift": top.head(5).round(4).to_dict()})
        if test is not None:
            last = train[train.__prank == order[-1]]
            auc, top = adversarial_auc(last, test, [c for c in feats if c in test.columns], cat, cfg["id_col"])
            adv.append({"comparacion": f"{rank_to_period[order[-1]]} vs TEST", "auc_adv": auc,
                        "top_drift": top.head(5).round(4).to_dict()})
        for r in adv:
            print(f"- {r['comparacion']}: AUC adversarial={r['auc_adv']:.4f} | variables que mas separan: {r['top_drift']}")
        save_json(adv, os.path.join(a.out, "adversarial.json"))
    print(f"\n[OK] folds.json y resultados en {a.out}")


if __name__ == "__main__":
    main()
