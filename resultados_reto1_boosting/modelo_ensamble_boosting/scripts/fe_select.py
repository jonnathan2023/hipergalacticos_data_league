"""
fe_select.py - Seleccion de variables por GRUPO con validacion temporal.

Criterio de aceptacion de un grupo (p.ej. todas las fe_ratio__*):
  ganancia media de AUC > --min-gain  Y  mejora en al menos la mitad de los folds.
Luego:
  - filtro de estabilidad: PSI(ultimo mes train vs test) > --max-psi -> se descarta (opcional)
  - poda de redundancia: |Spearman| > --max-corr entre nuevas -> se conserva la de mayor AUC
    univariado medido SOLO en meses de entrenamiento.
Rigor: con --holdout-last el ultimo mes NO participa en la seleccion y se reporta aparte
(estimacion honesta del efecto de la seleccion).

    python fe_select.py --config dl_config.json --model auto --holdout-last
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import (feature_columns, get_folds, infer_cat_cols, load_config, load_frame,  # noqa: E402
                   prepare_train, save_json)
from dl_models import available_models, fit_predict  # noqa: E402

FAST = {
    "lightgbm": dict(n_estimators=2000, learning_rate=0.05, num_leaves=31),
    "catboost": dict(iterations=1500, learning_rate=0.08, depth=6),
    "xgboost": dict(n_estimators=2000, learning_rate=0.05, max_depth=6),
    "hgb": dict(max_iter=400, learning_rate=0.08),
}


def psi_num(e, a, bins=10):
    e, a = pd.to_numeric(e, errors="coerce"), pd.to_numeric(a, errors="coerce")
    if e.notna().sum() < 10:
        return 0.0
    qs = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
    if len(qs) < 2:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    pe = pd.cut(e, qs).astype(str).value_counts(normalize=True)
    pa = pd.cut(a, qs).astype(str).value_counts(normalize=True)
    idx = pe.index.union(pa.index)
    pe, pa = pe.reindex(idx, fill_value=0) + 1e-6, pa.reindex(idx, fill_value=0) + 1e-6
    return float(((pa - pe) * np.log(pa / pe)).sum())


def cv_auc(train, feats, cats, folds, y, model, seed=0):
    out = []
    cats = [c for c in cats if c in feats]
    for f in folds:
        tr, va = f["train_idx"], f["val_idx"]
        r = fit_predict(model, FAST[model], train.iloc[tr][feats], y[tr], train.iloc[va][feats], y[va],
                        cats, seed=seed, early_stopping_rounds=100)
        out.append(roc_auc_score(y[va], r["pred_va"]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--features-dir", default="artifacts/features")
    ap.add_argument("--folds", default="artifacts/cv/folds.json")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--min-gain", type=float, default=0.0005)
    ap.add_argument("--max-psi", type=float, default=None, help="p.ej. 0.25 para descartar inestables")
    ap.add_argument("--max-corr", type=float, default=0.98)
    ap.add_argument("--holdout-last", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    av = available_models()
    model = a.model if a.model != "auto" else next(m for m in ("lightgbm", "catboost", "xgboost", "hgb") if av[m])
    print(f"[modelo de seleccion] {model}  (disponibles: {av})")

    train = prepare_train(load_frame(os.path.join(a.features_dir, "train_fe")), cfg)
    try:
        test = load_frame(os.path.join(a.features_dir, "test_fe"))
    except FileNotFoundError:
        test = None
    y = train[cfg["target_col"]].astype(int).values
    folds, src = get_folds(train, cfg, a.folds)
    hold = None
    if a.holdout_last and len(folds) > 1:
        hold, folds = folds[-1], folds[:-1]
    print(f"[folds] {src} | seleccion con {[f['val_period'] for f in folds]}"
          + (f" | holdout={hold['val_period']}" if hold else ""))

    allf = feature_columns(train, cfg)
    if test is not None:
        allf = [c for c in allf if c in test.columns]
    cats = infer_cat_cols(train, allf, cfg)
    for c in cats:
        train[c] = train[c].astype(str)
    base = [c for c in allf if not c.startswith("fe_")]
    new = [c for c in allf if c.startswith("fe_")]
    groups = {}
    for c in new:
        groups.setdefault(c.split("__")[0], []).append(c)

    base_auc = cv_auc(train, base, cats, folds, y, model)
    print(f"\nBase ({len(base)} vars): AUC por fold {np.round(base_auc, 4)} | media {base_auc.mean():.4f}")
    rows, accepted = [], []
    for g, cols in sorted(groups.items()):
        auc = cv_auc(train, base + cols, cats, folds, y, model)
        gain = auc - base_auc
        ok = gain.mean() > a.min_gain and (gain > 0).sum() >= int(np.ceil(len(folds) / 2))
        rows.append({"grupo": g, "n_vars": len(cols), "auc_media": auc.mean(), "ganancia_media": gain.mean(),
                     "ganancia_min": gain.min(), "folds_mejora": int((gain > 0).sum()), "aceptado": ok})
        if ok:
            accepted += cols
    rep = pd.DataFrame(rows).sort_values("ganancia_media", ascending=False)
    print("\nEvaluacion por grupo (vs base):\n" + rep.round(5).to_string(index=False))

    # Estabilidad
    dropped_psi = []
    if a.max_psi is not None and test is not None:
        last = train[train["__prank"] == train["__prank"].max()]
        for c in list(accepted):
            if c not in cats and psi_num(last[c], test[c]) > a.max_psi:
                accepted.remove(c)
                dropped_psi.append(c)
    # Redundancia (AUC univariado solo con meses de entrenamiento de la seleccion)
    sel_rows = np.unique(np.concatenate([f["train_idx"] for f in folds] + [f["val_idx"] for f in folds]))
    dropped_corr = []
    numacc = [c for c in accepted if c not in cats]
    if len(numacc) > 1:
        sub = train.iloc[sel_rows]
        uni = {c: abs(roc_auc_score(y[sel_rows], sub[c].fillna(sub[c].min() - 1)) - .5) for c in numacc}
        corr = sub[numacc].sample(min(len(sub), 100_000), random_state=0).corr("spearman").abs()
        keep = []
        for c in sorted(numacc, key=lambda k: -uni[k]):
            if all(not (corr.loc[c, k] > a.max_corr) for k in keep):
                keep.append(c)
            else:
                dropped_corr.append(c)
        accepted = [c for c in accepted if c in keep or c in cats]

    final = base + accepted
    final_auc = cv_auc(train, final, cats, folds, y, model)
    print(f"\nFinal ({len(final)} vars): AUC {np.round(final_auc, 4)} media {final_auc.mean():.4f} "
          f"(base {base_auc.mean():.4f}) | descartadas PSI={len(dropped_psi)} corr={len(dropped_corr)}")
    hold_res = None
    if hold:
        hb = cv_auc(train, base, cats, [hold], y, model)[0]
        hf = cv_auc(train, final, cats, [hold], y, model)[0]
        hold_res = {"periodo": hold["val_period"], "auc_base": hb, "auc_final": hf, "ganancia": hf - hb}
        print(f"Holdout {hold['val_period']} (no usado para seleccionar): base {hb:.4f} -> final {hf:.4f} "
              f"(ganancia {hf - hb:+.4f})")
    rep.to_csv(os.path.join(a.features_dir, "group_selection.csv"), index=False)
    save_json({"model": model, "selected": final, "base": base, "accepted_new": accepted,
               "dropped_psi": dropped_psi, "dropped_corr": dropped_corr,
               "cv_auc_base": base_auc.tolist(), "cv_auc_final": final_auc.tolist(), "holdout": hold_res},
              os.path.join(a.features_dir, "selected_features.json"))
    print(f"[OK] {a.features_dir}/selected_features.json")


if __name__ == "__main__":
    main()
