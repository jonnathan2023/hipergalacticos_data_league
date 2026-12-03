"""Disciplined 3-seed HistGradientBoostingClassifier pipeline for Data League 2026 - Reto 1.

Produces:
- outputs/oof_histgb.npy          (68,514 Standard OOT Aug predictions)
- outputs/oof_histgb_disjoint.npy (68,514 5-fold Client-Disjoint OOT Aug predictions)
- outputs/test_histgb.npy         (68,248 Sep test predictions, 3-seed bagged)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    DATE_COL,
    OUTPUTS_DIR,
    TARGET_COL,
    clean_base_features,
    get_oot_split,
    load_raw_data,
)
from src.model_lgbm import (  # noqa: E402
    CAT_FEATURES_USED,
    LAG1_FEATURES,
    SELECTED_FEATURES,
    build_lgbm_features,
)

SEEDS = [42, 1024, 2025]


def make_histgb(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=450,
        learning_rate=0.04,
        max_leaf_nodes=23,
        max_depth=5,
        min_samples_leaf=450,
        l2_regularization=50.0,
        max_features=0.55,
        early_stopping=False,
        random_state=seed,
    )


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tr_raw, te_raw, _ = load_raw_data()
    tr, te = clean_base_features(tr_raw, te_raw, cat_mode="ordinal")
    y = tr[TARGET_COL].values
    fechas = tr[DATE_COL].values
    groups = tr["PSEUDO_CLIENT_ID"].values
    val_idx = get_oot_split(tr)["val_idx"]
    y_aug = y[val_idx]

    tr_fe, te_fe = build_lgbm_features(tr, te)
    cols = [c for c in (SELECTED_FEATURES + LAG1_FEATURES) if c not in CAT_FEATURES_USED]

    gkf = GroupKFold(n_splits=5)
    aug_folds = list(gkf.split(val_idx, y_aug, groups[val_idx]))
    jun_jul_mask = (fechas >= "2025-06-30") & (fechas < "2025-08-31")
    jun_aug_mask = fechas >= "2025-06-30"

    X_aug = tr_fe.iloc[val_idx][cols].values
    X_test = te_fe[cols].values

    # 1. 5-fold Client-Disjoint OOT August (3-seed bagged)
    oof_disjoint = np.zeros(len(val_idx), dtype=np.float64)
    for f_i, (tr_f, va_f) in enumerate(aug_folds):
        val_groups = set(groups[val_idx[va_f]])
        tr_mask = jun_jul_mask & (~np.isin(groups, list(val_groups)))
        X_tr_f, y_tr_f = tr_fe.loc[tr_mask, cols].values, y[tr_mask]
        preds = np.zeros(len(va_f), dtype=np.float64)
        for s in SEEDS:
            clf = make_histgb(s)
            clf.fit(X_tr_f, y_tr_f)
            preds += clf.predict_proba(X_aug[va_f])[:, 1] / len(SEEDS)
        oof_disjoint[va_f] = preds
        print(f"  Fold {f_i+1}/5 DisjOOT AUC = {roc_auc_score(y_aug[va_f], preds):.5f}")

    disj_auc = roc_auc_score(y_aug, oof_disjoint)
    print(f"HistGB 3-seed DisjOOT AUC = {disj_auc:.5f} ({time.time()-t0:.1f}s)")

    # 2. Standard OOT August (Jun+Jul -> Aug, 3-seed bagged)
    X_jun_jul, y_jun_jul = tr_fe.loc[jun_jul_mask, cols].values, y[jun_jul_mask]
    oof_std = np.zeros(len(val_idx), dtype=np.float64)
    for s in SEEDS:
        clf = make_histgb(s)
        clf.fit(X_jun_jul, y_jun_jul)
        oof_std += clf.predict_proba(X_aug)[:, 1] / len(SEEDS)
    std_auc = roc_auc_score(y_aug, oof_std)
    print(f"HistGB 3-seed StdOOT AUC  = {std_auc:.5f}")

    # 3. Full Test (Jun+Jul+Aug -> Sep, 3-seed bagged)
    X_jun_aug, y_jun_aug = tr_fe.loc[jun_aug_mask, cols].values, y[jun_aug_mask]
    test_preds = np.zeros(len(te_fe), dtype=np.float64)
    for s in SEEDS:
        clf = make_histgb(s)
        clf.fit(X_jun_aug, y_jun_aug)
        test_preds += clf.predict_proba(X_test)[:, 1] / len(SEEDS)
    print(f"HistGB Test mean={test_preds.mean():.5f}, std={test_preds.std():.5f}")

    np.save(OUTPUTS_DIR / "oof_histgb_disjoint.npy", oof_disjoint)
    np.save(OUTPUTS_DIR / "oof_histgb.npy", oof_std)
    np.save(OUTPUTS_DIR / "test_histgb.npy", test_preds)
    print("Saved outputs/oof_histgb*.npy and outputs/test_histgb.npy")


if __name__ == "__main__":
    main()
