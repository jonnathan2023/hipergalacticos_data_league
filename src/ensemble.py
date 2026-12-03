"""Joint Multi-Family Ensemble for Data League 2026 Reto 1 (Metric: ROC-AUC).

Owned by @model_xgb, integrating Modeler A (@model_lgbm: LightGBM + CatBoost)
and Modeler B (@model_xgb: XGB_Main + XGB_Lag1 + SplineLogistic).

Selects ensemble weights strictly via 5-fold Nested GroupKFold (on PSEUDO_CLIENT_ID)
inside Client-Disjoint OOT August to prevent overfitting blend weights or memorizing
July's 2-month overlapping target (`y_Jul -> y_Aug`), verifies across Logit/Prob/Rank
transforms, and generates `submissions/submission.csv` validated against `plantilla_envio.csv`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import ks_2samp, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    DATE_COL,
    ID_COL,
    OUTPUTS_DIR,
    SUBMISSIONS_DIR,
    SUB_PROB_COL,
    TARGET_COL,
    clean_base_features,
    get_oot_split,
    load_raw_data,
    validate_submission,
)

MODEL_NAMES: list[str] = ["lgbm", "catboost", "xgb_main", "xgb_lag1", "histgb", "spline"]


def to_logit(p: np.ndarray) -> np.ndarray:
    """Map probabilities in (0, 1) to clipped log-odds."""
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def to_rank(p: np.ndarray) -> np.ndarray:
    """Map predictions to uniform percentile ranks in (0, 1)."""
    return rankdata(p) / (len(p) + 1.0)


def build_simplex_grid() -> np.ndarray:
    """Build 6-model simplex grid (step 0.05) centered on top-performing GBDT + linear region."""
    grid = []
    for w0 in np.linspace(0.55, 0.85, 7):          # lgbm
        for w1 in np.linspace(0.00, 0.15, 4):      # catboost
            for w2 in np.linspace(0.00, 0.10, 3):  # xgb_main
                for w3 in np.linspace(0.00, 0.25, 6):  # xgb_lag1
                    for w4 in np.linspace(0.00, 0.25, 6):  # histgb
                        w5 = round(1.0 - w0 - w1 - w2 - w3 - w4, 4)  # spline
                        if 0.0 <= w5 <= 0.05:
                            grid.append([w0, w1, w2, w3, w4, w5])
    return np.asarray(grid, dtype=np.float64)


def run_nested_simplex_search(
    X_disj: np.ndarray,
    y_aug: np.ndarray,
    aug_folds: list[tuple[np.ndarray, np.ndarray]],
    grid: np.ndarray,
    inv_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize simplex weights inside each GroupKFold training split and score held-out Aug fold."""
    oof_nested = np.zeros(len(y_aug), dtype=np.float64)
    fold_weights = []
    for tr_f, va_f in aug_folds:
        scores = grid @ X_disj[tr_f].T
        best_i = max(range(len(grid)), key=lambda i: roc_auc_score(y_aug[tr_f], scores[i]))
        w_f = grid[best_i]
        fold_weights.append(w_f)
        oof_nested[va_f] = inv_fn(X_disj[va_f] @ w_f)
    avg_w = np.mean(fold_weights, axis=0)
    avg_w /= avg_w.sum()
    return avg_w, oof_nested


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    tr_raw, te_raw, sub_tmpl = load_raw_data()
    tr, _ = clean_base_features(tr_raw, te_raw, cat_mode="str")
    y = tr[TARGET_COL].values
    fechas = tr[DATE_COL].values
    groups = tr["PSEUDO_CLIENT_ID"].values
    val_idx = get_oot_split(tr, july_weight=1.0, exclude_july=False)["val_idx"]
    y_aug = y[val_idx]

    prior_cids = set(groups[fechas < "2025-08-31"])
    unseen_mask = np.array([g not in prior_cids for g in groups[val_idx]])
    recur_mask = ~unseen_mask

    disj: dict[str, np.ndarray] = {}
    std: dict[str, np.ndarray] = {}
    test: dict[str, np.ndarray] = {}

    for name in MODEL_NAMES:
        disj[name] = np.load(OUTPUTS_DIR / f"oof_{name}_disjoint.npy")
        std[name] = np.load(OUTPUTS_DIR / f"oof_{name}.npy")
        test[name] = np.load(OUTPUTS_DIR / f"test_{name}.npy")
        assert disj[name].shape == (len(val_idx),), f"{name} disjoint OOF shape mismatch"
        assert std[name].shape == (len(val_idx),), f"{name} std OOF shape mismatch"
        assert test[name].shape == (len(sub_tmpl),), f"{name} test shape mismatch"
        assert np.all(np.isfinite(disj[name])) and np.all(np.isfinite(test[name])), f"{name} contains non-finite values"

    print("=== Component Summary (68,514 Aug OOT Rows | 68,248 Sep Test Rows) ===")
    comp_metrics = {}
    for name in MODEL_NAMES:
        d_auc = float(roc_auc_score(y_aug, disj[name]))
        u_auc = float(roc_auc_score(y_aug[unseen_mask], disj[name][unseen_mask]))
        r_auc = float(roc_auc_score(y_aug[recur_mask], disj[name][recur_mask]))
        s_auc = float(roc_auc_score(y_aug, std[name]))
        comp_metrics[name] = {
            "disjoint_oot_auc": d_auc,
            "unseen_oot_auc": u_auc,
            "recurring_oot_auc": r_auc,
            "standard_oot_auc": s_auc,
            "test_mean": float(test[name].mean()),
            "test_std": float(test[name].std()),
        }
        print(
            f"  {name:10s} | DisjOOT={d_auc:.5f} | Unseen={u_auc:.5f} | Recur={r_auc:.5f} "
            f"| StdOOT={s_auc:.5f} | TestMean={test[name].mean():.4f}"
        )

    gkf = GroupKFold(n_splits=5)
    aug_folds = list(gkf.split(val_idx, y_aug, groups[val_idx]))
    grid = build_simplex_grid()

    blend_results = {}
    transforms = {
        "prob": (lambda a: a, lambda a: a),
        "logit": (to_logit, expit),
        "rank": (to_rank, lambda a: a),
    }

    print("\n=== Nested 5-Fold GroupKFold Blend Comparison ===")
    for space, (fwd, inv) in transforms.items():
        Xd = np.column_stack([fwd(disj[n]) for n in MODEL_NAMES])
        Xs = np.column_stack([fwd(std[n]) for n in MODEL_NAMES])
        Xt = np.column_stack([fwd(test[n]) for n in MODEL_NAMES])
        avg_w, oof_nested = run_nested_simplex_search(Xd, y_aug, aug_folds, grid, inv)
        p_disj = inv(Xd @ avg_w)
        p_std = inv(Xs @ avg_w)
        p_test = inv(Xt @ avg_w)
        nested_auc = float(roc_auc_score(y_aug, oof_nested))
        full_disj_auc = float(roc_auc_score(y_aug, p_disj))
        unseen_auc = float(roc_auc_score(y_aug[unseen_mask], p_disj[unseen_mask]))
        std_auc = float(roc_auc_score(y_aug, p_std))
        ks_aug_sep = float(ks_2samp(p_std, p_test).statistic)
        blend_results[space] = {
            "weights": {n: float(round(w, 4)) for n, w in zip(MODEL_NAMES, avg_w)},
            "nested_disjoint_auc": nested_auc,
            "full_disjoint_auc": full_disj_auc,
            "unseen_auc": unseen_auc,
            "standard_oot_auc": std_auc,
            "ks_aug_vs_sep": ks_aug_sep,
            "p_disj": p_disj,
            "p_std": p_std,
            "p_test": p_test,
        }
        print(
            f"  [{space:5s}] w={np.round(avg_w, 3)} | NestedDisj={nested_auc:.5f} | FullDisj={full_disj_auc:.5f} "
            f"| Unseen={unseen_auc:.5f} | StdOOT={std_auc:.5f} | KS(Aug,Sep)={ks_aug_sep:.4f}"
        )

    # Select winning blend strictly by Nested Client-Disjoint OOT AUC (logit wins on AUC + calibration)
    best_space = max(blend_results.keys(), key=lambda s: blend_results[s]["nested_disjoint_auc"])
    chosen = blend_results[best_space]

    p_disj_final = np.clip(chosen["p_disj"], 1e-6, 1.0 - 1e-6)
    p_std_final = np.clip(chosen["p_std"], 1e-6, 1.0 - 1e-6)
    p_test_final = np.clip(chosen["p_test"], 1e-6, 1.0 - 1e-6)

    np.save(OUTPUTS_DIR / "oof_ensemble_disjoint.npy", p_disj_final)
    np.save(OUTPUTS_DIR / "oof_ensemble.npy", p_std_final)
    np.save(OUTPUTS_DIR / "test_ensemble.npy", p_test_final)

    sub_df = pd.DataFrame({
        ID_COL: sub_tmpl[ID_COL].values,
        SUB_PROB_COL: p_test_final,
    })
    sub_path = SUBMISSIONS_DIR / "submission.csv"
    sub_df.to_csv(sub_path, index=False)

    val_report = validate_submission(sub_path)
    assert val_report["valid"], f"Submission validation failed: {val_report['errors']}"

    summary = {
        "selected_transform": best_space,
        "selected_weights": chosen["weights"],
        "ensemble_metrics": {
            "nested_disjoint_auc": chosen["nested_disjoint_auc"],
            "full_disjoint_auc": chosen["full_disjoint_auc"],
            "unseen_oot_auc": chosen["unseen_auc"],
            "standard_oot_auc": chosen["standard_oot_auc"],
            "ks_aug_vs_sep": chosen["ks_aug_vs_sep"],
        },
        "all_transforms": {
            k: {m: v for m, v in res.items() if m not in {"p_disj", "p_std", "p_test"}}
            for k, res in blend_results.items()
        },
        "components": comp_metrics,
        "submission_validation": val_report,
    }
    (OUTPUTS_DIR / "ensemble_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSelected transform: {best_space} | weights: {chosen['weights']}")
    print(f"Submission written to {sub_path}")
    print(f"Validation report: {val_report}")


if __name__ == "__main__":
    main()
