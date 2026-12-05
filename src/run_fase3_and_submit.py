"""Phase 3 Pipeline: Regime Calibration / Meta-Ensemble + Final May-Aug -> Sep Multi-Seed Submission.

Step 3A (~15s):
  Loads all Phase 2 OOFs (`Jun` + `Ago`, 137,136 total rows), runs strict 5-fold Nested
  GroupKFold (by Union-Find `client_group`) comparing:
    1) Global Simplex Logit Blend
    2) Regime-Specific Simplex Logit Blend (`has_lag1 == 1` vs `0`) + Nested Platt Regime Alignment
    3) Compact Regularized Meta-Logistic (<= 8 params: model logits + has_lag1)
  Selects the highest-AUC scheme strictly by Nested Dual AUC (Ago + Jun).

Step 3B (~18-22 min):
  Trains multi-seed full-train (`May-Aug 2025`, 272,730 rows) models ONLY for families
  with selected weight >= 0.02 (saving each `test_{k}.npy` checkpoint immediately),
  constructs both:
    - `submissions/submission.csv` (and `submission_fase3_clean.csv`): Pure winning ensemble
    - `submissions/submission_fase3_beta.csv`: Same ensemble + conservative beta=0.20 on `y_Aug`
      (for Sep rows linked to Aug, calibrated cleanly from May->Jun & Jun->Jul +0.00056 evidence).
  Validates strictly via `validate_submission()`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer
from sklearn.impute import SimpleImputer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    CAT_COLS,
    DATE_COL,
    ID_COL,
    OUTPUTS_DIR,
    SUBMISSIONS_DIR,
    SUB_PROB_COL,
    TARGET_COL,
    load_raw_data,
    validate_submission,
)
from src.features_fase1 import (  # noqa: E402
    BASE_LAG1_FEATS,
    HYGIENE_BASE_FEATS,
    PROFILE_LINK_FEATS,
    build_fase1_frames,
)
from src.probe_fase2_diversity import COMPACT_NUM_FEATS, FASE2_DIR, _prep_nontree_matrices  # noqa: E402
from src.run_fase1_ablations import apply_lag_dropout, fast_auc_from_ranks, fast_paired_bootstrap  # noqa: E402
from src.validation_fase0 import make_holdout_folds  # noqa: E402

FASE3_DIR = OUTPUTS_DIR / "fase3"
E1_FEATS: list[str] = HYGIENE_BASE_FEATS + BASE_LAG1_FEATS + PROFILE_LINK_FEATS
LAG_DROP_COLS: list[str] = BASE_LAG1_FEATS + [
    "HAS_LAG1",
    "LINK_SCORE",
    "INGRESO_CHANGED",
    "INGRESO_UP_FLAG",
    "DELTA_1M_INGRESO",
    "ABS_DELTA_1M_INGRESO",
    "RATIO_1M_INGRESO",
    "DEMO_CHANGED",
]

ALL_FAMILIES = [
    "lgbm_main",
    "lgbm_et",
    "lgbm_linear",
    "xgb_e1",
    "cb_e1",
    "mlp_e1_v2",
    "compact_spline",
]


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def _fit_simplex_logloss(Z: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Find smooth optimal simplex weights (w >= 0, sum=1) minimizing regularized log-loss in logit space."""
    m = Z.shape[1]
    w0 = np.ones(m, dtype=np.float64) / m

    def loss_fn(w: np.ndarray) -> float:
        z = Z @ w
        # Stable binary cross entropy from logits
        bce = np.mean(np.logaddexp(0.0, z) - y * z)
        return float(bce + l2 * np.sum((w - w0) ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * m
    res = minimize(loss_fn, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200})
    w = np.clip(res.x, 0.0, 1.0)
    w /= np.maximum(w.sum(), 1e-12)
    return w


def _coordinate_auc_simplex(Z: np.ndarray, y: np.ndarray, init_w: np.ndarray) -> np.ndarray:
    """Coordinate refinement on simplex maximizing exact ROC-AUC directly."""
    w = init_w.copy()
    best_auc = fast_auc_from_ranks(y, Z @ w)
    m = len(w)
    for step in [0.06, 0.03, 0.015]:
        improved = True
        while improved:
            improved = False
            for i in range(m):
                for j in range(m):
                    if i == j or w[j] < step - 1e-9:
                        continue
                    cand = w.copy()
                    cand[i] += step
                    cand[j] -= step
                    auc = fast_auc_from_ranks(y, Z @ cand)
                    if auc > best_auc + 1e-7:
                        best_auc = auc
                        w = cand
                        improved = True
    w = np.where(w < 0.015, 0.0, w)
    w /= np.maximum(w.sum(), 1e-12)
    return w


def run_phase3a_selection(
    tr_f1: pd.DataFrame,
    ent_arrays: dict[str, np.ndarray],
) -> dict:
    """Evaluate Global vs Regime-Aligned vs Small Meta-Logit in strict Nested 5-Fold GroupKFold."""
    n_tr = len(tr_f1)
    y_all = tr_f1[TARGET_COL].values
    fechas = tr_f1[DATE_COL].values
    client_group = ent_arrays["client_group"]
    hl1 = ent_arrays["has_lag1"][:n_tr]

    ago_idx = np.flatnonzero(fechas == "2025-08-31")
    jun_idx = np.flatnonzero(fechas == "2025-06-30")
    dual_idx = np.concatenate([ago_idx, jun_idx])
    y_dual = y_all[dual_idx]
    hl1_dual = hl1[dual_idx]
    is_ago = np.concatenate([np.ones(len(ago_idx), bool), np.zeros(len(jun_idx), bool)])
    grp_dual = client_group[dual_idx]

    avail = []
    Z_list = []
    for k in ALL_FAMILIES:
        pa = FASE2_DIR / f"oof_ago_{k}.npy"
        pj = FASE2_DIR / f"oof_jun_{k}.npy"
        if pa.exists() and pj.exists():
            avail.append(k)
            p_cat = np.concatenate([np.load(pa), np.load(pj)])
            Z_list.append(to_logit(p_cat))
    Z_dual = np.column_stack(Z_list)
    print(f"Loaded {len(avail)} Phase 2 families for Phase 3A: {avail}", flush=True)

    # Nested 5-fold GroupKFold over concatenated Jun + Ago
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(Z_dual, y_dual, grp_dual))

    oof_global = np.zeros(len(y_dual), dtype=np.float64)
    oof_regime_aligned = np.zeros(len(y_dual), dtype=np.float64)
    oof_metalogit = np.zeros(len(y_dual), dtype=np.float64)

    fold_w_glob = []
    fold_w_rec, fold_w_uns = [], []

    for tr_f, va_f in folds:
        # 1) Global Simplex Logit Blend
        w_init = _fit_simplex_logloss(Z_dual[tr_f], y_dual[tr_f])
        w_opt = _coordinate_auc_simplex(Z_dual[tr_f], y_dual[tr_f], w_init)
        fold_w_glob.append(w_opt)
        oof_global[va_f] = Z_dual[va_f] @ w_opt

        # 2) Regime-specific weights + Platt regime alignment
        tr_r = tr_f[hl1_dual[tr_f] == 1]
        tr_u = tr_f[hl1_dual[tr_f] == 0]
        wr = _coordinate_auc_simplex(Z_dual[tr_r], y_dual[tr_r], _fit_simplex_logloss(Z_dual[tr_r], y_dual[tr_r]))
        wu = _coordinate_auc_simplex(Z_dual[tr_u], y_dual[tr_u], _fit_simplex_logloss(Z_dual[tr_u], y_dual[tr_u]))
        fold_w_rec.append(wr)
        fold_w_uns.append(wu)

        z_tr_r = (Z_dual[tr_r] @ wr).reshape(-1, 1)
        z_tr_u = (Z_dual[tr_u] @ wu).reshape(-1, 1)
        lr_r = LogisticRegression(C=10.0).fit(z_tr_r, y_dual[tr_r])
        lr_u = LogisticRegression(C=10.0).fit(z_tr_u, y_dual[tr_u])

        va_r_mask = hl1_dual[va_f] == 1
        va_scores = np.empty(len(va_f), dtype=np.float64)
        va_scores[va_r_mask] = to_logit(lr_r.predict_proba((Z_dual[va_f[va_r_mask]] @ wr).reshape(-1, 1))[:, 1])
        va_scores[~va_r_mask] = to_logit(lr_u.predict_proba((Z_dual[va_f[~va_r_mask]] @ wu).reshape(-1, 1))[:, 1])
        oof_regime_aligned[va_f] = va_scores

        # 3) Compact Regularized Meta-Logit (<= 8 params: LGBM + blends + has_lag1)
        base_tr = Z_dual[tr_f] @ w_opt
        base_va = Z_dual[va_f] @ w_opt
        Xm_tr = np.column_stack([Z_dual[tr_f], hl1_dual[tr_f], hl1_dual[tr_f] * base_tr])
        Xm_va = np.column_stack([Z_dual[va_f], hl1_dual[va_f], hl1_dual[va_f] * base_va])
        meta_lr = LogisticRegression(C=0.2, max_iter=500).fit(Xm_tr, y_dual[tr_f])
        oof_metalogit[va_f] = to_logit(meta_lr.predict_proba(Xm_va)[:, 1])

    def _score_dual(z_arr: np.ndarray) -> dict[str, float]:
        a_auc = fast_auc_from_ranks(y_dual[is_ago], z_arr[is_ago])
        j_auc = fast_auc_from_ranks(y_dual[~is_ago], z_arr[~is_ago])
        return {"dual": 0.5 * (a_auc + j_auc), "ago": a_auc, "jun": j_auc}

    res_schemes = {
        "global_simplex": _score_dual(oof_global),
        "regime_aligned": _score_dual(oof_regime_aligned),
        "meta_logit": _score_dual(oof_metalogit),
    }
    best_scheme = max(res_schemes.keys(), key=lambda k: res_schemes[k]["dual"])

    avg_w_glob = np.mean(fold_w_glob, axis=0)
    avg_w_glob = np.where(avg_w_glob < 0.02, 0.0, avg_w_glob)
    avg_w_glob /= avg_w_glob.sum()

    avg_w_rec = np.mean(fold_w_rec, axis=0)
    avg_w_rec = np.where(avg_w_rec < 0.02, 0.0, avg_w_rec)
    avg_w_rec /= avg_w_rec.sum()

    avg_w_uns = np.mean(fold_w_uns, axis=0)
    avg_w_uns = np.where(avg_w_uns < 0.02, 0.0, avg_w_uns)
    avg_w_uns /= avg_w_uns.sum()

    # Fit full Platt parameters on Jun+Ago for regime_aligned if chosen
    rec_mask = hl1_dual == 1
    lr_rec_full = LogisticRegression(C=10.0).fit((Z_dual[rec_mask] @ avg_w_rec).reshape(-1, 1), y_dual[rec_mask])
    lr_uns_full = LogisticRegression(C=10.0).fit((Z_dual[~rec_mask] @ avg_w_uns).reshape(-1, 1), y_dual[~rec_mask])

    # Fit full Meta-Logit if chosen
    base_full = Z_dual @ avg_w_glob
    Xm_full = np.column_stack([Z_dual, hl1_dual, hl1_dual * base_full])
    meta_lr_full = LogisticRegression(C=0.2, max_iter=500).fit(Xm_full, y_dual)

    print("\n=== FASE 3A NESTED GROUPKFOLD SELECTION (Jun + Ago) ===", flush=True)
    for k, m in res_schemes.items():
        print(f"  {k:18s} | Dual={m['dual']:.5f} | Ago={m['ago']:.5f} | Jun={m['jun']:.5f}", flush=True)
    print(f"  Selected scheme: {best_scheme}", flush=True)
    print("  Global weights :", {f: round(float(w), 4) for f, w in zip(avail, avg_w_glob)})
    print("  Regime Rec w   :", {f: round(float(w), 4) for f, w in zip(avail, avg_w_rec)})
    print("  Regime Uns w   :", {f: round(float(w), 4) for f, w in zip(avail, avg_w_uns)})

    # Paired bootstrap of best scheme vs best single family (lgbm_main)
    best_oof = {"global_simplex": oof_global, "regime_aligned": oof_regime_aligned, "meta_logit": oof_metalogit}[best_scheme]
    boot_ago = fast_paired_bootstrap(y_dual[is_ago], Z_dual[is_ago, 0], best_oof[is_ago])
    boot_jun = fast_paired_bootstrap(y_dual[~is_ago], Z_dual[~is_ago, 0], best_oof[~is_ago])
    print(f"  vs lgbm_main Ago={boot_ago['delta']:+.5f} (p={boot_ago['p_one_sided']:.3f}) | Jun={boot_jun['delta']:+.5f} (p={boot_jun['p_one_sided']:.3f})", flush=True)

    active_families = [
        f for i, f in enumerate(avail)
        if max(avg_w_glob[i], avg_w_rec[i], avg_w_uns[i]) >= 0.02 or best_scheme == "meta_logit"
    ]

    return {
        "families": avail,
        "active_families": active_families,
        "selected_scheme": best_scheme,
        "schemes_nested_auc": res_schemes,
        "weights_global": {f: float(w) for f, w in zip(avail, avg_w_glob)},
        "weights_rec": {f: float(w) for f, w in zip(avail, avg_w_rec)},
        "weights_uns": {f: float(w) for f, w in zip(avail, avg_w_uns)},
        "platt_rec": {"coef": float(lr_rec_full.coef_[0, 0]), "intercept": float(lr_rec_full.intercept_[0])},
        "platt_uns": {"coef": float(lr_uns_full.coef_[0, 0]), "intercept": float(lr_uns_full.intercept_[0])},
        "meta_lr_coef": meta_lr_full.coef_[0].tolist(),
        "meta_lr_intercept": float(meta_lr_full.intercept_[0]),
        "bootstrap_vs_lgbm_main": {"ago": boot_ago, "jun": boot_jun},
    }


def train_full_test_families(
    tr_f1: pd.DataFrame,
    te_f1: pd.DataFrame,
    active_families: list[str],
) -> dict[str, np.ndarray]:
    """Train full May-Aug -> Sep multi-seed models for active families with immediate checkpoints."""
    FASE3_DIR.mkdir(parents=True, exist_ok=True)
    y_full = tr_f1[TARGET_COL].values
    X_te = te_f1[E1_FEATS]
    preds: dict[str, np.ndarray] = {}

    base_lgb = {"objective": "binary", "metric": "auc", "boosting_type": "gbdt", "subsample_freq": 1, "n_jobs": 12, "verbose": -1}

    def _run_test_cached(name: str, fn) -> np.ndarray:
        p = FASE3_DIR / f"test_{name}.npy"
        if p.exists():
            arr = np.load(p)
            print(f"  [Test {name:15s}] (cached) mean={arr.mean():.4f} std={arr.std():.4f}", flush=True)
            return arr
        t0 = time.time()
        arr = fn()
        np.save(p, arr)
        print(f"  [Test {name:15s}] mean={arr.mean():.4f} std={arr.std():.4f} ({time.time()-t0:.1f}s)", flush=True)
        return arr

    if "lgbm_main" in active_families:
        def _lgb_main():
            seeds = [42, 1337, 2025, 777]
            p_acc = np.zeros(len(te_f1), dtype=np.float64)
            params = {**base_lgb, "learning_rate": 0.020, "num_leaves": 35, "max_depth": 6, "min_child_samples": 240, "colsample_bytree": 0.45, "subsample": 0.78, "reg_alpha": 5.0, "reg_lambda": 30.0}
            for i, s in enumerate(seeds):
                Xf = apply_lag_dropout(tr_f1[E1_FEATS], LAG_DROP_COLS, 0.15, seed=3000 + i)
                m = lgb.train({**params, "random_state": s}, lgb.Dataset(Xf, label=y_full), num_boost_round=1280)
                p_acc += m.predict(X_te) / len(seeds)
            return p_acc
        preds["lgbm_main"] = _run_test_cached("lgbm_main", _lgb_main)

    if "lgbm_et" in active_families:
        def _lgb_et():
            seeds = [42, 1337, 2025]
            p_acc = np.zeros(len(te_f1), dtype=np.float64)
            params = {**base_lgb, "extra_trees": True, "learning_rate": 0.025, "num_leaves": 28, "max_depth": 6, "min_child_samples": 280, "colsample_bytree": 0.60, "subsample": 0.80, "reg_alpha": 5.0, "reg_lambda": 45.0}
            for i, s in enumerate(seeds):
                Xf = apply_lag_dropout(tr_f1[E1_FEATS], LAG_DROP_COLS, 0.15, seed=3100 + i)
                m = lgb.train({**params, "random_state": s}, lgb.Dataset(Xf, label=y_full), num_boost_round=1280)
                p_acc += m.predict(X_te) / len(seeds)
            return p_acc
        preds["lgbm_et"] = _run_test_cached("lgbm_et", _lgb_et)

    if "lgbm_linear" in active_families:
        def _lgb_lin():
            seeds = [42, 1337, 2025]
            p_acc = np.zeros(len(te_f1), dtype=np.float64)
            params = {**base_lgb, "linear_tree": True, "learning_rate": 0.025, "num_leaves": 18, "max_depth": 5, "min_child_samples": 350, "colsample_bytree": 0.55, "subsample": 0.80, "reg_alpha": 5.0, "reg_lambda": 60.0}
            for i, s in enumerate(seeds):
                Xf = apply_lag_dropout(tr_f1[E1_FEATS], LAG_DROP_COLS, 0.15, seed=3200 + i)
                m = lgb.train({**params, "random_state": s}, lgb.Dataset(Xf, label=y_full), num_boost_round=720)
                p_acc += m.predict(X_te) / len(seeds)
            return p_acc
        preds["lgbm_linear"] = _run_test_cached("lgbm_linear", _lgb_lin)

    if "xgb_e1" in active_families:
        def _xgb_full():
            seeds = [42, 1337]
            p_acc = np.zeros(len(te_f1), dtype=np.float64)
            params = dict(n_estimators=1050, learning_rate=0.025, max_depth=6, min_child_weight=260, subsample=0.78, colsample_bytree=0.45, reg_alpha=5.0, reg_lambda=45.0, tree_method="hist", enable_categorical=True, n_jobs=12)
            for i, s in enumerate(seeds):
                Xf = apply_lag_dropout(tr_f1[E1_FEATS], LAG_DROP_COLS, 0.15, seed=3300 + i)
                clf = xgb.XGBClassifier(**params, random_state=s)
                clf.fit(Xf, y_full, verbose=False)
                p_acc += clf.predict_proba(X_te)[:, 1] / len(seeds)
            return p_acc
        preds["xgb_e1"] = _run_test_cached("xgb_e1", _xgb_full)

    if "cb_e1" in active_families:
        def _cb_full():
            seeds = [42, 1337]
            cat_cols = [c for c in CAT_COLS if c in E1_FEATS]
            tr_cb = tr_f1[E1_FEATS].copy()
            te_cb = X_te.copy()
            for c in cat_cols:
                tr_cb[c] = tr_cb[c].astype(str)
                te_cb[c] = te_cb[c].astype(str)
            te_pool = Pool(te_cb, cat_features=cat_cols)
            cb_params = {"iterations": 1050, "learning_rate": 0.045, "depth": 6, "l2_leaf_reg": 20.0, "random_strength": 1.5, "subsample": 0.80, "rsm": 0.70, "one_hot_max_size": 16, "border_count": 128, "loss_function": "Logloss", "eval_metric": "AUC", "thread_count": 12}
            p_acc = np.zeros(len(te_f1), dtype=np.float64)
            for i, s in enumerate(seeds):
                Xf = apply_lag_dropout(tr_cb, LAG_DROP_COLS, 0.15, seed=3400 + i)
                m = CatBoostClassifier(**cb_params, random_seed=s)
                m.fit(Pool(Xf, label=y_full, cat_features=cat_cols), verbose=False)
                p_acc += m.predict_proba(te_pool)[:, 1] / len(seeds)
            return p_acc
        preds["cb_e1"] = _run_test_cached("cb_e1", _cb_full)

    if "mlp_e1_v2" in active_families:
        def _mlp_full():
            seeds = [42, 1337]
            cat_cols = [c for c in CAT_COLS if c in E1_FEATS]
            num_cols = [c for c in E1_FEATS if c not in cat_cols]
            p_acc = np.zeros(len(te_f1), dtype=np.float64)
            for i, s in enumerate(seeds):
                Xf_df = apply_lag_dropout(tr_f1[E1_FEATS], LAG_DROP_COLS, 0.15, seed=3500 + i)
                Xtr, Xte = _prep_nontree_matrices(Xf_df, X_te, num_cols, cat_cols, output_dist="normal")
                clf = MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation="relu", alpha=0.10, batch_size=1024, learning_rate_init=8e-4, tol=1e-4, max_iter=35, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5, random_state=s)
                clf.fit(Xtr, y_full)
                p_acc += clf.predict_proba(Xte)[:, 1] / len(seeds)
            return p_acc
        preds["mlp_e1_v2"] = _run_test_cached("mlp_e1_v2", _mlp_full)

    if "compact_spline" in active_families:
        def _spline_full():
            cat_cols = [c for c in CAT_COLS if c in E1_FEATS]
            num_cols = [c for c in COMPACT_NUM_FEATS if c in tr_f1.columns]
            Xtr_u, Xte_u = _prep_nontree_matrices(tr_f1[E1_FEATS], X_te, num_cols, cat_cols, output_dist="uniform")
            n_cont = len(num_cols)
            sp = SplineTransformer(n_knots=6, degree=2, include_bias=False)
            Xtr_sp = sp.fit_transform(Xtr_u[:, :n_cont])
            Xte_sp = sp.transform(Xte_u[:, :n_cont])
            lr = LogisticRegression(C=0.05, max_iter=500, solver="lbfgs", random_state=42)
            lr.fit(np.hstack([Xtr_sp, Xtr_u[:, n_cont:]]), y_full)
            return lr.predict_proba(np.hstack([Xte_sp, Xte_u[:, n_cont:]]))[:, 1]
        preds["compact_spline"] = _run_test_cached("compact_spline", _spline_full)

    return preds


def main() -> None:
    t0 = time.time()
    FASE3_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    _, _, sub_tmpl = load_raw_data()
    tr_f1, te_f1, ent_arrays = build_fase1_frames(force_recompute_entities=False)

    # Step 3A: Nested CV Selection
    sel = run_phase3a_selection(tr_f1, ent_arrays)
    (FASE3_DIR / "fase3a_selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")

    # Step 3B: Full Test Multi-Seed Training
    print(f"\n=== FASE 3B FULL-TRAIN (May-Aug -> Sep) FOR ACTIVE FAMILIES: {sel['active_families']} ===", flush=True)
    test_preds = train_full_test_families(tr_f1, te_f1, sel["active_families"])

    fams = sel["families"]
    Z_test = np.column_stack([to_logit(test_preds[f]) if f in test_preds else np.zeros(len(te_f1)) for f in fams])
    n_tr = len(tr_f1)
    te_hl1 = ent_arrays["has_lag1"][n_tr:]
    te_prev = ent_arrays["prev_idx"][n_tr:]

    w_glob = np.array([sel["weights_global"][f] for f in fams])
    w_rec = np.array([sel["weights_rec"][f] for f in fams])
    w_uns = np.array([sel["weights_uns"][f] for f in fams])

    scheme = sel["selected_scheme"]
    if scheme == "global_simplex":
        z_final = Z_test @ w_glob
    elif scheme == "regime_aligned":
        z_r = (Z_test @ w_rec) * sel["platt_rec"]["coef"] + sel["platt_rec"]["intercept"]
        z_u = (Z_test @ w_uns) * sel["platt_uns"]["coef"] + sel["platt_uns"]["intercept"]
        z_final = np.where(te_hl1 == 1, z_r, z_u)
    else:
        base_t = Z_test @ w_glob
        Xm_te = np.column_stack([Z_test, te_hl1, te_hl1 * base_t])
        z_final = Xm_te @ np.asarray(sel["meta_lr_coef"]) + sel["meta_lr_intercept"]

    p_clean = np.clip(expit(z_final), 1e-6, 1.0 - 1e-6)

    # Apply conservative beta=0.20 on clean y_Aug (for Test rows linked to Aug!)
    y_tr = tr_f1[TARGET_COL].values
    has_aug_prev = te_prev != -1
    assert np.all(tr_f1[DATE_COL].values[te_prev[has_aug_prev]] == "2025-08-31"), "Test lag1 link must point strictly to Aug!"
    y_aug_linked = np.where(has_aug_prev, y_tr[np.maximum(te_prev, 0)].astype(np.float64), np.nan)
    mean_y_aug_link = float(np.nanmean(y_aug_linked))
    y_aug_centered = np.where(has_aug_prev, y_aug_linked - mean_y_aug_link, 0.0)
    beta_val = 0.20
    p_beta = np.clip(expit(z_final + beta_val * y_aug_centered), 1e-6, 1.0 - 1e-6)

    # Save & validate submissions
    old_sub_path = SUBMISSIONS_DIR / "submission.csv"
    old_corr = None
    if old_sub_path.exists():
        old_p = pd.read_csv(old_sub_path)[SUB_PROB_COL].values
        old_corr = float(spearmanr(old_p, p_clean).correlation)

    clean_path = SUBMISSIONS_DIR / "submission_fase3_clean.csv"
    beta_path = SUBMISSIONS_DIR / "submission_fase3_beta.csv"
    main_path = SUBMISSIONS_DIR / "submission.csv"

    for path_out, probs in [(clean_path, p_clean), (main_path, p_clean), (beta_path, p_beta)]:
        pd.DataFrame({ID_COL: sub_tmpl[ID_COL].values, SUB_PROB_COL: probs}).to_csv(path_out, index=False)

    val_clean = validate_submission(clean_path)
    val_beta = validate_submission(beta_path)
    assert val_clean["valid"] and val_beta["valid"], "Submission validation failed!"

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "selection": sel,
        "spearman_vs_prev_submission": old_corr,
        "beta_applied": beta_val,
        "sep_aug_link_rate": float(has_aug_prev.mean()),
        "sep_linked_y_aug_mean": mean_y_aug_link,
        "val_clean": val_clean,
        "val_beta": val_beta,
    }
    (FASE3_DIR / "fase3_final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== FASE 3 COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)
    print(f"  Primary submission saved: {main_path} (and {clean_path})", flush=True)
    print(f"  Beta={beta_val} submission saved: {beta_path}", flush=True)
    print(f"  Spearman vs previous submission.csv: {old_corr:.5f}" if old_corr is not None else "", flush=True)
    print(f"  Clean stats: {val_clean}", flush=True)
    print(f"  Beta  stats: {val_beta}", flush=True)


if __name__ == "__main__":
    main()
