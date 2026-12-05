"""Phase 2 Multi-Family OOF Pipeline on Union-Find 5-Fold Dual CV (Jun + Ago).

Trains genuinely diverse paradigms on the winning E1 feature space (n=118) with
15% lag-dropout and immediate per-model `.npy` checkpointing in `outputs/fase2/`:
  1. LGBM_Main_E1   (lr=0.020, 1150r, 2 seeds [42, 1337], colsample=0.45)
  2. LGBM_ET_E1     (extra_trees=True, lr=0.025, 1150r, leaves=28, reg_lambda=45)
  3. LGBM_Lin_E1    (linear_tree=True, lr=0.025, 650r, leaves=18, reg_lambda=60)
  4. XGB_E1         (hist, enable_categorical=True, lr=0.025, 950r, depth=6, mcw=250)
  5. CatBoost_E1    (depth=6, one_hot_max_size=16, border_count=128, lr=0.045, 950r)
  6. MLP_E1_v2      (2-seed (256,128,64) QuantileNormal + indicators + OHE + dropout)
  7. Compact_Spline (reuses cached `oof_*_compact_spline.npy` if present)

Saves `outputs/fase2/fase2_oof_summary.json` with regime metrics & Spearman matrix.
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
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import CAT_COLS, DATE_COL, OUTPUTS_DIR, TARGET_COL  # noqa: E402
from src.features_fase1 import (  # noqa: E402
    BASE_LAG1_FEATS,
    HYGIENE_BASE_FEATS,
    PROFILE_LINK_FEATS,
    build_fase1_frames,
)
from src.probe_fase2_diversity import (  # noqa: E402
    FASE2_DIR,
    _prep_nontree_matrices,
    run_compact_spline_dual,
)
from src.run_fase1_ablations import apply_lag_dropout, fast_auc_from_ranks  # noqa: E402
from src.validation_fase0 import eval_regime_metrics, make_holdout_folds  # noqa: E402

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


def _run_lgb_family(
    key: str,
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    params: dict,
    rounds: int,
    seeds: list[int],
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()

    def _fit(val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], soff: int) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_df), -1, dtype=np.int64)
        pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            X_fold = apply_lag_dropout(tr_df.iloc[ti_sub][E1_FEATS], LAG_DROP_COLS, 0.15, seed=500 + soff + fi)
            dtrain = lgb.Dataset(X_fold, label=y_all[ti_sub])
            X_va = tr_df.iloc[vi_sub][E1_FEATS]
            p_acc = np.zeros(len(vi_sub), dtype=np.float64)
            for s in seeds:
                m = lgb.train({**params, "random_state": s}, dtrain, num_boost_round=rounds)
                p_acc += m.predict(X_va) / len(seeds)
            oof[pos[vi_sub]] = p_acc
        return oof

    oa = _fit(ago_val_idx, ago_folds, 0)
    oj = _fit(jun_val_idx, jun_folds, 20)
    print(f"  [{key:16s}] Ago={fast_auc_from_ranks(y_all[ago_val_idx], oa):.5f} | Jun={fast_auc_from_ranks(y_all[jun_val_idx], oj):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oa, oj


def _run_xgb_family(
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    params = dict(
        n_estimators=950,
        learning_rate=0.025,
        max_depth=6,
        min_child_weight=260,
        subsample=0.78,
        colsample_bytree=0.45,
        reg_alpha=5.0,
        reg_lambda=45.0,
        tree_method="hist",
        enable_categorical=True,
        n_jobs=12,
    )

    def _fit(tag: str, val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], soff: int) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_df), -1, dtype=np.int64)
        pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            X_fold = apply_lag_dropout(tr_df.iloc[ti_sub][E1_FEATS], LAG_DROP_COLS, 0.15, seed=700 + soff + fi)
            clf = xgb.XGBClassifier(**params, random_state=42)
            clf.fit(X_fold, y_all[ti_sub], verbose=False)
            oof[pos[vi_sub]] = clf.predict_proba(tr_df.iloc[vi_sub][E1_FEATS])[:, 1]
            print(f"    xgb_e1 {tag} fold {fi+1}/5 ({time.time()-t0:.1f}s)", flush=True)
        return oof

    oa = _fit("Ago", ago_val_idx, ago_folds, 0)
    oj = _fit("Jun", jun_val_idx, jun_folds, 20)
    print(f"  [{'xgb_e1':16s}] Ago={fast_auc_from_ranks(y_all[ago_val_idx], oa):.5f} | Jun={fast_auc_from_ranks(y_all[jun_val_idx], oj):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oa, oj


def _run_cb_family(
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    cat_cols = [c for c in CAT_COLS if c in E1_FEATS]
    tr_cb = tr_df[E1_FEATS].copy()
    for c in cat_cols:
        tr_cb[c] = tr_cb[c].astype(str)

    cb_params = {
        "iterations": 950,
        "learning_rate": 0.045,
        "depth": 6,
        "l2_leaf_reg": 20.0,
        "random_strength": 1.5,
        "subsample": 0.80,
        "rsm": 0.70,
        "one_hot_max_size": 16,
        "border_count": 128,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "thread_count": 12,
    }

    def _fit(tag: str, val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], soff: int) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_cb), -1, dtype=np.int64)
        pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            X_fold = apply_lag_dropout(tr_cb.iloc[ti_sub], LAG_DROP_COLS, 0.15, seed=900 + soff + fi)
            tr_p = Pool(X_fold, label=y_all[ti_sub], cat_features=cat_cols)
            va_p = Pool(tr_cb.iloc[vi_sub], cat_features=cat_cols)
            m = CatBoostClassifier(**cb_params, random_seed=42)
            m.fit(tr_p, verbose=False)
            oof[pos[vi_sub]] = m.predict_proba(va_p)[:, 1]
            print(f"    cb_e1 {tag} fold {fi+1}/5 ({time.time()-t0:.1f}s)", flush=True)
        return oof

    oa = _fit("Ago", ago_val_idx, ago_folds, 0)
    oj = _fit("Jun", jun_val_idx, jun_folds, 20)
    print(f"  [{'cb_e1':16s}] Ago={fast_auc_from_ranks(y_all[ago_val_idx], oa):.5f} | Jun={fast_auc_from_ranks(y_all[jun_val_idx], oj):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oa, oj


def _run_mlp_v2(
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    cat_cols = [c for c in CAT_COLS if c in E1_FEATS]
    num_cols = [c for c in E1_FEATS if c not in cat_cols]
    seeds = [42, 1337]

    def _fit(tag: str, val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], soff: int) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_df), -1, dtype=np.int64)
        pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            X_fold_df = apply_lag_dropout(tr_df.iloc[ti_sub][E1_FEATS], LAG_DROP_COLS, 0.15, seed=1100 + soff + fi)
            Xtr, Xva = _prep_nontree_matrices(X_fold_df, tr_df.iloc[vi_sub][E1_FEATS], num_cols, cat_cols, output_dist="normal")
            p_acc = np.zeros(len(vi_sub), dtype=np.float64)
            for s in seeds:
                clf = MLPClassifier(
                    hidden_layer_sizes=(256, 128, 64),
                    activation="relu",
                    alpha=0.10,
                    batch_size=1024,
                    learning_rate_init=8e-4,
                    tol=1e-4,
                    max_iter=35,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    random_state=s + fi,
                )
                clf.fit(Xtr, y_all[ti_sub])
                p_acc += clf.predict_proba(Xva)[:, 1] / len(seeds)
            oof[pos[vi_sub]] = p_acc
            print(f"    mlp_v2 {tag} fold {fi+1}/5 ({time.time()-t0:.1f}s)", flush=True)
        return oof

    oa = _fit("Ago", ago_val_idx, ago_folds, 0)
    oj = _fit("Jun", jun_val_idx, jun_folds, 20)
    print(f"  [{'mlp_e1_v2':16s}] Ago={fast_auc_from_ranks(y_all[ago_val_idx], oa):.5f} | Jun={fast_auc_from_ranks(y_all[jun_val_idx], oj):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oa, oj


def main() -> None:
    FASE2_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr_f1, _, ent_arrays = build_fase1_frames(force_recompute_entities=False)
    n_tr = len(tr_f1)
    y_all = tr_f1[TARGET_COL].values
    fechas = tr_f1[DATE_COL].values
    client_group = ent_arrays["client_group"]
    has_lag1_tr = ent_arrays["has_lag1"][:n_tr]

    ago_val_idx = np.flatnonzero(fechas == "2025-08-31")
    jun_val_idx = np.flatnonzero(fechas == "2025-06-30")
    y_ago, y_jun = y_all[ago_val_idx], y_all[jun_val_idx]
    ago_hl1, jun_hl1 = has_lag1_tr[ago_val_idx], has_lag1_tr[jun_val_idx]

    _, ago_folds = make_holdout_folds(fechas, y_all, client_group, "2025-08-31", {"2025-05-31", "2025-06-30", "2025-07-31"})
    _, jun_folds = make_holdout_folds(fechas, y_all, client_group, "2025-06-30", {"2025-05-31", "2025-07-31", "2025-08-31"})

    def _cached(key: str, fn) -> tuple[np.ndarray, np.ndarray]:
        pa, pj = FASE2_DIR / f"oof_ago_{key}.npy", FASE2_DIR / f"oof_jun_{key}.npy"
        if pa.exists() and pj.exists():
            oa, oj = np.load(pa), np.load(pj)
            print(f"  [{key:16s}] (cached) Ago={fast_auc_from_ranks(y_ago, oa):.5f} | Jun={fast_auc_from_ranks(y_jun, oj):.5f}", flush=True)
            return oa, oj
        oa, oj = fn()
        np.save(pa, oa)
        np.save(pj, oj)
        return oa, oj

    print("=== FASE 2 MULTI-FAMILY OOF SUITE (E1, 118 feats, Dual Union-Find Jun+Ago) ===", flush=True)
    base_lgb = {"objective": "binary", "metric": "auc", "boosting_type": "gbdt", "subsample_freq": 1, "n_jobs": 12, "verbose": -1}

    oofs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    oofs["lgbm_main"] = _cached(
        "lgbm_main",
        lambda: _run_lgb_family(
            "lgbm_main", tr_f1, y_all,
            {**base_lgb, "learning_rate": 0.020, "num_leaves": 35, "max_depth": 6, "min_child_samples": 240, "colsample_bytree": 0.45, "subsample": 0.78, "reg_alpha": 5.0, "reg_lambda": 30.0},
            1150, [42, 1337], ago_val_idx, ago_folds, jun_val_idx, jun_folds,
        ),
    )
    oofs["lgbm_et"] = _cached(
        "lgbm_et",
        lambda: _run_lgb_family(
            "lgbm_et", tr_f1, y_all,
            {**base_lgb, "extra_trees": True, "learning_rate": 0.025, "num_leaves": 28, "max_depth": 6, "min_child_samples": 280, "colsample_bytree": 0.60, "subsample": 0.80, "reg_alpha": 5.0, "reg_lambda": 45.0},
            1150, [42], ago_val_idx, ago_folds, jun_val_idx, jun_folds,
        ),
    )
    oofs["lgbm_linear"] = _cached(
        "lgbm_linear",
        lambda: _run_lgb_family(
            "lgbm_linear", tr_f1, y_all,
            {**base_lgb, "linear_tree": True, "learning_rate": 0.025, "num_leaves": 18, "max_depth": 5, "min_child_samples": 350, "colsample_bytree": 0.55, "subsample": 0.80, "reg_alpha": 5.0, "reg_lambda": 60.0},
            650, [42], ago_val_idx, ago_folds, jun_val_idx, jun_folds,
        ),
    )
    oofs["xgb_e1"] = _cached(
        "xgb_e1",
        lambda: _run_xgb_family(tr_f1, y_all, ago_val_idx, ago_folds, jun_val_idx, jun_folds),
    )
    oofs["cb_e1"] = _cached(
        "cb_e1",
        lambda: _run_cb_family(tr_f1, y_all, ago_val_idx, ago_folds, jun_val_idx, jun_folds),
    )
    oofs["mlp_e1_v2"] = _cached(
        "mlp_e1_v2",
        lambda: _run_mlp_v2(tr_f1, y_all, ago_val_idx, ago_folds, jun_val_idx, jun_folds),
    )
    oofs["compact_spline"] = _cached(
        "compact_spline",
        lambda: run_compact_spline_dual(tr_f1, y_all, ago_val_idx, ago_folds, jun_val_idx, jun_folds),
    )

    keys = list(oofs.keys())
    summary_models = {}
    for k in keys:
        pa, pj = oofs[k]
        ma = eval_regime_metrics(y_ago, pa, ago_hl1)
        mj = eval_regime_metrics(y_jun, pj, jun_hl1)
        summary_models[k] = {
            "dual": 0.5 * (ma["global"] + mj["global"]),
            "dual_rec": 0.5 * (ma["recurring"] + mj["recurring"]),
            "dual_uns": 0.5 * (ma["unseen"] + mj["unseen"]),
            "ago": ma,
            "jun": mj,
        }

    concat_mat = np.column_stack([np.concatenate([oofs[k][0], oofs[k][1]]) for k in keys])
    sp = spearmanr(concat_mat).correlation
    corr_dict = {k1: {k2: round(float(sp[i, j]), 5) for j, k2 in enumerate(keys)} for i, k1 in enumerate(keys)}

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "models": summary_models,
        "spearman_corr_jun_plus_ago": corr_dict,
    }
    (FASE2_DIR / "fase2_oof_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== FASE 2 OOF COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)
    for k, m in summary_models.items():
        print(
            f"  {k:16s} | Dual={m['dual']:.5f} | "
            f"Ago={m['ago']['global']:.5f} (R={m['ago']['recurring']:.5f}, U={m['ago']['unseen']:.5f}) | "
            f"Jun={m['jun']['global']:.5f} (R={m['jun']['recurring']:.5f}, U={m['jun']['unseen']:.5f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
