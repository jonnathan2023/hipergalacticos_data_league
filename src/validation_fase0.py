"""Phase 0 Dual Disjoint OOT Validation (Jun + Aug) & Paired Baseline Benchmark.

Evaluates strictly client-disjoint 5-fold CV built from Union-Find `client_group`
clusters across:
  - Holdout A: August 2025 (68,514 rows, 31d) trained on May-Jul / Jun+Jul
  - Holdout B: June 2025   (68,622 rows, 30d) trained on May,Jul,Aug / Jul+Aug
Reports global, Recurring (has_lag1=1), and Unseen (has_lag1=0) AUCs, paired
bootstrap deltas, Spearman residual correlations, and clean baselines comparing
Daniel's old PSEUDO_CLIENT_ID vs the new 1-to-1 entity resolver.

Outputs strictly to `outputs/fase0/` without overwriting original `outputs/`.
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
from scipy.special import expit, logit
from scipy.stats import spearmanr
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
    load_raw_data,
)
from src.entity_resolver import CACHE_DIR, resolve_entities  # noqa: E402
from src.model_lgbm import (  # noqa: E402
    CAT_FEATURES_USED,
    LAG1_FEATURES as LGB_LAG1_FEATURES,
    SELECTED_FEATURES,
    _fit_predict_lgbm_multiseed,
    build_lgbm_features,
)
from src.model_xgb import (  # noqa: E402
    LAG1_DELTA_COLS as XGB_LAG1_DELTA_COLS,
    LAG1_RATIO_COLS as XGB_LAG1_RATIO_COLS,
    PRUNED_LAG1_FEATURES as XGB_LAG1_FEATS,
    PRUNED_MAIN_FEATURES as XGB_MAIN_FEATS,
    add_ohe_cats,
    build_domain_features,
)


def to_logit(p: np.ndarray) -> np.ndarray:
    """Map probabilities into clipped log-odds space."""
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def paired_bootstrap_auc(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap mean delta (B - A), 95% CI, and one-sided p-value (B <= A)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    auc_a = float(roc_auc_score(y, p_a))
    auc_b = float(roc_auc_score(y, p_b))
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            deltas[b] = auc_b - auc_a
            continue
        deltas[b] = roc_auc_score(yb, p_b[idx]) - roc_auc_score(yb, p_a[idx])
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta_b_minus_a": float(auc_b - auc_a),
        "ci95_low": float(np.quantile(deltas, 0.025)),
        "ci95_high": float(np.quantile(deltas, 0.975)),
        "p_one_sided": float((deltas <= 0.0).mean()),
    }


def build_lgbm_lag1_from_prev_idx(df_all: pd.DataFrame, prev_idx: np.ndarray) -> pd.DataFrame:
    """Compute Daniel's exact 12 LightGBM lag1 features using 1-to-1 `prev_idx` links."""
    lag_src_cols = [
        "SALDO_VIGENTE",
        "SOW_ENT",
        "SALCAP_TOT_RCC",
        "NROENT_DIR_CONSUMO_RCC_3M",
        "MTOUSO_TARJETA_RCC",
        "RATIOSALDO_RCC_3M",
        "SALDO_CONSUMO_PROM_RCC_ULT3M",
        "NROENT_USO_TARJ_RCC",
        "AVANCE_MONTO_MAX",
    ]
    valid = prev_idx != -1
    safe_prev = np.maximum(prev_idx, 0)
    cols: dict[str, np.ndarray] = {}
    for c in lag_src_cols:
        curr_v = df_all[c].values
        prev_v = np.where(valid, df_all[c].values[safe_prev], np.nan)
        cols[f"DELTA_1M_{c}"] = curr_v - prev_v

    prev_sv = np.where(valid, df_all["SALDO_VIGENTE"].values[safe_prev], np.nan)
    prev_sr = np.where(valid, df_all["SALCAP_TOT_RCC"].values[safe_prev], np.nan)
    prev_mt = np.where(valid, df_all["MTOUSO_TARJETA_RCC"].values[safe_prev], np.nan)
    cols["RATIO_1M_SALDO_VIGENTE"] = df_all["SALDO_VIGENTE"].values / (prev_sv + 10.0)
    cols["RATIO_1M_SALCAP_TOT_RCC"] = df_all["SALCAP_TOT_RCC"].values / (prev_sr + 10.0)
    cols["RATIO_1M_MTOUSO_TARJ"] = (df_all["MTOUSO_TARJETA_RCC"].values + 10.0) / (prev_mt + 10.0)
    return pd.DataFrame(cols, index=df_all.index)


def build_xgb_frames_with_prev_idx(
    tr_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    prev_idx: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce Daniel's exact XGB domain features while replacing lag1 matching via `prev_idx`."""
    tr, te = clean_base_features(tr_raw, te_raw, cat_mode="str")
    for df in (tr, te):
        df["MESES_VIG_CREORI_MIN"] = np.floor(df["MESES_VIG_CREORI_MIN"])
        df["ANTIGUEDAD_PRIMER_DESEM_ENT"] = np.floor(df["ANTIGUEDAD_PRIMER_DESEM_ENT"])
    tr_dom = build_domain_features(tr)
    te_dom = build_domain_features(te)
    tr_ohe, te_ohe = add_ohe_cats(tr, te, ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA"])
    tr_f = pd.concat([tr, tr_dom, tr_ohe], axis=1)
    te_f = pd.concat([te, te_dom, te_ohe], axis=1)

    n_tr = len(tr_f)
    both = pd.concat([tr_f, te_f], axis=0, ignore_index=True)
    valid = prev_idx != -1
    safe_prev = np.maximum(prev_idx, 0)
    lag_d: dict[str, np.ndarray] = {}
    for c in XGB_LAG1_DELTA_COLS:
        curr_v = both[c].values
        prev_v = np.where(valid, curr_v[safe_prev], np.nan)
        lag_d[f"DELTA1M_{c}"] = np.where(valid, curr_v - prev_v, np.nan).astype(np.float32)
    for c in XGB_LAG1_RATIO_COLS:
        curr_v = both[c].values
        prev_v = np.where(valid, curr_v[safe_prev], np.nan)
        lag_d[f"RATIO1M_{c}"] = np.where(
            valid,
            (curr_v + 1.0) / (np.maximum(prev_v, 0.0) + 1.0),
            np.nan,
        ).astype(np.float32)
    lag_df = pd.DataFrame(lag_d, index=both.index)
    tr_f = pd.concat([tr_f, lag_df.iloc[:n_tr].reset_index(drop=True)], axis=1)
    te_f = pd.concat([te_f, lag_df.iloc[n_tr:].reset_index(drop=True)], axis=1)
    return tr_f, te_f


def eval_regime_metrics(
    y: np.ndarray,
    preds: np.ndarray,
    has_lag1_mask: np.ndarray,
) -> dict[str, float]:
    """Compute Global, Recurring (has_lag1=1), and Unseen (has_lag1=0) AUCs."""
    return {
        "global": float(roc_auc_score(y, preds)),
        "recurring": float(roc_auc_score(y[has_lag1_mask == 1], preds[has_lag1_mask == 1])),
        "unseen": float(roc_auc_score(y[has_lag1_mask == 0], preds[has_lag1_mask == 0])),
    }


def make_holdout_folds(
    fechas: np.ndarray,
    y: np.ndarray,
    client_group: np.ndarray,
    val_month: str,
    train_months: set[str],
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Build strictly client-disjoint 5-fold GroupKFold indices for a target holdout month."""
    val_idx = np.flatnonzero(fechas == val_month)
    gkf = GroupKFold(n_splits=5)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for ti, vi in gkf.split(np.arange(len(y)), y, client_group):
        ti_sub = ti[np.isin(fechas[ti], list(train_months))]
        vi_sub = vi[fechas[vi] == val_month]
        # Verify strictly zero client leakage between fold train and holdout
        assert len(set(client_group[ti_sub]) & set(client_group[vi_sub])) == 0
        splits.append((ti_sub, vi_sub))
    return val_idx, splits


def run_lgb_dual(
    name: str,
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    fechas: np.ndarray,
    feat_cols: list[str],
    params: dict,
    rounds: int,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
    seeds: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Run paired 5-fold Disjoint OOT on both August and June for a LightGBM config."""
    t0 = time.time()
    oof_ago = np.zeros(len(ago_val_idx), dtype=np.float64)
    ago_pos = np.full(len(tr_df), -1, dtype=np.int64)
    ago_pos[ago_val_idx] = np.arange(len(ago_val_idx))
    for ti_sub, vi_sub in ago_folds:
        _, [p_fold] = _fit_predict_lgbm_multiseed(
            tr_df.iloc[ti_sub][feat_cols],
            y_all[ti_sub],
            [tr_df.iloc[vi_sub][feat_cols]],
            params,
            rounds,
            seeds,
        )
        oof_ago[ago_pos[vi_sub]] = p_fold

    oof_jun = np.zeros(len(jun_val_idx), dtype=np.float64)
    jun_pos = np.full(len(tr_df), -1, dtype=np.int64)
    jun_pos[jun_val_idx] = np.arange(len(jun_val_idx))
    for ti_sub, vi_sub in jun_folds:
        _, [p_fold] = _fit_predict_lgbm_multiseed(
            tr_df.iloc[ti_sub][feat_cols],
            y_all[ti_sub],
            [tr_df.iloc[vi_sub][feat_cols]],
            params,
            rounds,
            seeds,
        )
        oof_jun[jun_pos[vi_sub]] = p_fold

    ago_auc = roc_auc_score(y_all[ago_val_idx], oof_ago)
    jun_auc = roc_auc_score(y_all[jun_val_idx], oof_jun)
    print(f"  [{name:15s}] Ago={ago_auc:.5f} | Jun={jun_auc:.5f} | Dual={0.5*(ago_auc+jun_auc):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oof_ago, oof_jun


def run_cb_dual(
    name: str,
    tr_cb: pd.DataFrame,
    y_all: np.ndarray,
    feat_cols: list[str],
    cb_params: dict,
    rounds: int,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Run paired 5-fold Disjoint OOT on both August and June for CatBoost."""
    t0 = time.time()
    cat_cols = [c for c in CAT_FEATURES_USED if c in feat_cols]

    def _run_holdout(tag: str, val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_cb), -1, dtype=np.int64)
        pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            tr_p = Pool(tr_cb.iloc[ti_sub][feat_cols], label=y_all[ti_sub], cat_features=cat_cols)
            va_p = Pool(tr_cb.iloc[vi_sub][feat_cols], cat_features=cat_cols)
            m = CatBoostClassifier(**{**cb_params, "iterations": rounds, "random_seed": 42})
            m.fit(tr_p, verbose=False)
            oof[pos[vi_sub]] = m.predict_proba(va_p)[:, 1]
            print(f"    {name} {tag} fold {fi+1}/5 ({time.time()-t0:.1f}s)", flush=True)
        return oof

    oof_ago = _run_holdout("Ago", ago_val_idx, ago_folds)
    oof_jun = _run_holdout("Jun", jun_val_idx, jun_folds)
    ago_auc = roc_auc_score(y_all[ago_val_idx], oof_ago)
    jun_auc = roc_auc_score(y_all[jun_val_idx], oof_jun)
    print(f"  [{name:15s}] Ago={ago_auc:.5f} | Jun={jun_auc:.5f} | Dual={0.5*(ago_auc+jun_auc):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oof_ago, oof_jun


def run_xgb_dual(
    name: str,
    X_all: pd.DataFrame,
    y_all: np.ndarray,
    xgb_params: dict,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Run paired 5-fold Disjoint OOT on both August and June for XGBoost."""
    t0 = time.time()

    def _run_holdout(val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(X_all), -1, dtype=np.int64)
        pos[val_idx] = np.arange(len(val_idx))
        for ti_sub, vi_sub in folds:
            clf = xgb.XGBClassifier(**xgb_params, random_state=42)
            clf.fit(X_all.iloc[ti_sub], y_all[ti_sub], verbose=False)
            oof[pos[vi_sub]] = clf.predict_proba(X_all.iloc[vi_sub])[:, 1]
        return oof

    oof_ago = _run_holdout(ago_val_idx, ago_folds)
    oof_jun = _run_holdout(jun_val_idx, jun_folds)
    ago_auc = roc_auc_score(y_all[ago_val_idx], oof_ago)
    jun_auc = roc_auc_score(y_all[jun_val_idx], oof_jun)
    print(f"  [{name:15s}] Ago={ago_auc:.5f} | Jun={jun_auc:.5f} | Dual={0.5*(ago_auc+jun_auc):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oof_ago, oof_jun


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    tr_raw, te_raw, _ = load_raw_data()
    tr_str, te_str = clean_base_features(tr_raw, te_raw, cat_mode="str")
    ent_arrays, ent_report = resolve_entities(tr_str, te_str, force_recompute=False)

    n_tr = len(tr_raw)
    prev_idx = ent_arrays["prev_idx"]
    has_lag1_all = ent_arrays["has_lag1"]
    client_group = ent_arrays["client_group"]

    # Build LightGBM exact features (old colliding ID vs new 1-to-1 prev_idx)
    tr_cat, te_cat = clean_base_features(tr_raw, te_raw, cat_mode="category")
    tr_old_lgb, te_old_lgb = build_lgbm_features(tr_cat, te_cat)

    both_lgb_base = pd.concat([tr_old_lgb, te_old_lgb], axis=0, ignore_index=True)
    new_lag_df = build_lgbm_lag1_from_prev_idx(both_lgb_base, prev_idx)
    tr_new_lgb = tr_old_lgb.copy()
    for c in LGB_LAG1_FEATURES:
        tr_new_lgb[c] = new_lag_df.iloc[:n_tr][c].values

    tr_cb = tr_new_lgb.copy()
    for c in CAT_FEATURES_USED:
        tr_cb[c] = tr_cb[c].astype(str)

    tr_xgb, _ = build_xgb_frames_with_prev_idx(tr_raw, te_raw, prev_idx)

    y_all = tr_raw[TARGET_COL].values
    fechas = tr_raw[DATE_COL].values
    ago_val_idx = np.flatnonzero(fechas == "2025-08-31")
    jun_val_idx = np.flatnonzero(fechas == "2025-06-30")
    has_lag1_tr = has_lag1_all[:n_tr]
    ago_hl1 = has_lag1_tr[ago_val_idx]
    jun_hl1 = has_lag1_tr[jun_val_idx]

    # Define paired Union-Find folds for Ago and Jun
    _, ago_folds_main = make_holdout_folds(fechas, y_all, client_group, "2025-08-31", {"2025-05-31", "2025-06-30", "2025-07-31"})
    _, ago_folds_lag1 = make_holdout_folds(fechas, y_all, client_group, "2025-08-31", {"2025-06-30", "2025-07-31"})
    _, jun_folds_main = make_holdout_folds(fechas, y_all, client_group, "2025-06-30", {"2025-05-31", "2025-07-31", "2025-08-31"})
    _, jun_folds_lag1 = make_holdout_folds(fechas, y_all, client_group, "2025-06-30", {"2025-07-31", "2025-08-31"})

    print(
        f"=== FASE 0 DUAL DISJOINT CV BASELINE ===\n"
        f"Ago rows={len(ago_val_idx)} (has_lag1={ago_hl1.mean():.4f}) | "
        f"Jun rows={len(jun_val_idx)} (has_lag1={jun_hl1.mean():.4f}) | "
        f"UnionFind groups={ent_report['n_train_groups']}",
        flush=True,
    )

    base_lgb = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "subsample_freq": 1,
        "n_jobs": 12,
        "verbose": -1,
    }
    lgb_reg_params = {
        **base_lgb,
        "learning_rate": 0.02,
        "num_leaves": 35,
        "max_depth": 6,
        "min_child_samples": 220,
        "colsample_bytree": 0.50,
        "subsample": 0.75,
        "reg_alpha": 5.0,
        "reg_lambda": 25.0,
    }
    lgb_et_params = {
        **base_lgb,
        "learning_rate": 0.035,
        "extra_trees": True,
        "num_leaves": 24,
        "max_depth": 6,
        "min_child_samples": 300,
        "colsample_bytree": 0.65,
        "subsample": 0.80,
        "reg_alpha": 5.0,
        "reg_lambda": 40.0,
    }

    seeds_lgb = [42]

    def _run_cached(key: str, fn) -> tuple[np.ndarray, np.ndarray]:
        p_a = CACHE_DIR / f"oof_ago_{key}.npy"
        p_j = CACHE_DIR / f"oof_jun_{key}.npy"
        if p_a.exists() and p_j.exists():
            oa, oj = np.load(p_a), np.load(p_j)
            ago_auc = roc_auc_score(y_all[ago_val_idx], oa)
            jun_auc = roc_auc_score(y_all[jun_val_idx], oj)
            print(f"  [{key:15s}] (cached) Ago={ago_auc:.5f} | Jun={jun_auc:.5f} | Dual={0.5*(ago_auc+jun_auc):.5f}", flush=True)
            return oa, oj
        oa, oj = fn()
        np.save(p_a, oa)
        np.save(p_j, oj)
        return oa, oj

    oofs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    oofs["lgb_reg"] = _run_cached(
        "lgb_reg",
        lambda: run_lgb_dual(
            "lgb_reg", tr_new_lgb, y_all, fechas, SELECTED_FEATURES, lgb_reg_params, 1200,
            ago_val_idx, ago_folds_main, jun_val_idx, jun_folds_main, seeds_lgb,
        ),
    )
    oofs["old_lgb_lag1"] = _run_cached(
        "old_lgb_lag1",
        lambda: run_lgb_dual(
            "old_lgb_lag1", tr_old_lgb, y_all, fechas, SELECTED_FEATURES + LGB_LAG1_FEATURES, lgb_reg_params, 1100,
            ago_val_idx, ago_folds_lag1, jun_val_idx, jun_folds_lag1, seeds_lgb,
        ),
    )
    oofs["new_lgb_lag1"] = _run_cached(
        "new_lgb_lag1",
        lambda: run_lgb_dual(
            "new_lgb_lag1", tr_new_lgb, y_all, fechas, SELECTED_FEATURES + LGB_LAG1_FEATURES, lgb_reg_params, 1100,
            ago_val_idx, ago_folds_lag1, jun_val_idx, jun_folds_lag1, seeds_lgb,
        ),
    )
    oofs["lgb_et"] = _run_cached(
        "lgb_et",
        lambda: run_lgb_dual(
            "lgb_et", tr_new_lgb, y_all, fechas, SELECTED_FEATURES, lgb_et_params, 1285,
            ago_val_idx, ago_folds_main, jun_val_idx, jun_folds_main, seeds_lgb,
        ),
    )

    xgb_main_params = dict(
        n_estimators=1000, learning_rate=0.03, max_depth=5, min_child_weight=550,
        subsample=0.8, colsample_bytree=0.45, reg_alpha=5.0, reg_lambda=110.0, tree_method="hist", n_jobs=12,
    )
    xgb_lag_params = dict(
        n_estimators=1000, learning_rate=0.02, max_depth=6, min_child_weight=200,
        subsample=0.8, colsample_bytree=0.45, reg_alpha=3.0, reg_lambda=35.0, tree_method="hist", n_jobs=12,
    )
    oofs["xgb_main"] = _run_cached(
        "xgb_main",
        lambda: run_xgb_dual(
            "xgb_main", tr_xgb[XGB_MAIN_FEATS].astype(np.float32), y_all, xgb_main_params,
            ago_val_idx, ago_folds_main, jun_val_idx, jun_folds_main,
        ),
    )
    oofs["xgb_lag1"] = _run_cached(
        "xgb_lag1",
        lambda: run_xgb_dual(
            "xgb_lag1", tr_xgb[XGB_LAG1_FEATS].astype(np.float32), y_all, xgb_lag_params,
            ago_val_idx, ago_folds_lag1, jun_val_idx, jun_folds_lag1,
        ),
    )

    cb_params = {
        "depth": 6,
        "learning_rate": 0.04,
        "l2_leaf_reg": 15.0,
        "random_strength": 1.5,
        "subsample": 0.8,
        "rsm": 0.7,
        "one_hot_max_size": 16,
        "border_count": 128,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "thread_count": 12,
    }
    oofs["cb_mj"] = _run_cached(
        "cb_mj",
        lambda: run_cb_dual(
            "cb_mj", tr_cb, y_all, SELECTED_FEATURES, cb_params, 1050,
            ago_val_idx, ago_folds_main, jun_val_idx, jun_folds_main,
        ),
    )
    oofs["cb_lag1"] = _run_cached(
        "cb_lag1",
        lambda: run_cb_dual(
            "cb_lag1", tr_cb, y_all, SELECTED_FEATURES + LGB_LAG1_FEATURES, cb_params, 1050,
            ago_val_idx, ago_folds_lag1, jun_val_idx, jun_folds_lag1,
        ),
    )

    # Derived blends (matching Daniel's family structure)
    oofs["old_lgb_blend40_60"] = (
        0.40 * oofs["lgb_reg"][0] + 0.60 * oofs["old_lgb_lag1"][0],
        0.40 * oofs["lgb_reg"][1] + 0.60 * oofs["old_lgb_lag1"][1],
    )
    oofs["new_lgb_blend40_60"] = (
        0.40 * oofs["lgb_reg"][0] + 0.60 * oofs["new_lgb_lag1"][0],
        0.40 * oofs["lgb_reg"][1] + 0.60 * oofs["new_lgb_lag1"][1],
    )
    oofs["new_lgb_blend30_20_50"] = (
        0.30 * oofs["lgb_reg"][0] + 0.20 * oofs["lgb_et"][0] + 0.50 * oofs["new_lgb_lag1"][0],
        0.30 * oofs["lgb_reg"][1] + 0.20 * oofs["lgb_et"][1] + 0.50 * oofs["new_lgb_lag1"][1],
    )
    oofs["cb_blend"] = (
        0.35 * oofs["cb_mj"][0] + 0.65 * oofs["cb_lag1"][0],
        0.35 * oofs["cb_mj"][1] + 0.65 * oofs["cb_lag1"][1],
    )
    oofs["daniel_eq_logit"] = (
        expit(
            0.81 * to_logit(oofs["new_lgb_blend40_60"][0])
            + 0.04 * to_logit(oofs["cb_blend"][0])
            + 0.15 * to_logit(oofs["xgb_lag1"][0])
        ),
        expit(
            0.81 * to_logit(oofs["new_lgb_blend40_60"][1])
            + 0.04 * to_logit(oofs["cb_blend"][1])
            + 0.15 * to_logit(oofs["xgb_lag1"][1])
        ),
    )

    # Metrics summary per model
    y_ago = y_all[ago_val_idx]
    y_jun = y_all[jun_val_idx]
    model_metrics = {}
    for k, (pa, pj) in oofs.items():
        ma = eval_regime_metrics(y_ago, pa, ago_hl1)
        mj = eval_regime_metrics(y_jun, pj, jun_hl1)
        model_metrics[k] = {
            "ago": ma,
            "jun": mj,
            "dual_mean_global": 0.5 * (ma["global"] + mj["global"]),
            "dual_mean_recurring": 0.5 * (ma["recurring"] + mj["recurring"]),
            "dual_mean_unseen": 0.5 * (ma["unseen"] + mj["unseen"]),
        }

    # Paired bootstrap comparisons
    boot_checks = {
        "new_lgb_lag1_vs_old_ago": paired_bootstrap_auc(y_ago, oofs["old_lgb_lag1"][0], oofs["new_lgb_lag1"][0]),
        "new_lgb_lag1_vs_old_jun": paired_bootstrap_auc(y_jun, oofs["old_lgb_lag1"][1], oofs["new_lgb_lag1"][1]),
        "new_lgb_blend_vs_old_ago": paired_bootstrap_auc(y_ago, oofs["old_lgb_blend40_60"][0], oofs["new_lgb_blend40_60"][0]),
        "new_lgb_blend_vs_old_jun": paired_bootstrap_auc(y_jun, oofs["old_lgb_blend40_60"][1], oofs["new_lgb_blend40_60"][1]),
        "daniel_eq_vs_new_lgb_blend_ago": paired_bootstrap_auc(y_ago, oofs["new_lgb_blend40_60"][0], oofs["daniel_eq_logit"][0]),
        "daniel_eq_vs_new_lgb_blend_jun": paired_bootstrap_auc(y_jun, oofs["new_lgb_blend40_60"][1], oofs["daniel_eq_logit"][1]),
    }

    # Spearman correlation matrix across core families on concatenated Jun + Ago
    corr_keys = ["lgb_reg", "new_lgb_lag1", "lgb_et", "cb_mj", "cb_lag1", "xgb_main", "xgb_lag1"]
    concat_mat = np.column_stack([np.concatenate([oofs[k][0], oofs[k][1]]) for k in corr_keys])
    sp_corr = spearmanr(concat_mat).correlation
    corr_dict = {
        k: {k2: round(float(sp_corr[i, j]), 5) for j, k2 in enumerate(corr_keys)}
        for i, k in enumerate(corr_keys)
    }

    # Save OOF arrays for Phase 1+ paired comparisons
    for k, (pa, pj) in oofs.items():
        np.save(CACHE_DIR / f"oof_ago_{k}.npy", pa)
        np.save(CACHE_DIR / f"oof_jun_{k}.npy", pj)

    out_summary = {
        "elapsed_sec": round(time.time() - t_start, 2),
        "entity_resolution": ent_report,
        "models": model_metrics,
        "paired_bootstrap": boot_checks,
        "spearman_corr_jun_plus_ago": corr_dict,
    }
    (CACHE_DIR / "fase0_baseline_metrics.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    print("\n=== FASE 0 FINAL SCOREBOARD (Dual Union-Find Client-Disjoint CV) ===")
    for k, m in model_metrics.items():
        print(
            f"  {k:22s} | Dual={m['dual_mean_global']:.5f} | "
            f"Ago={m['ago']['global']:.5f} (Rec={m['ago']['recurring']:.5f}, Uns={m['ago']['unseen']:.5f}) | "
            f"Jun={m['jun']['global']:.5f} (Rec={m['jun']['recurring']:.5f}, Uns={m['jun']['unseen']:.5f})"
        )
    print("\n=== Paired Bootstrap (delta = B - A) ===")
    for cname, res in boot_checks.items():
        print(
            f"  {cname:32s}: delta={res['delta_b_minus_a']:+.5f} "
            f"[{res['ci95_low']:+.5f}, {res['ci95_high']:+.5f}] p={res['p_one_sided']:.4f}"
        )
    print(f"\nCompleted in {time.time() - t_start:.1f}s. Saved to {CACHE_DIR}")


if __name__ == "__main__":
    main()
