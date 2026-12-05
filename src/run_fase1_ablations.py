"""Fast paired ablation runner for Phase 1 feature blocks & training regimes.

Runs on the exact Phase 0 Union-Find 5-fold Client-Disjoint CV (Holdouts: August + June)
using fast LightGBM (`lr=0.035`, 650 rounds, 12 threads, ~55-70s per full Dual CV run)
and vectorized bootstrap (~0.8s) so all Phase 1 ablations finish in ~8-10 minutes.

Outputs results incrementally to `outputs/fase1/fase1_ablations.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, OUTPUTS_DIR, TARGET_COL  # noqa: E402
from src.features_fase1 import (  # noqa: E402
    BASE_LAG1_FEATS,
    CALENDAR_DECODED_FEATS,
    DANIEL_BASE_FEATS,
    HYGIENE_BASE_FEATS,
    PANEL_EVENT_FEATS,
    PROFILE_LINK_FEATS,
    TRAJECTORY_AMORT_FEATS,
    build_fase1_frames,
)
from src.validation_fase0 import eval_regime_metrics, make_holdout_folds  # noqa: E402

FASE1_DIR = OUTPUTS_DIR / "fase1"


def fast_auc_from_ranks(y: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney ROC-AUC via scipy rankdata (~5x faster than sklearn)."""
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def fast_paired_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, float]:
    """Vectorized fast paired bootstrap (~0.5s for 300 resamples on 68k rows)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    auc_a = fast_auc_from_ranks(y, p_a)
    auc_b = fast_auc_from_ranks(y, p_b)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        deltas[b] = fast_auc_from_ranks(yb, p_b[idx]) - fast_auc_from_ranks(yb, p_a[idx])
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": float(auc_b - auc_a),
        "ci95_lo": float(np.quantile(deltas, 0.025)),
        "ci95_hi": float(np.quantile(deltas, 0.975)),
        "p_one_sided": float((deltas <= 0.0).mean()),
    }


def apply_lag_dropout(
    X_tr: pd.DataFrame,
    lag_cols: list[str],
    drop_rate: float,
    seed: int,
) -> pd.DataFrame:
    """Mask lag columns to NaN on a random subset of training rows so unified trees preserve Unseen splits."""
    if drop_rate <= 0.0:
        return X_tr
    cols_present = [c for c in lag_cols if c in X_tr.columns]
    if not cols_present:
        return X_tr
    X_out = X_tr.copy()
    rng = np.random.default_rng(seed)
    mask = rng.random(len(X_out)) < drop_rate
    for c in cols_present:
        if c == "HAS_LAG1":
            X_out.loc[mask, c] = 0.0
        else:
            X_out.loc[mask, c] = np.nan
    return X_out


def run_fast_lgb_dual(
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
    ago_hl1: np.ndarray,
    jun_hl1: np.ndarray,
    july_weight: float = 1.0,
    lag_dropout_cols: list[str] | None = None,
    lag_dropout_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run paired 5-fold Union-Find Dual CV (Ago + Jun) with optional july_weight & lag-dropout."""
    t0 = time.time()

    def _fit_holdout(val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], seed_off: int) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_df), -1, dtype=np.int64)
        pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            X_fold = tr_df.iloc[ti_sub][feat_cols]
            if lag_dropout_rate > 0.0 and lag_dropout_cols:
                X_fold = apply_lag_dropout(X_fold, lag_dropout_cols, lag_dropout_rate, seed=100 + seed_off + fi)
            w = None
            if july_weight != 1.0:
                w = np.where(fechas[ti_sub] == "2025-07-31", float(july_weight), 1.0)
            dtrain = lgb.Dataset(X_fold, label=y_all[ti_sub], weight=w)
            m = lgb.train({**params, "random_state": 42}, dtrain, num_boost_round=rounds)
            oof[pos[vi_sub]] = m.predict(tr_df.iloc[vi_sub][feat_cols])
        return oof

    oof_ago = _fit_holdout(ago_val_idx, ago_folds, seed_off=0)
    oof_jun = _fit_holdout(jun_val_idx, jun_folds, seed_off=20)
    ma = eval_regime_metrics(y_all[ago_val_idx], oof_ago, ago_hl1)
    mj = eval_regime_metrics(y_all[jun_val_idx], oof_jun, jun_hl1)
    dual = 0.5 * (ma["global"] + mj["global"])
    elapsed = time.time() - t0
    print(
        f"  [{name:28s}] n={len(feat_cols):3d} | Dual={dual:.5f} | "
        f"Ago={ma['global']:.5f} (R={ma['recurring']:.5f}, U={ma['unseen']:.5f}) | "
        f"Jun={mj['global']:.5f} (R={mj['recurring']:.5f}, U={mj['unseen']:.5f}) ({elapsed:.1f}s)",
        flush=True,
    )
    return oof_ago, oof_jun, {
        "n_features": len(feat_cols),
        "elapsed_sec": round(elapsed, 1),
        "dual_mean": dual,
        "dual_rec": 0.5 * (ma["recurring"] + mj["recurring"]),
        "dual_uns": 0.5 * (ma["unseen"] + mj["unseen"]),
        "ago": ma,
        "jun": mj,
    }


def main() -> None:
    FASE1_DIR.mkdir(parents=True, exist_ok=True)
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

    _, ago_folds_all = make_holdout_folds(fechas, y_all, client_group, "2025-08-31", {"2025-05-31", "2025-06-30", "2025-07-31"})
    _, jun_folds_all = make_holdout_folds(fechas, y_all, client_group, "2025-06-30", {"2025-05-31", "2025-07-31", "2025-08-31"})

    fast_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.035,
        "num_leaves": 35,
        "max_depth": 6,
        "min_child_samples": 220,
        "colsample_bytree": 0.50,
        "subsample": 0.75,
        "subsample_freq": 1,
        "reg_alpha": 5.0,
        "reg_lambda": 25.0,
        "n_jobs": 12,
        "verbose": -1,
    }
    rounds_fast = 680

    lag_all_cols = BASE_LAG1_FEATS + [
        "HAS_LAG1", "LINK_SCORE", "INGRESO_CHANGED", "INGRESO_UP_FLAG",
        "DELTA_1M_INGRESO", "ABS_DELTA_1M_INGRESO", "RATIO_1M_INGRESO", "DEMO_CHANGED",
        "TRAJ_S_TMINUS6", "TRAJ_DELTA_S_T0_T6", "TRAJ_RATIO_S_T0_T6",
        "TRAJ_S_TMINUS12", "TRAJ_DELTA_S_T0_T12",
    ] + PANEL_EVENT_FEATS

    results: dict[str, dict] = {}
    oofs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    print("=== FASE 1 FAST ABLATION LADDER (LGBM lr=0.035, 680r, Dual Union-Find Jun+Ago) ===", flush=True)

    # E0: Unified base with May included + 15% lag-dropout vs Daniel's base features
    f_e0 = DANIEL_BASE_FEATS + BASE_LAG1_FEATS
    oa, oj, res = run_fast_lgb_dual(
        "E0_Unif_DanielFeats", tr_f1, y_all, fechas, f_e0, fast_params, rounds_fast,
        ago_val_idx, ago_folds_all, jun_val_idx, jun_folds_all, ago_hl1, jun_hl1,
        july_weight=1.0, lag_dropout_cols=BASE_LAG1_FEATS, lag_dropout_rate=0.15,
    )
    oofs["E0"] = (oa, oj); results["E0_Unif_DanielFeats"] = res

    # E1: + Hygiene (2 extra categoricals) + Profile/INGRESO_CHANGED/Collision feats
    f_e1 = HYGIENE_BASE_FEATS + BASE_LAG1_FEATS + PROFILE_LINK_FEATS
    oa, oj, res = run_fast_lgb_dual(
        "E1_+Perfil_IngresoChg", tr_f1, y_all, fechas, f_e1, fast_params, rounds_fast,
        ago_val_idx, ago_folds_all, jun_val_idx, jun_folds_all, ago_hl1, jun_hl1,
        july_weight=1.0, lag_dropout_cols=lag_all_cols, lag_dropout_rate=0.15,
    )
    oofs["E1"] = (oa, oj); results["E1_+Perfil_IngresoChg"] = res

    # E2: + Decoded Calendar Day-of-Origination (k/31)
    f_e2 = f_e1 + CALENDAR_DECODED_FEATS
    oa, oj, res = run_fast_lgb_dual(
        "E2_+DiaOrigen_k31", tr_f1, y_all, fechas, f_e2, fast_params, rounds_fast,
        ago_val_idx, ago_folds_all, jun_val_idx, jun_folds_all, ago_hl1, jun_hl1,
        july_weight=1.0, lag_dropout_cols=lag_all_cols, lag_dropout_rate=0.15,
    )
    oofs["E2"] = (oa, oj); results["E2_+DiaOrigen_k31"] = res

    # E3: + Trajectory (active-month scaled m6/m12/m24) + French Amortization residual
    f_e3 = f_e2 + TRAJECTORY_AMORT_FEATS
    oa, oj, res = run_fast_lgb_dual(
        "E3_+Trayec_AmortFranc", tr_f1, y_all, fechas, f_e3, fast_params, rounds_fast,
        ago_val_idx, ago_folds_all, jun_val_idx, jun_folds_all, ago_hl1, jun_hl1,
        july_weight=1.0, lag_dropout_cols=lag_all_cols, lag_dropout_rate=0.15,
    )
    oofs["E3"] = (oa, oj); results["E3_+Trayec_AmortFranc"] = res

    # E4: + Panel Events & fixed <=3m rolling lags (lag2)
    f_e4 = f_e3 + PANEL_EVENT_FEATS
    oa, oj, res = run_fast_lgb_dual(
        "E4_+Eventos_Panel3M", tr_f1, y_all, fechas, f_e4, fast_params, rounds_fast,
        ago_val_idx, ago_folds_all, jun_val_idx, jun_folds_all, ago_hl1, jun_hl1,
        july_weight=1.0, lag_dropout_cols=lag_all_cols, lag_dropout_rate=0.15,
    )
    oofs["E4"] = (oa, oj); results["E4_+Eventos_Panel3M"] = res

    # E5: july_weight sweep on best cumulative set (E4 vs E3 -> pick best Dual so far)
    best_base_k = max(["E1", "E2", "E3", "E4"], key=lambda k: results[[rk for rk in results if rk.startswith(k)][0]]["dual_mean"])
    best_feats = {"E1": f_e1, "E2": f_e2, "E3": f_e3, "E4": f_e4}[best_base_k]
    print(f"\n--- Sweep july_weight on best feature set ({best_base_k}, n={len(best_feats)}) ---", flush=True)
    for jw in [0.70, 0.35, 0.0]:
        tag = f"JW_{str(jw).replace('.', '_')}"
        oa, oj, res = run_fast_lgb_dual(
            f"E5_{tag}", tr_f1, y_all, fechas, best_feats, fast_params, rounds_fast,
            ago_val_idx, ago_folds_all, jun_val_idx, jun_folds_all, ago_hl1, jun_hl1,
            july_weight=jw, lag_dropout_cols=lag_all_cols, lag_dropout_rate=0.15,
        )
        oofs[tag] = (oa, oj); results[f"E5_{tag}"] = res

    # Paired bootstrap checks vs E0 and vs Phase 0 reference (daniel_eq_logit)
    f0_ago = np.load(OUTPUTS_DIR / "fase0" / "oof_ago_new_lgb_blend30_20_50.npy")
    f0_jun = np.load(OUTPUTS_DIR / "fase0" / "oof_jun_new_lgb_blend30_20_50.npy")
    boot = {}
    for step_a, step_b in [("E0", "E1"), ("E1", "E2"), ("E2", "E3"), ("E3", "E4"), ("E0", best_base_k)]:
        boot[f"{step_b}_vs_{step_a}_ago"] = fast_paired_bootstrap(y_ago, oofs[step_a][0], oofs[step_b][0])
        boot[f"{step_b}_vs_{step_a}_jun"] = fast_paired_bootstrap(y_jun, oofs[step_a][1], oofs[step_b][1])
    best_overall_k = max(oofs.keys(), key=lambda k: 0.5 * (fast_auc_from_ranks(y_ago, oofs[k][0]) + fast_auc_from_ranks(y_jun, oofs[k][1])))
    boot[f"{best_overall_k}_vs_F0_lgb_blend_ago"] = fast_paired_bootstrap(y_ago, f0_ago, oofs[best_overall_k][0])
    boot[f"{best_overall_k}_vs_F0_lgb_blend_jun"] = fast_paired_bootstrap(y_jun, f0_jun, oofs[best_overall_k][1])

    for k, (pa, pj) in oofs.items():
        np.save(FASE1_DIR / f"oof_ago_{k}.npy", pa)
        np.save(FASE1_DIR / f"oof_jun_{k}.npy", pj)

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "best_feature_step": best_base_k,
        "best_overall_key": best_overall_k,
        "results": results,
        "paired_bootstrap": boot,
    }
    (FASE1_DIR / "fase1_ablations.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Best step={best_base_k} | Best overall={best_overall_k} ({time.time()-t0:.1f}s) ===", flush=True)
    for k, b in boot.items():
        print(f"  {k:34s}: delta={b['delta']:+.5f} [{b['ci95_lo']:+.5f}, {b['ci95_hi']:+.5f}] p={b['p_one_sided']:.3f}", flush=True)


if __name__ == "__main__":
    main()
