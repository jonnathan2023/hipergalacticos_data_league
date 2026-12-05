"""Phase 1 Micro-Test (~3-4 min total):
1. Clean 1m events + French amortization residual added directly to winning E1 (`n=118 + 8 = 126`), NO lag2/DiaOrigen.
2. E1 with lag_dropout=0.0 vs 0.15 (check if E1 already preserves Unseen or benefits from 15% dropout).
3. Feature importance audit on E1 (find top drivers & confirm INGRESO_CHANGED gain).
4. Controlled single-parameter beta test for y_{t-1} on clean transitions (May->Jun, Jun->Jul).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, OUTPUTS_DIR, TARGET_COL  # noqa: E402
from src.features_fase1 import (  # noqa: E402
    BASE_LAG1_FEATS,
    HYGIENE_BASE_FEATS,
    PROFILE_LINK_FEATS,
    build_fase1_frames,
)
from src.run_fase1_ablations import (  # noqa: E402
    FASE1_DIR,
    fast_auc_from_ranks,
    fast_paired_bootstrap,
    run_fast_lgb_dual,
)
from src.validation_fase0 import make_holdout_folds  # noqa: E402

CLEAN_1M_AMORT_FEATS: list[str] = [
    "AMORT_FRENCH_RESIDUAL",
    "INTEREST_TO_INCOME",
    "PAID_TO_PENDING_CUO",
    "EVT_CREORI_RESET",
    "EVT_DESEM_JUMP",
    "EVT_CREDITS_JUMP",
    "EVT_BAL_VS_PAYMENT",
    "EXT_DEBT_T1_EXACT",
]


def test_beta_lag_target(
    tr_f1: pd.DataFrame,
    y_all: np.ndarray,
    fechas: np.ndarray,
    ent_arrays: dict[str, np.ndarray],
    feats: list[str],
    params: dict,
) -> dict:
    """Measure single-scalar beta on y_{t-1} over base OOF scores on clean Jun (May->Jun) & Jul (Jun->Jul)."""
    prev_idx = ent_arrays["prev_idx"][: len(tr_f1)]
    client_group = ent_arrays["client_group"]
    gkf = GroupKFold(n_splits=5)

    # Train base score predicting Jun & Jul cleanly out-of-fold (May+Ago -> Jun, May+Ago -> Jul? No: May+Jun+Ago without Jul->Jul!)
    # Cleanest test: 5-fold Client-Disjoint base model trained on May+Ago predicting BOTH Jun (using May y) and Jul (using Jun y)!
    jun_idx = np.flatnonzero(fechas == "2025-06-30")
    jul_idx = np.flatnonzero(fechas == "2025-07-31")
    oof_jun = np.zeros(len(jun_idx), dtype=np.float64)
    oof_jul = np.zeros(len(jul_idx), dtype=np.float64)
    pos_jun = np.full(len(tr_f1), -1, dtype=np.int64); pos_jun[jun_idx] = np.arange(len(jun_idx))
    pos_jul = np.full(len(tr_f1), -1, dtype=np.int64); pos_jul[jul_idx] = np.arange(len(jul_idx))

    for ti, vi in gkf.split(tr_f1, y_all, client_group):
        ti_clean = ti[np.isin(fechas[ti], ["2025-05-31", "2025-08-31"])]
        dtr = lgb.Dataset(tr_f1.iloc[ti_clean][feats], label=y_all[ti_clean])
        m = lgb.train({**params, "random_state": 42}, dtr, num_boost_round=550)
        vi_jun = vi[fechas[vi] == "2025-06-30"]
        vi_jul = vi[fechas[vi] == "2025-07-31"]
        oof_jun[pos_jun[vi_jun]] = m.predict(tr_f1.iloc[vi_jun][feats])
        oof_jul[pos_jul[vi_jul]] = m.predict(tr_f1.iloc[vi_jul][feats])

    # Compute y_{t-1} centered around transition month mean so beta only adjusts recurring vs prior-target
    def _eval_transition(idx_arr: np.ndarray, p_base: np.ndarray, tag: str) -> dict:
        y_curr = y_all[idx_arr]
        p_prev = prev_idx[idx_arr]
        has_p = p_prev != -1
        y_prev = np.where(has_p, y_all[np.maximum(p_prev, 0)].astype(np.float64), np.nan)
        mean_yp = float(np.nanmean(y_prev))
        yp_centered = np.where(has_p, y_prev - mean_yp, 0.0)
        z_base = logit(np.clip(p_base, 1e-6, 1.0 - 1e-6))
        base_auc = fast_auc_from_ranks(y_curr, z_base)
        best_beta, best_auc = 0.0, base_auc
        grid_res = {}
        for beta in [0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50]:
            auc_b = fast_auc_from_ranks(y_curr, z_base + beta * yp_centered)
            grid_res[str(beta)] = round(auc_b, 5)
            if auc_b > best_auc:
                best_auc = auc_b
                best_beta = beta
        print(f"  [Beta y_t-1 {tag}] base={base_auc:.5f} | best_beta={best_beta} -> {best_auc:.5f} (delta={best_auc-base_auc:+.5f})", flush=True)
        return {"base_auc": base_auc, "best_beta": best_beta, "best_auc": best_auc, "delta": best_auc - base_auc, "grid": grid_res}

    return {
        "May_to_Jun": _eval_transition(jun_idx, oof_jun, "May->Jun"),
        "Jun_to_Jul": _eval_transition(jul_idx, oof_jul, "Jun->Jul"),
    }


def main() -> None:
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
    lag_e1_cols = BASE_LAG1_FEATS + [
        "HAS_LAG1", "LINK_SCORE", "INGRESO_CHANGED", "INGRESO_UP_FLAG",
        "DELTA_1M_INGRESO", "ABS_DELTA_1M_INGRESO", "RATIO_1M_INGRESO", "DEMO_CHANGED",
    ]
    lag_1m_cols = lag_e1_cols + [
        "EVT_CREORI_RESET", "EVT_DESEM_JUMP", "EVT_CREDITS_JUMP", "EVT_BAL_VS_PAYMENT", "EXT_DEBT_T1_EXACT"
    ]

    f_e1 = HYGIENE_BASE_FEATS + BASE_LAG1_FEATS + PROFILE_LINK_FEATS
    f_e1_1m = f_e1 + CLEAN_1M_AMORT_FEATS

    e1_ago = np.load(FASE1_DIR / "oof_ago_E1.npy")
    e1_jun = np.load(FASE1_DIR / "oof_jun_E1.npy")
    print(f"Loaded E1 reference: Ago={fast_auc_from_ranks(y_ago, e1_ago):.5f} | Jun={fast_auc_from_ranks(y_jun, e1_jun):.5f}", flush=True)

    # Test 1: E1 with clean 1m events + French amortization
    oa_1m, oj_1m, res_1m = run_fast_lgb_dual(
        "E1_+Clean1M_Amort", tr_f1, y_all, fechas, f_e1_1m, fast_params, 680,
        ago_val_idx, ago_folds, jun_val_idx, jun_folds, ago_hl1, jun_hl1,
        july_weight=1.0, lag_dropout_cols=lag_1m_cols, lag_dropout_rate=0.15,
    )
    np.save(FASE1_DIR / "oof_ago_E1_1m.npy", oa_1m)
    np.save(FASE1_DIR / "oof_jun_E1_1m.npy", oj_1m)

    # Test 2: E1 (or E1_1m) WITHOUT lag_dropout (check if 15% dropout helps or hurts!)
    oa_nd, oj_nd, res_nd = run_fast_lgb_dual(
        "E1_NoDropout", tr_f1, y_all, fechas, f_e1, fast_params, 680,
        ago_val_idx, ago_folds, jun_val_idx, jun_folds, ago_hl1, jun_hl1,
        july_weight=1.0, lag_dropout_cols=None, lag_dropout_rate=0.0,
    )
    np.save(FASE1_DIR / "oof_ago_E1_nd.npy", oa_nd)
    np.save(FASE1_DIR / "oof_jun_E1_nd.npy", oj_nd)

    # Test 3: Quick Feature Importance on May-Jul model of best set
    tr_mj = np.flatnonzero(np.isin(fechas, ["2025-05-31", "2025-06-30", "2025-07-31"]))
    m_imp = lgb.train({**fast_params, "random_state": 42}, lgb.Dataset(tr_f1.iloc[tr_mj][f_e1_1m], label=y_all[tr_mj]), num_boost_round=680)
    imp_df = pd.DataFrame({
        "feature": f_e1_1m,
        "gain": m_imp.feature_importance(importance_type="gain"),
        "split": m_imp.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    print("\nTop 20 gain features (E1 + Clean1M_Amort):", flush=True)
    for _, r in imp_df.head(20).iterrows():
        print(f"  {r['feature']:32s}: gain={r['gain']:10.1f} | splits={int(r['split'])}")
    print("\nNew E1/Clean1M feature ranks:", flush=True)
    new_set = set(PROFILE_LINK_FEATS + CLEAN_1M_AMORT_FEATS)
    for rank, (_, r) in enumerate(imp_df.iterrows(), 1):
        if r["feature"] in new_set:
            print(f"  #{rank:3d} {r['feature']:30s}: gain={r['gain']:10.1f} | splits={int(r['split'])}")

    # Test 4: Beta on y_{t-1}
    print("\n=== Controlled single-scalar beta test for y_{t-1} ===", flush=True)
    use_feats_beta = f_e1_1m if res_1m["dual_mean"] > 0.5 * (fast_auc_from_ranks(y_ago, e1_ago) + fast_auc_from_ranks(y_jun, e1_jun)) else f_e1
    beta_res = test_beta_lag_target(tr_f1, y_all, fechas, ent_arrays, use_feats_beta, fast_params)

    boot = {
        "E1_1m_vs_E1_ago": fast_paired_bootstrap(y_ago, e1_ago, oa_1m),
        "E1_1m_vs_E1_jun": fast_paired_bootstrap(y_jun, e1_jun, oj_1m),
        "E1_nd_vs_E1_ago": fast_paired_bootstrap(y_ago, e1_ago, oa_nd),
        "E1_nd_vs_E1_jun": fast_paired_bootstrap(y_jun, e1_jun, oj_nd),
    }
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "E1_1m": res_1m,
        "E1_NoDropout": res_nd,
        "paired_bootstrap": boot,
        "beta_lag_target": beta_res,
        "top30_gain": imp_df.head(30).to_dict(orient="records"),
    }
    (FASE1_DIR / "fase1_micro_and_beta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCompleted micro-tests + beta check in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
