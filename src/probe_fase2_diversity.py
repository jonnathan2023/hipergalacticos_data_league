"""Fast Phase 2 Diversity Probe (~4-5 min total) on Union-Find Dual CV (Jun + Ago):
1. LGBM LambdaRank (grouped by MONTH_IDX) on winning E1 features
2. Tabular MLP (Quantile-Normal + Missing indicators + OneHot + L2 MLPClassifier)
3. Compact Spline Logistic (top ~36 non-redundant E1 features + OHE + B-Splines)

Measures exact Dual AUCs, Spearman correlations against E1, and marginal blend lift!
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
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer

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
from src.run_fase1_ablations import (  # noqa: E402
    FASE1_DIR,
    apply_lag_dropout,
    fast_auc_from_ranks,
    fast_paired_bootstrap,
)
from src.validation_fase0 import eval_regime_metrics, make_holdout_folds  # noqa: E402

FASE2_DIR = OUTPUTS_DIR / "fase2"

E1_FEATS: list[str] = HYGIENE_BASE_FEATS + BASE_LAG1_FEATS + PROFILE_LINK_FEATS

COMPACT_NUM_FEATS: list[str] = [
    "CARD_TO_PROM_INC_RCC",
    "NROENT_DIR_CONSUMO_RCC_3M",
    "MTOUSO_TARJETA_RCC",
    "PROM_INC_TO_RCC",
    "PROM_INC_TO_INCOME",
    "CARD_SHARE_OF_CONSUMO",
    "AVG_CARD_PER_ENTITY",
    "DESEM_PER_ACTIVE_MONTH",
    "AGE_AT_SF_START",
    "IMPLIED_EXT_SALDO_SOW",
    "TICKET_TO_PROM_INC_RCC",
    "MORTGAGE_OTHER_DEBT_EST",
    "SOW_ENT",
    "RATIOSALDO_RCC_3M",
    "DESEM_FREQ_60M",
    "NROENT_TOT_RCC",
    "INGRESO",
    "EDAD",
    "TASA_MAXIMA_ACTUAL_ENT",
    "TASA_MIN_ENT",
    "MESES_PENDIENTES_MAX",
    "REMAINING_TERM_RATIO",
    "AVANCE_MONTO_MAX",
    "AVANCE_DIFF",
    "SALDO_VIGENTE",
    "SALCAP_TOT_RCC",
    "DTI_RCC",
    "DTI_ENT",
    "SALDO_VIG_TO_MEAN_6M",
    "SALDO_VIG_TO_MEAN_24M",
    "SALDO_COEF_VAR_ENT_ULT6M",
    "PEOR_CALIF_ORD",
    "PEOR_ATRASO_RCC",
    "SALDO_CONVENIO_PROM_RCC_ULT12M",
    "SALDO_CMAC_ENTRE_SALDOTOT",
    "INGRESO_CHANGED",
    "ABS_DELTA_1M_INGRESO",
    "DELTA_1M_MTOUSO_TARJETA_RCC",
    "DELTA_1M_SALDO_VIGENTE",
    "DELTA_1M_RATIOSALDO_RCC_3M",
    "HAS_LAG1",
]


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def run_lgbm_rank_dual(
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    fechas: np.ndarray,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Train LightGBM LambdaRank grouped by calendar month (FECHA) on E1 features."""
    t0 = time.time()
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 250,
        "colsample_bytree": 0.50,
        "subsample": 0.75,
        "subsample_freq": 1,
        "reg_alpha": 5.0,
        "reg_lambda": 35.0,
        "n_jobs": 12,
        "verbose": -1,
    }
    lag_cols = BASE_LAG1_FEATS + PROFILE_LINK_FEATS

    def _fit_holdout(val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], seed_off: int) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_df), -1, dtype=np.int64); pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            # Partition each calendar month into shuffled sub-queries of <= 4,000 rows (LightGBM query limit = 10k)
            rng_q = np.random.default_rng(300 + seed_off + fi)
            m_tr = tr_df.iloc[ti_sub]["MONTH_IDX"].values
            perm = rng_q.permutation(len(ti_sub))
            ti_perm = ti_sub[perm]
            m_perm = m_tr[perm]
            order = np.argsort(m_perm, kind="stable")
            ti_ord = ti_perm[order]
            m_ord = m_perm[order]
            grp_counts: list[int] = []
            for mv in np.unique(m_ord):
                cnt = int((m_ord == mv).sum())
                while cnt > 4000:
                    grp_counts.append(4000)
                    cnt -= 4000
                if cnt > 0:
                    grp_counts.append(cnt)

            X_fold = apply_lag_dropout(tr_df.iloc[ti_ord][E1_FEATS], lag_cols, 0.15, seed=200 + seed_off + fi)
            dtrain = lgb.Dataset(X_fold, label=y_all[ti_ord], group=grp_counts)
            m = lgb.train({**params, "random_state": 42}, dtrain, num_boost_round=650)
            # Map raw rank margin smoothly to (0,1) via sigmoid for clean logit blending
            raw_pred = m.predict(tr_df.iloc[vi_sub][E1_FEATS])
            oof[pos[vi_sub]] = expit(raw_pred)
        return oof

    oa = _fit_holdout(ago_val_idx, ago_folds, 0)
    oj = _fit_holdout(jun_val_idx, jun_folds, 20)
    print(f"  [LGBM_LambdaRank] Ago={fast_auc_from_ranks(y_all[ago_val_idx], oa):.5f} | Jun={fast_auc_from_ranks(y_all[jun_val_idx], oj):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oa, oj


def _prep_nontree_matrices(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    output_dist: str = "normal",
    clip_quantiles: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free fold preprocessing: quantile clipping, median+indicator imputation, quantile scaling, OHE."""
    Xtr_n = df_tr[num_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64, copy=True)
    Xva_n = df_va[num_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64, copy=True)

    if clip_quantiles:
        q_lo = np.nanquantile(Xtr_n, 0.001, axis=0)
        q_hi = np.nanquantile(Xtr_n, 0.999, axis=0)
        Xtr_n = np.clip(Xtr_n, q_lo, q_hi)
        Xva_n = np.clip(Xva_n, q_lo, q_hi)

    imp = SimpleImputer(strategy="median", add_indicator=True)
    Xtr_imp = imp.fit_transform(Xtr_n)
    Xva_imp = imp.transform(Xva_n)

    # Scale continuous part cleanly; keep missing indicators binary (0/1) centered slightly
    n_cont = len(num_cols)
    qt = QuantileTransformer(n_quantiles=500, output_distribution=output_dist, random_state=42)
    Xtr_q = qt.fit_transform(Xtr_imp[:, :n_cont])
    Xva_q = qt.transform(Xva_imp[:, :n_cont])

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    Xtr_c = ohe.fit_transform(df_tr[cat_cols].astype(str))
    Xva_c = ohe.transform(df_va[cat_cols].astype(str))

    Xtr_full = np.hstack([Xtr_q, Xtr_imp[:, n_cont:], Xtr_c]).astype(np.float32)
    Xva_full = np.hstack([Xva_q, Xva_imp[:, n_cont:], Xva_c]).astype(np.float32)
    return Xtr_full, Xva_full


def run_mlp_dual(
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Train tabular MLP (QuantileNormal + indicators + OHE) across Union-Find folds."""
    t0 = time.time()
    cat_cols = [c for c in CAT_COLS if c in E1_FEATS]
    num_cols = [c for c in E1_FEATS if c not in cat_cols]

    def _fit_holdout(tag: str, val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_df), -1, dtype=np.int64); pos[val_idx] = np.arange(len(val_idx))
        for fi, (ti_sub, vi_sub) in enumerate(folds):
            Xtr, Xva = _prep_nontree_matrices(tr_df.iloc[ti_sub], tr_df.iloc[vi_sub], num_cols, cat_cols, output_dist="normal")
            clf = MLPClassifier(
                hidden_layer_sizes=(160, 80),
                activation="relu",
                alpha=0.05,
                batch_size=1024,
                learning_rate_init=1e-3,
                max_iter=25,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=4,
                random_state=42 + fi,
            )
            clf.fit(Xtr, y_all[ti_sub])
            oof[pos[vi_sub]] = clf.predict_proba(Xva)[:, 1]
            print(f"    MLP {tag} fold {fi+1}/5 iters={clf.n_iter_} ({time.time()-t0:.1f}s)", flush=True)
        return oof

    oa = _fit_holdout("Ago", ago_val_idx, ago_folds)
    oj = _fit_holdout("Jun", jun_val_idx, jun_folds)
    print(f"  [MLP_Tabular    ] Ago={fast_auc_from_ranks(y_all[ago_val_idx], oa):.5f} | Jun={fast_auc_from_ranks(y_all[jun_val_idx], oj):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return oa, oj


def run_compact_spline_dual(
    tr_df: pd.DataFrame,
    y_all: np.ndarray,
    ago_val_idx: np.ndarray,
    ago_folds: list[tuple[np.ndarray, np.ndarray]],
    jun_val_idx: np.ndarray,
    jun_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Train compact B-spline Logistic Regression on 41 orthogonalized E1 features."""
    t0 = time.time()
    cat_cols = [c for c in CAT_COLS if c in E1_FEATS]
    num_cols = [c for c in COMPACT_NUM_FEATS if c in tr_df.columns]

    def _fit_holdout(val_idx: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        oof = np.zeros(len(val_idx), dtype=np.float64)
        pos = np.full(len(tr_df), -1, dtype=np.int64); pos[val_idx] = np.arange(len(val_idx))
        for ti_sub, vi_sub in folds:
            Xtr_u, Xva_u = _prep_nontree_matrices(tr_df.iloc[ti_sub], tr_df.iloc[vi_sub], num_cols, cat_cols, output_dist="uniform")
            n_cont = len(num_cols)
            sp = SplineTransformer(n_knots=6, degree=2, include_bias=False)
            Xtr_sp = sp.fit_transform(Xtr_u[:, :n_cont])
            Xva_sp = sp.transform(Xva_u[:, :n_cont])
            Xtr_f = np.hstack([Xtr_sp, Xtr_u[:, n_cont:]])
            Xva_f = np.hstack([Xva_sp, Xva_u[:, n_cont:]])
            lr = LogisticRegression(C=0.05, max_iter=500, solver="lbfgs", random_state=42)
            lr.fit(Xtr_f, y_all[ti_sub])
            oof[pos[vi_sub]] = lr.predict_proba(Xva_f)[:, 1]
        return oof

    oa = _fit_holdout(ago_val_idx, ago_folds)
    oj = _fit_holdout(jun_val_idx, jun_folds)
    print(f"  [Compact_Spline ] Ago={fast_auc_from_ranks(y_all[ago_val_idx], oa):.5f} | Jun={fast_auc_from_ranks(y_all[jun_val_idx], oj):.5f} ({time.time()-t0:.1f}s)", flush=True)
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

    e1_ago = np.load(FASE1_DIR / "oof_ago_E1.npy")
    e1_jun = np.load(FASE1_DIR / "oof_jun_E1.npy")

    print("=== FASE 2 DIVERSITY PROBE ===", flush=True)
    rk_a, rk_j = run_lgbm_rank_dual(tr_f1, y_all, fechas, ago_val_idx, ago_folds, jun_val_idx, jun_folds)
    np.save(FASE2_DIR / "oof_ago_lgbm_rank.npy", rk_a)
    np.save(FASE2_DIR / "oof_jun_lgbm_rank.npy", rk_j)

    mlp_a, mlp_j = run_mlp_dual(tr_f1, y_all, ago_val_idx, ago_folds, jun_val_idx, jun_folds)
    np.save(FASE2_DIR / "oof_ago_mlp.npy", mlp_a)
    np.save(FASE2_DIR / "oof_jun_mlp.npy", mlp_j)

    sp_a, sp_j = run_compact_spline_dual(tr_f1, y_all, ago_val_idx, ago_folds, jun_val_idx, jun_folds)
    np.save(FASE2_DIR / "oof_ago_compact_spline.npy", sp_a)
    np.save(FASE2_DIR / "oof_jun_compact_spline.npy", sp_j)

    # Correlations against E1 LGBM
    models = {
        "E1_LGBM": (e1_ago, e1_jun),
        "LGBM_Rank": (rk_a, rk_j),
        "MLP_Tabular": (mlp_a, mlp_j),
        "Compact_Spline": (sp_a, sp_j),
    }
    corr = {}
    for k, (pa, pj) in models.items():
        c_e1 = spearmanr(np.concatenate([e1_ago, e1_jun]), np.concatenate([pa, pj])).correlation
        ma = eval_regime_metrics(y_ago, pa, ago_hl1)
        mj = eval_regime_metrics(y_jun, pj, jun_hl1)
        corr[k] = {
            "corr_vs_E1": round(float(c_e1), 5),
            "dual": 0.5 * (ma["global"] + mj["global"]),
            "ago": ma,
            "jun": mj,
        }

    # Test quick logit grid blend over these 4 diverse signals on Dual CV
    za, zj = {}, {}
    for k, (pa, pj) in models.items():
        za[k] = to_logit(pa); zj[k] = to_logit(pj)
    best_dual, best_w = -1.0, (1.0, 0.0, 0.0, 0.0)
    for w_rk in [0.0, 0.10, 0.20, 0.30]:
        for w_mlp in [0.0, 0.05, 0.10, 0.15, 0.20]:
            for w_sp in [0.0, 0.05, 0.10]:
                w_e1 = round(1.0 - w_rk - w_mlp - w_sp, 4)
                if w_e1 < 0.4:
                    continue
                ba = w_e1 * za["E1_LGBM"] + w_rk * za["LGBM_Rank"] + w_mlp * za["MLP_Tabular"] + w_sp * za["Compact_Spline"]
                bj = w_e1 * zj["E1_LGBM"] + w_rk * zj["LGBM_Rank"] + w_mlp * zj["MLP_Tabular"] + w_sp * zj["Compact_Spline"]
                d = 0.5 * (fast_auc_from_ranks(y_ago, ba) + fast_auc_from_ranks(y_jun, bj))
                if d > best_dual:
                    best_dual = d
                    best_w = (w_e1, w_rk, w_mlp, w_sp)

    ba_best = best_w[0] * za["E1_LGBM"] + best_w[1] * za["LGBM_Rank"] + best_w[2] * za["MLP_Tabular"] + best_w[3] * za["Compact_Spline"]
    bj_best = best_w[0] * zj["E1_LGBM"] + best_w[1] * zj["LGBM_Rank"] + best_w[2] * zj["MLP_Tabular"] + best_w[3] * zj["Compact_Spline"]
    boot_ago = fast_paired_bootstrap(y_ago, e1_ago, expit(ba_best))
    boot_jun = fast_paired_bootstrap(y_jun, e1_jun, expit(bj_best))

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "components": corr,
        "best_blend_weights_E1_Rank_MLP_Spline": best_w,
        "best_blend_dual": best_dual,
        "best_blend_ago": fast_auc_from_ranks(y_ago, ba_best),
        "best_blend_jun": fast_auc_from_ranks(y_jun, bj_best),
        "bootstrap_vs_E1_ago": boot_ago,
        "bootstrap_vs_E1_jun": boot_jun,
    }
    (FASE2_DIR / "probe_diversity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Probe Summary ({time.time()-t0:.1f}s) ===", flush=True)
    for k, v in corr.items():
        print(f"  {k:16s} | corr_E1={v['corr_vs_E1']:.5f} | Dual={v['dual']:.5f} | Ago={v['ago']['global']:.5f} | Jun={v['jun']['global']:.5f}")
    print(f"  Best blend w={best_w} -> Dual={best_dual:.5f} | Ago={out['best_blend_ago']:.5f} (p={boot_ago['p_one_sided']:.3f}) | Jun={out['best_blend_jun']:.5f} (p={boot_jun['p_one_sided']:.3f})")


if __name__ == "__main__":
    main()
