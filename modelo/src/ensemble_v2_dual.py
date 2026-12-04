"""Paso 3 & 4 v2 Final: Evaluacion Nested GroupKFold del Ensamble Dual Tri-Familia
y generacion verificada de modelo/submissions/sub_v2_dual_ensemble.csv.

Arquitectura Dual sin fugas:
- Para filas SIN mes previo (has_prev_1m == False): mezcla solo Generalistas (lgbm_gen, catboost_gen, xgb_gen).
- Para filas CON mes previo (has_prev_1m == True): combina Generalistas + Especialistas (lgbm_spec, catboost_spec, xgb_spec).
- Verifica alineacion de intercepto entre Gen (May-Ago) y Spec (Jun-Ago) exclusivamente en Train OOF.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PROC_DIR = ROOT / "modelo" / "processed_v2"
MODELS_DIR = ROOT / "modelo" / "models_v2"
REPORTS_DIR = ROOT / "modelo" / "reports"
SUB_DIR = ROOT / "modelo" / "submissions"

CLEAN_ALL = ["2025-05-31", "2025-06-30", "2025-08-31"]
CLEAN_JJ = ["2025-06-30", "2025-08-31"]
GEN_MODELS = ["lgbm_gen", "catboost_gen", "xgb_gen"]
SPEC_MODELS = ["lgbm_spec", "catboost_spec", "xgb_spec"]


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def to_rank(p: np.ndarray) -> np.ndarray:
    return (rankdata(p) - 0.5) / len(p)


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a)
    b = np.sort(b)
    g = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, g, side="right") / len(a) - np.searchsorted(b, g, side="right") / len(b))))


def eval_preds(df: pd.DataFrame, preds: np.ndarray, seen_ago_mask: np.ndarray) -> dict[str, object]:
    y = df["TARGET"].to_numpy()
    fechas = df["FECHA"].values
    aucs = {}
    for dt in sorted(df["FECHA"].unique()):
        m = fechas == dt
        if np.isnan(preds[m]).any():
            continue
        aucs[dt] = round(float(roc_auc_score(y[m], preds[m])), 5)
    ago_m = fechas == "2025-08-31"
    ago_seen = ago_m & seen_ago_mask
    ago_disj = ago_m & (~seen_ago_mask)
    clean_months = CLEAN_ALL if "2025-05-31" in aucs else CLEAN_JJ
    return {
        "clean_mean": round(float(np.mean([aucs[m] for m in clean_months])), 5),
        "month_aucs": aucs,
        "ago_seen": round(float(roc_auc_score(y[ago_seen], preds[ago_seen])), 5),
        "ago_disj": round(float(roc_auc_score(y[ago_disj], preds[ago_disj])), 5),
    }


def fit_reg_weights(
    X_mat: np.ndarray, y: np.ndarray, fechas: np.ndarray, eval_months: list[str], prior_w: np.ndarray, l2_reg: float = 0.002
) -> np.ndarray:
    k = X_mat.shape[1]
    masks = [fechas == dt for dt in eval_months if np.sum(fechas == dt) > 100 and len(np.unique(y[fechas == dt])) == 2]

    def loss(raw_w: np.ndarray) -> float:
        e = np.exp(raw_w - np.max(raw_w))
        w = e / np.sum(e)
        pred = X_mat @ w
        aucs = [roc_auc_score(y[m], pred[m]) for m in masks]
        return -float(np.mean(aucs)) + l2_reg * float(np.sum((w - prior_w) ** 2))

    init_x = np.log(np.maximum(prior_w, 1e-4))
    res = minimize(loss, init_x, method="Nelder-Mead", options={"maxiter": 500})
    e = np.exp(res.x - np.max(res.x))
    return e / np.sum(e)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")
    plantilla = pd.read_csv(DATA_DIR / "plantilla_envio.csv", low_memory=False)

    all_models = GEN_MODELS + SPEC_MODELS
    oof = {m: np.load(MODELS_DIR / f"oof_{m}.npy") for m in all_models}
    test = {m: np.load(MODELS_DIR / f"test_{m}.npy") for m in all_models}

    fechas = train_df["FECHA"].values
    y_all = train_df["TARGET"].to_numpy()
    m_vals = train_df["m_idx"].to_numpy()
    ck_vals = train_df["CLIENT_KEY"].to_numpy()

    # has_prev_1m causal exacto por CLIENT_KEY v2 en m_idx - 1
    keys_by_m = {mi: set(train_df.loc[train_df["m_idx"] == mi, "CLIENT_KEY"].unique()) for mi in [0, 1, 2, 3]}
    has_prev1_tr = np.zeros(len(train_df), dtype=bool)
    for i in range(len(train_df)):
        if m_vals[i] > 0:
            has_prev1_tr[i] = ck_vals[i] in keys_by_m[m_vals[i] - 1]
    has_prev1_te = test_df["CLIENT_KEY"].isin(keys_by_m[3]).to_numpy()

    seen_mj = set(train_df.loc[train_df["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"]), "CLIENT_KEY"].unique())
    seen_ago_mask = train_df["CLIENT_KEY"].isin(seen_mj).to_numpy()

    print(f"has_prev_1m rates -> Jun={has_prev1_tr[fechas=='2025-06-30'].mean():.4f} | Ago={has_prev1_tr[fechas=='2025-08-31'].mean():.4f} | Sep={has_prev1_te.mean():.4f}")

    print("\n=== 1. RESULTADOS INDIVIDUALES V2 ===")
    indiv = {}
    for m in all_models:
        r = eval_preds(train_df, oof[m], seen_ago_mask)
        indiv[m] = r
        print(f"  {m:15s} | clean={r['clean_mean']:.5f} | Ago={r['month_aucs']['2025-08-31']:.5f} (Seen={r['ago_seen']:.5f}, Disj={r['ago_disj']:.5f}) | {r['month_aucs']}")

    # Correlaciones en Junio+Agosto
    jj_m = np.isin(fechas, ["2025-06-30", "2025-08-31"])
    rank_df = pd.DataFrame({m: to_rank(oof[m][jj_m]) for m in all_models})
    print("\n=== 2. CORRELACION DE RANGOS (JUN + AGO) ===")
    print(rank_df.corr().round(4).to_string())

    # Matrices en Logit
    lg_oof_gen = np.column_stack([to_logit(oof[m]) for m in GEN_MODELS])
    lg_test_gen = np.column_stack([to_logit(test[m]) for m in GEN_MODELS])
    lg_oof_spec = np.column_stack([to_logit(np.where(np.isnan(oof[m]), 0.5, oof[m])) for m in SPEC_MODELS])
    lg_test_spec = np.column_stack([to_logit(test[m]) for m in SPEC_MODELS])

    grp_codes, _ = pd.factorize(train_df["CLIENT_KEY"])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df[["TARGET"]], y_all, groups=grp_codes))

    ensembles: dict[str, dict[str, object]] = {}

    # A) Baselines fijos sin optimizacion de pesos
    w_fam = np.array([0.45, 0.33, 0.22])  # LGBM, CatBoost, XGBoost
    g_oof_fixed = lg_oof_gen @ w_fam
    g_te_fixed = lg_test_gen @ w_fam
    s_oof_fixed = lg_oof_spec @ w_fam
    s_te_fixed = lg_test_spec @ w_fam

    # A1: Generalistas puros Tri-Familia
    ensembles["Tri_Gen_Only"] = {
        **eval_preds(train_df, expit(g_oof_fixed), seen_ago_mask),
        "test_pred": expit(g_te_fixed),
    }

    # A2: Routed LGBM Only (para comparar contra paso 1)
    lg_lgb_g, lg_lgb_s = to_logit(oof["lgbm_gen"]), to_logit(np.where(np.isnan(oof["lgbm_spec"]), 0.5, oof["lgbm_spec"]))
    te_lgb_g, te_lgb_s = to_logit(test["lgbm_gen"]), to_logit(test["lgbm_spec"])
    ensembles["Routed_LGBM_Only"] = {
        **eval_preds(train_df, np.where(has_prev1_tr, expit(0.40 * lg_lgb_g + 0.60 * lg_lgb_s), expit(lg_lgb_g)), seen_ago_mask),
        "test_pred": np.where(has_prev1_te, expit(0.40 * te_lgb_g + 0.60 * te_lgb_s), expit(te_lgb_g)),
    }

    # A3/A4: Routed Tri-Familia Fijo (40/60 y 35/65) raw logit vs intercept-aligned logit
    # Intercept shift en Jun+Ago dentro de has_prev1_tr (evaluado en Nested CV para cero fuga!)
    for tag, w_g_ratio in [("40_60", 0.40), ("35_65", 0.35)]:
        w_s_ratio = 1.0 - w_g_ratio
        # Raw logit
        oof_raw = np.where(has_prev1_tr, expit(w_g_ratio * g_oof_fixed + w_s_ratio * s_oof_fixed), expit(g_oof_fixed))
        te_raw = np.where(has_prev1_te, expit(w_g_ratio * g_te_fixed + w_s_ratio * s_te_fixed), expit(g_te_fixed))
        ensembles[f"Routed_Tri_Fixed_{tag}_Raw"] = {
            **eval_preds(train_df, oof_raw, seen_ago_mask),
            "test_pred": te_raw,
        }

        # Mean-logit-aligned por fold (ajusta diferencia media de intercepto Spec - Gen en Jun+Ago de tr_fold)
        oof_aln = np.zeros(len(train_df))
        shifts = []
        for tr_i, va_i in splits:
            tr_jj = tr_i[np.isin(fechas[tr_i], CLEAN_JJ) & has_prev1_tr[tr_i]]
            shift = float(np.mean(s_oof_fixed[tr_jj] - g_oof_fixed[tr_jj]))
            shifts.append(shift)
            s_va_adj = s_oof_fixed[va_i] - shift
            oof_aln[va_i] = np.where(has_prev1_tr[va_i], expit(w_g_ratio * g_oof_fixed[va_i] + w_s_ratio * s_va_adj), expit(g_oof_fixed[va_i]))
        full_jj = np.isin(fechas, CLEAN_JJ) & has_prev1_tr
        full_shift = float(np.mean(s_oof_fixed[full_jj] - g_oof_fixed[full_jj]))
        te_aln = np.where(has_prev1_te, expit(w_g_ratio * g_te_fixed + w_s_ratio * (s_te_fixed - full_shift)), expit(g_te_fixed))
        ensembles[f"Routed_Tri_Fixed_{tag}_Aligned"] = {
            **eval_preds(train_df, oof_aln, seen_ago_mask),
            "shift_mean": round(full_shift, 5),
            "test_pred": te_aln,
        }

    # B) Nested GroupKFold CV pesos regularizados L2 (separa optimizacion en No-Prev1 [3 Gen] y Prev1 [6 Gen+Spec])
    prior_no = np.array([0.45, 0.30, 0.25])
    prior_yes = np.array([0.16, 0.12, 0.08, 0.30, 0.20, 0.14])  # 36% Gen + 64% Spec

    lg_oof_all6 = np.column_stack([lg_oof_gen, lg_oof_spec])
    lg_test_all6 = np.column_stack([lg_test_gen, lg_test_spec])

    for align_mode in [False, True]:
        nested_oof = np.zeros(len(train_df))
        w_no_list, w_yes_list, shift_vecs = [], [], []
        for tr_i, va_i in splits:
            # 1) Pesos para No-Prev1 (solo 3 Gen en meses limpios)
            tr_no = tr_i[(~has_prev1_tr[tr_i]) | (fechas[tr_i] == "2025-05-31")]
            w_no = fit_reg_weights(lg_oof_gen[tr_no], y_all[tr_no], fechas[tr_no], CLEAN_ALL, prior_no, l2_reg=0.002)
            w_no_list.append(w_no)

            # 2) Pesos para Prev1 (6 Gen+Spec en Jun+Ago)
            tr_yes = tr_i[has_prev1_tr[tr_i] & np.isin(fechas[tr_i], CLEAN_JJ)]
            X_tr_yes = lg_oof_all6[tr_yes].copy()
            X_va_all6 = lg_oof_all6[va_i].copy()
            if align_mode:
                base_g = float(np.mean(lg_oof_gen[tr_yes] @ prior_no))
                sv = np.array([float(np.mean(lg_oof_all6[tr_yes, j])) - base_g for j in range(6)])
                # Alinear solo las 3 columnas Spec respecto a las 3 columnas Gen medias
                gen_mean_tr = np.mean(lg_oof_gen[tr_yes], axis=0)
                spec_mean_tr = np.mean(lg_oof_spec[tr_yes], axis=0)
                spec_delta = spec_mean_tr - np.mean(gen_mean_tr)
                X_tr_yes[:, 3:] -= spec_delta
                X_va_all6[:, 3:] -= spec_delta
                shift_vecs.append(spec_delta)

            w_yes = fit_reg_weights(X_tr_yes, y_all[tr_yes], fechas[tr_yes], CLEAN_JJ, prior_yes, l2_reg=0.002)
            w_yes_list.append(w_yes)

            p_va_no = expit(lg_oof_gen[va_i] @ w_no)
            p_va_yes = expit(X_va_all6 @ w_yes)
            nested_oof[va_i] = np.where(has_prev1_tr[va_i], p_va_yes, p_va_no)

        w_no_mean = np.mean(w_no_list, axis=0); w_no_mean /= np.sum(w_no_mean)
        w_yes_mean = np.mean(w_yes_list, axis=0); w_yes_mean /= np.sum(w_yes_mean)
        X_te_all6 = lg_test_all6.copy()
        if align_mode:
            full_yes = has_prev1_tr & np.isin(fechas, CLEAN_JJ)
            full_delta = np.mean(lg_oof_spec[full_yes], axis=0) - np.mean(np.mean(lg_oof_gen[full_yes], axis=0))
            X_te_all6[:, 3:] -= full_delta

        te_pred = np.where(has_prev1_te, expit(X_te_all6 @ w_yes_mean), expit(lg_test_gen @ w_no_mean))
        label = "Nested_Tri_Routed_Aligned" if align_mode else "Nested_Tri_Routed_Raw"
        ensembles[label] = {
            **eval_preds(train_df, nested_oof, seen_ago_mask),
            "weights_no_prev1": {GEN_MODELS[i]: round(float(w_no_mean[i]), 4) for i in range(3)},
            "weights_prev1": {all_models[i]: round(float(w_yes_mean[i]), 4) for i in range(6)},
            "test_pred": te_pred,
        }

    print("\n=== 3. COMPARACION DE ENSAMBLES DUALES V2 ===")
    for ename, er in ensembles.items():
        print(
            f"  {ename:30s} | clean={er['clean_mean']:.5f} | Jun={er['month_aucs']['2025-06-30']:.5f} "
            f"| Ago={er['month_aucs']['2025-08-31']:.5f} (Seen={er['ago_seen']:.5f}, Disj={er['ago_disj']:.5f})"
        )

    best_name = max(ensembles, key=lambda k: (ensembles[k]["clean_mean"] + ensembles[k]["month_aucs"]["2025-08-31"]) / 2.0)
    best_ens = ensembles[best_name]
    print(f"\n-> Mejor ensamble v2: {best_name} (clean={best_ens['clean_mean']:.5f}, Ago={best_ens['month_aucs']['2025-08-31']:.5f})")

    final_preds = best_ens["test_pred"]
    sub = pd.DataFrame({"ID_REGISTRO": test_df["ID_REGISTRO"].values, "PROBABILIDAD": np.round(final_preds, 8)})
    assert len(sub) == len(plantilla)
    assert (sub["ID_REGISTRO"].values == plantilla["ID_REGISTRO"].values).all()
    assert not sub["PROBABILIDAD"].isna().any()
    assert np.isfinite(sub["PROBABILIDAD"].values).all()
    assert (sub["PROBABILIDAD"] > 0.0).all() and (sub["PROBABILIDAD"] < 1.0).all()

    sub_path = SUB_DIR / "sub_v2_dual_ensemble.csv"
    sub.to_csv(sub_path, index=False, encoding="utf-8")

    # Comparar distribucion Test vs sub_phase4_ensemble.csv y vs Ago OOF
    old_sub = pd.read_csv(SUB_DIR / "sub_phase4_ensemble.csv")
    ks_vs_v1 = ks_statistic(final_preds, old_sub["PROBABILIDAD"].to_numpy())

    clean_ens_rep = {k: {kk: vv for kk, vv in v.items() if kk != "test_pred"} for k, v in ensembles.items()}
    report = {
        "individual_models": indiv,
        "rank_correlations_jun_ago": rank_df.corr().round(4).to_dict(),
        "ensembles": clean_ens_rep,
        "best_ensemble": best_name,
        "submission_file": str(sub_path),
        "rows": int(len(sub)),
        "exact_match_plantilla": True,
        "test_stats": {
            "min": round(float(sub["PROBABILIDAD"].min()), 6),
            "p10": round(float(sub["PROBABILIDAD"].quantile(0.10)), 6),
            "p50": round(float(sub["PROBABILIDAD"].median()), 6),
            "mean": round(float(sub["PROBABILIDAD"].mean()), 6),
            "p90": round(float(sub["PROBABILIDAD"].quantile(0.90)), 6),
            "max": round(float(sub["PROBABILIDAD"].max()), 6),
            "std": round(float(sub["PROBABILIDAD"].std()), 6),
        },
        "ks_vs_v1_phase4_ensemble": round(ks_vs_v1, 5),
    }
    with open(REPORTS_DIR / "v2_dual_ensemble_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSubmission guardada en {sub_path}")
    print(json.dumps({k: report[k] for k in ["best_ensemble", "test_stats", "ks_vs_v1_phase4_ensemble"]}, indent=2))


if __name__ == "__main__":
    main()
