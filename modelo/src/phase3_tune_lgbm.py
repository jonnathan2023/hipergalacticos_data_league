"""Fase 3: Comparacion limpia de deltas, ajuste acotado con Optuna sobre Train_Base
(May-Jul) y auditoria final contra el Juez Virgen (Agosto OOT + Junio OOT).

REGLAS ANTI-LEAKAGE:
- Agosto (2025-08-31) NO se usa ni para comparar features ni para Optuna.
- Early stopping usa metric='auc' nativo de LightGBM evaluado SOLO sobre las filas
  de May y Jun del val_fold (misma tasa base ~18.2%, cero sesgo de julio y velocidad C++).
- Optuna optimiza exclusivamente el AUC promedio intra-mes (0.5*May + 0.5*Jun) en
  StratifiedGroupKFold por CLIENT_KEY.
- Agosto queda intacto como juez final externo, mas auditoria multi-semilla.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
optuna.logging.set_verbosity(optuna.logging.WARNING)


ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed"
REPORTS_DIR = ROOT / "modelo" / "reports"
MODELS_DIR = ROOT / "modelo" / "models"

CAT_COLS = [
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
    "PEOR_CALIFICACION_RCC_ULT12M",
]

CORE_5_DELTAS = [
    "d1_SALCAP_TOT_RCC",
    "d1_SALCAP_PCT",
    "d1_SALDO_VIGENTE",
    "d1_MTOUSO_TARJETA_RCC",
    "d1_SOW_ENT",
]

BASE_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": -1,
    "verbose": -1,
}


def compute_month_aucs(df: pd.DataFrame, preds: np.ndarray, months: list[str]) -> dict[str, float]:
    aucs: dict[str, float] = {}
    for dt in months:
        m = df["FECHA"].values == dt
        if np.any(m) and len(np.unique(df.loc[m, "TARGET"])) == 2:
            aucs[dt] = float(roc_auc_score(df.loc[m, "TARGET"], preds[m]))
    return aucs


def run_gkf_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, object],
    w_jul: float,
    eval_months: tuple[str, ...],
    seed: int = 42,
    n_estimators: int = 1200,
    es_rounds: int = 40,
) -> dict[str, object]:
    """Ejecuta StratifiedGroupKFold sin fuga midiendo AUC intra-mes y brecha Train-Val."""
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    oof = np.zeros(len(df), dtype=np.float64)
    train_aucs: list[float] = []
    best_iters: list[int] = []
    gain_imp = np.zeros(len(feature_cols), dtype=np.float64)
    eval_set_months = set(eval_months)

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]
        X_tr = tr_df[feature_cols]
        y_tr = tr_df["TARGET"].to_numpy()
        X_va = va_df[feature_cols]
        y_va = va_df["TARGET"].to_numpy()

        # Early stopping nativo en C++ evaluado SOLO sobre meses limpios del val_fold
        va_clean_mask = va_df["FECHA"].isin(eval_set_months).to_numpy()
        X_va_es = X_va.iloc[va_clean_mask]
        y_va_es = y_va[va_clean_mask]

        w_tr = np.where(tr_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        p = dict(params)
        p["random_state"] = seed + fold_i
        model = lgb.LGBMClassifier(**p, n_estimators=n_estimators)
        model.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(X_va_es, y_va_es)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        p_tr = model.predict_proba(X_tr)[:, 1]
        p_va = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = p_va

        tr_m_aucs = compute_month_aucs(tr_df, p_tr, list(eval_months))
        train_aucs.append(float(np.mean(list(tr_m_aucs.values()))))
        best_iters.append(int(model.best_iteration_))
        gain_imp += model.booster_.feature_importance(importance_type="gain") / len(splits)

    val_m_aucs = compute_month_aucs(df, oof, sorted(df["FECHA"].unique()))
    clean_score = float(np.mean([val_m_aucs[m] for m in eval_months if m in val_m_aucs]))
    train_mean = float(np.mean(train_aucs))

    return {
        "clean_intra_auc": round(clean_score, 5),
        "month_aucs": {k: round(v, 5) for k, v in val_m_aucs.items()},
        "train_clean_auc": round(train_mean, 5),
        "gap": round(train_mean - clean_score, 5),
        "median_best_iter": int(np.median(best_iters)),
        "mean_best_iter": round(float(np.mean(best_iters)), 1),
        "gain_importance": gain_imp,
    }


def evaluate_oot_models(
    train_base: pd.DataFrame,
    val_ago: pd.DataFrame,
    feature_cols: list[str],
    splits_3m: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, object],
    w_jul: float,
    seeds: list[int],
) -> dict[str, object]:
    """Evalua en los jueces externos OOT Junio y Juez Virgen Agosto (5-fold bagging vs full refit)."""
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    ago_bag_preds = np.zeros(len(val_ago), dtype=np.float64)
    best_iters_all: list[int] = []

    X_ago = val_ago[feature_cols]
    y_ago = val_ago["TARGET"].to_numpy()
    seen_clients = set(train_base["CLIENT_KEY"].unique())
    disjoint_mask = ~val_ago["CLIENT_KEY"].isin(seen_clients).to_numpy()

    for s in seeds:
        for fold_i, (tr_idx, va_idx) in enumerate(splits_3m):
            tr_df = train_base.iloc[tr_idx]
            va_df = train_base.iloc[va_idx]
            va_clean_mask = va_df["FECHA"].isin(["2025-05-31", "2025-06-30"]).to_numpy()
            w_tr = np.where(tr_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

            p = dict(params)
            p["random_state"] = s + fold_i
            m = lgb.LGBMClassifier(**p, n_estimators=1500)
            m.fit(
                tr_df[feature_cols],
                tr_df["TARGET"].to_numpy(),
                sample_weight=w_tr,
                eval_set=[(va_df[feature_cols].iloc[va_clean_mask], va_df["TARGET"].to_numpy()[va_clean_mask])],
                categorical_feature=cat_cols,
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            best_iters_all.append(int(m.best_iteration_))
            ago_bag_preds += m.predict_proba(X_ago)[:, 1] / (len(seeds) * len(splits_3m))

    med_iter = int(np.median(best_iters_all))
    refit_trees = max(50, int(round(med_iter * 1.1)))

    # Full Refit en May-Jul con refit_trees fijo (sin mirar Ago)
    ago_refit_preds = np.zeros(len(val_ago), dtype=np.float64)
    w_full = np.where(train_base["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
    for s in seeds:
        p = dict(params)
        p["random_state"] = s + 999
        m_full = lgb.LGBMClassifier(**p, n_estimators=refit_trees)
        m_full.fit(
            train_base[feature_cols],
            train_base["TARGET"].to_numpy(),
            sample_weight=w_full,
            categorical_feature=cat_cols,
        )
        ago_refit_preds += m_full.predict_proba(X_ago)[:, 1] / len(seeds)

    # OOT Junio limpio (May -> Jun) con numero de arboles fijo proporcional
    may_df = train_base[train_base["FECHA"] == "2025-05-31"]
    jun_df = train_base[train_base["FECHA"] == "2025-06-30"]
    jun_trees = max(50, int(round(med_iter * 0.75)))
    jun_preds = np.zeros(len(jun_df), dtype=np.float64)
    for s in seeds:
        p = dict(params)
        p["random_state"] = s + 555
        m_j = lgb.LGBMClassifier(**p, n_estimators=jun_trees)
        m_j.fit(may_df[feature_cols], may_df["TARGET"].to_numpy(), categorical_feature=cat_cols)
        jun_preds += m_j.predict_proba(jun_df[feature_cols])[:, 1] / len(seeds)

    return {
        "median_best_iter_5fold": med_iter,
        "refit_trees": refit_trees,
        "oot_jun_fixed_auc": round(float(roc_auc_score(jun_df["TARGET"], jun_preds)), 5),
        "oot_ago_bag_all_auc": round(float(roc_auc_score(y_ago, ago_bag_preds)), 5),
        "oot_ago_bag_disj_auc": round(float(roc_auc_score(y_ago[disjoint_mask], ago_bag_preds[disjoint_mask])), 5),
        "oot_ago_refit_all_auc": round(float(roc_auc_score(y_ago, ago_refit_preds)), 5),
        "oot_ago_refit_disj_auc": round(float(roc_auc_score(y_ago[disjoint_mask], ago_refit_preds[disjoint_mask])), 5),
    }


def main() -> None:
    t_start = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups: dict[str, list[str]] = json.load(f)

    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train_base = df[df["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"])].reset_index(drop=True)
    val_ago = df[df["FECHA"] == "2025-08-31"].reset_index(drop=True)

    sgkf5_3m = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits5_3m = list(sgkf5_3m.split(train_base, train_base["TARGET"], groups=train_base["CLIENT_KEY"]))

    sgkf3_3m = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=123)
    splits3_3m = list(sgkf3_3m.split(train_base, train_base["TARGET"], groups=train_base["CLIENT_KEY"]))

    sgkf5_4m = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits5_4m = list(sgkf5_4m.split(df, df["TARGET"], groups=df["CLIENT_KEY"]))

    b1_cols = groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"] + groups["block2_cycle"]
    b1_5d_cols = b1_cols + CORE_5_DELTAS
    b1_all_d_cols = b1_cols + [c for c in groups["block3_panel_deltas"] if c != "has_prev_1m"]

    print("=== PASO 3.1: COMPARACION DE DELTAS EN TRAIN_BASE (May-Jul, 5-fold GKF, w_jul=0.50) ===", flush=True)
    feat_candidates = [
        ("B1_puro", b1_cols),
        ("B1_plus_5_core_deltas", b1_5d_cols),
        ("B1_plus_10_deltas", b1_all_d_cols),
    ]
    step1_res = {}
    for fname, cols in feat_candidates:
        r = run_gkf_cv(
            train_base, cols, splits5_3m, BASE_PARAMS, w_jul=0.50,
            eval_months=("2025-05-31", "2025-06-30"), seed=42
        )
        step1_res[fname] = {k: v for k, v in r.items() if k != "gain_importance"}
        print(
            f"{fname:24s} ({len(cols):2d} cols) | MayJun_AUC={r['clean_intra_auc']:.5f} "
            f"(May={r['month_aucs']['2025-05-31']:.5f}, Jun={r['month_aucs']['2025-06-30']:.5f}) "
            f"| Gap={r['gap']:.5f} | Iter={r['median_best_iter']}",
            flush=True,
        )

    best_feat_name = max(step1_res, key=lambda k: step1_res[k]["clean_intra_auc"])
    chosen_cols = dict(feat_candidates)[best_feat_name]
    print(f"-> Ganador en Train_Base: {best_feat_name} ({len(chosen_cols)} cols)", flush=True)

    print("\n=== PASO 3.2: OPTUNA ACOTADO EN TRAIN_BASE (20 trials, 3-fold GKF, objetivo May+Jun) ===", flush=True)
    def objective(trial: optuna.Trial) -> float:
        t_tr = time.time()
        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "learning_rate": 0.04,
            "num_leaves": trial.suggest_int("num_leaves", 15, 55),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 150, 600),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 25.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 30.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.4),
            "n_jobs": -1,
            "verbose": -1,
        }
        w_jul = trial.suggest_float("w_jul", 0.35, 0.75)
        r = run_gkf_cv(
            train_base,
            chosen_cols,
            splits3_3m,
            params,
            w_jul=w_jul,
            eval_months=("2025-05-31", "2025-06-30"),
            seed=42,
            n_estimators=1000,
            es_rounds=35,
        )
        trial.set_user_attr("gap", r["gap"])
        trial.set_user_attr("median_iter", r["median_best_iter"])
        print(
            f"  Trial {trial.number:2d} | MayJun={r['clean_intra_auc']:.5f} | Gap={r['gap']:.5f} "
            f"| leaves={params['num_leaves']:2d} depth={params['max_depth']} min_child={params['min_child_samples']:3d} "
            f"w_jul={w_jul:.2f} | iter={r['median_best_iter']} | {time.time()-t_tr:.1f}s",
            flush=True,
        )
        return float(r["clean_intra_auc"])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=20)

    sorted_trials = sorted(study.trials, key=lambda t: t.value or 0.0, reverse=True)
    top_candidates = [("baseline_phase2", BASE_PARAMS, 0.50)]
    for idx_t, t in enumerate(sorted_trials[:3], start=1):
        p = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "learning_rate": 0.025,  # probar aprendizaje mas fino para el candidato ganador
            "n_jobs": -1,
            "verbose": -1,
            "subsample_freq": 1,
        }
        for k, v in t.params.items():
            if k != "w_jul":
                p[k] = v
        top_candidates.append((f"optuna_top{idx_t}_t{t.number}_lr025", p, float(t.params["w_jul"])))

    print("\n=== VALIDACION 5-FOLD EN TRAIN_BASE (Top 3 Optuna con lr=0.025 vs Baseline) ===", flush=True)
    cand_5f_res = {}
    for cname, p, wj in top_candidates:
        r5 = run_gkf_cv(
            train_base, chosen_cols, splits5_3m, p, w_jul=wj,
            eval_months=("2025-05-31", "2025-06-30"), seed=42, n_estimators=2000, es_rounds=60
        )
        cand_5f_res[cname] = {
            "params": p,
            "w_jul": round(wj, 4),
            **{k: v for k, v in r5.items() if k != "gain_importance"},
        }
        print(
            f"{cname:26s} | w_jul={wj:.3f} | MayJun_5F={r5['clean_intra_auc']:.5f} "
            f"(May={r5['month_aucs']['2025-05-31']:.5f}, Jun={r5['month_aucs']['2025-06-30']:.5f}) "
            f"| Gap={r5['gap']:.5f} | Iter={r5['median_best_iter']}",
            flush=True,
        )

    best_cand_name = max(cand_5f_res, key=lambda k: cand_5f_res[k]["clean_intra_auc"])
    best_cfg = cand_5f_res[best_cand_name]
    print(f"-> Mejor configuracion en Train_Base 5-Fold: {best_cand_name}", flush=True)

    print("\n=== PASO 3.3: AUDITORIA FINAL EN JUEZ VIRGEN (AGOSTO OOT + JUNIO OOT + 4-MESES GKF, 3 SEMILLAS) ===", flush=True)
    seeds = [42, 1024, 2026]
    final_comparison = {}
    for label, p, wj in [
        ("Baseline_Phase2", BASE_PARAMS, 0.50),
        (f"Tuned_{best_cand_name}", best_cfg["params"], best_cfg["w_jul"]),
    ]:
        oot_res = evaluate_oot_models(train_base, val_ago, chosen_cols, splits5_3m, p, wj, seeds=seeds)
        gkf4_aucs = []
        gkf4_gaps = []
        gkf4_jun = []
        gkf4_ago = []
        gain_acc = np.zeros(len(chosen_cols), dtype=np.float64)
        for s in seeds:
            r4 = run_gkf_cv(
                df, chosen_cols, splits5_4m, p, w_jul=wj,
                eval_months=("2025-05-31", "2025-06-30", "2025-08-31"), seed=s, n_estimators=2000, es_rounds=60
            )
            gkf4_aucs.append(r4["clean_intra_auc"])
            gkf4_gaps.append(r4["gap"])
            gkf4_jun.append(r4["month_aucs"]["2025-06-30"])
            gkf4_ago.append(r4["month_aucs"]["2025-08-31"])
            gain_acc += r4["gain_importance"] / len(seeds)

        imp_df = pd.DataFrame({"feature": chosen_cols, "gain": gain_acc}).sort_values("gain", ascending=False)
        final_comparison[label] = {
            "w_jul": wj,
            "gkf_4m_clean_mean_3seeds": round(float(np.mean(gkf4_aucs)), 5),
            "gkf_4m_jun_mean_3seeds": round(float(np.mean(gkf4_jun)), 5),
            "gkf_4m_ago_mean_3seeds": round(float(np.mean(gkf4_ago)), 5),
            "gkf_4m_gap_3seeds": round(float(np.mean(gkf4_gaps)), 5),
            **oot_res,
            "top20_gain": imp_df.head(20).round(2).to_dict(orient="records"),
        }
        print(
            f"\n[{label}]\n"
            f"  4M GKF clean (3 seeds): {final_comparison[label]['gkf_4m_clean_mean_3seeds']:.5f} "
            f"(Jun={final_comparison[label]['gkf_4m_jun_mean_3seeds']:.5f}, "
            f"Ago={final_comparison[label]['gkf_4m_ago_mean_3seeds']:.5f}) | "
            f"Gap={final_comparison[label]['gkf_4m_gap_3seeds']:.5f}\n"
            f"  OOT Jun (fixed trees):  {oot_res['oot_jun_fixed_auc']:.5f}\n"
            f"  JUEZ VIRGEN Ago Bag:    {oot_res['oot_ago_bag_all_auc']:.5f} (Disj={oot_res['oot_ago_bag_disj_auc']:.5f})\n"
            f"  JUEZ VIRGEN Ago Refit:  {oot_res['oot_ago_refit_all_auc']:.5f} (Disj={oot_res['oot_ago_refit_disj_auc']:.5f})",
            flush=True,
        )

    out_payload = {
        "chosen_feature_set": best_feat_name,
        "n_features": len(chosen_cols),
        "chosen_features": chosen_cols,
        "step1_delta_comparison_train_base": step1_res,
        "step2_top_candidates_5fold_train_base": cand_5f_res,
        "step3_final_virgin_audit": final_comparison,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(REPORTS_DIR / "phase3_tune_results.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2, ensure_ascii=False)

    with open(MODELS_DIR / "lgbm_phase3_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "winner_label": best_cand_name,
                "params": best_cfg["params"],
                "w_jul": best_cfg["w_jul"],
                "features": chosen_cols,
                "refit_trees_3m": final_comparison[f"Tuned_{best_cand_name}"]["refit_trees"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nCompletado en {out_payload['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
