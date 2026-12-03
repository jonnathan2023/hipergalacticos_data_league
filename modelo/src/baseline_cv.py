"""Fase 2: Validacion cruzada anti-leakage, ablacion por bloques de features
y experimento de pesos (balanceo de clase + peso temporal de julio) con LightGBM base.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = [
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
    "PEOR_CALIFICACION_RCC_ULT12M",
]

IFOREST_FIN_COLS = [
    "INGRESO",
    "SALCAP_TOT_RCC",
    "SALDO_VIGENTE",
    "MONTO_DESEMBOLSADO_ENT",
    "MTOUSO_TARJETA_RCC",
    "SALDO_CONSUMO_PROM_RCC_ULT3M",
    "SALDO_CONVENIO_PROM_RCC_ULT12M",
    "TASA_MAXIMA_ACTUAL_ENT",
    "PLAZO_MIN_ORI_MESES",
    "EDAD",
]

LGB_BASE_PARAMS = {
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
    "random_state": 42,
    "verbose": -1,
}


def compute_intra_month_aucs(df: pd.DataFrame, preds: np.ndarray) -> dict[str, float]:
    """Calcula ROC-AUC por separado dentro de cada mes para evitar sesgo por tasa base."""
    aucs: dict[str, float] = {}
    for dt in sorted(df["FECHA"].unique()):
        m = df["FECHA"].values == dt
        if len(np.unique(df.loc[m, "TARGET"])) == 2:
            aucs[dt] = float(roc_auc_score(df.loc[m, "TARGET"], preds[m]))
    clean_months = [aucs[m] for m in ["2025-05-31", "2025-06-30", "2025-08-31"] if m in aucs]
    aucs["clean_mean"] = float(np.mean(clean_months)) if clean_months else float("nan")
    aucs["all4_mean"] = float(np.mean([aucs[m] for m in sorted(aucs) if m.startswith("2025-")]))
    return aucs


def fit_score_fold_iforest(
    tr_df: pd.DataFrame, va_df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ajusta IsolationForest (raw y log1p) EXCLUSIVAMENTE en tr_df y puntua tr_df y va_df."""
    medians = tr_df[IFOREST_FIN_COLS].median()
    X_tr_raw = tr_df[IFOREST_FIN_COLS].fillna(medians).to_numpy(dtype=np.float32)
    X_va_raw = va_df[IFOREST_FIN_COLS].fillna(medians).to_numpy(dtype=np.float32)

    iso_raw = IsolationForest(
        n_estimators=100, max_samples=256, random_state=42, n_jobs=-1
    ).fit(X_tr_raw)
    s_tr_raw = -iso_raw.score_samples(X_tr_raw)
    s_va_raw = -iso_raw.score_samples(X_va_raw)

    X_tr_log = np.log1p(np.maximum(X_tr_raw, 0.0))
    X_va_log = np.log1p(np.maximum(X_va_raw, 0.0))
    iso_log = IsolationForest(
        n_estimators=100, max_samples=256, random_state=142, n_jobs=-1
    ).fit(X_tr_log)
    s_tr_log = -iso_log.score_samples(X_tr_log)
    s_va_log = -iso_log.score_samples(X_va_log)

    return s_tr_raw, s_va_raw, s_tr_log, s_va_log


def build_sample_weights(
    df: pd.DataFrame, pos_weight_mult: float = 1.0, month_weights: dict[str, float] | None = None
) -> np.ndarray:
    """Construye sample_weight sin modificar filas ni tocar datos de validacion."""
    w = np.ones(len(df), dtype=np.float32)
    if pos_weight_mult != 1.0:
        w = np.where(df["TARGET"].values == 1, pos_weight_mult, 1.0).astype(np.float32)
    if month_weights:
        mw = df["FECHA"].map(month_weights).fillna(1.0).to_numpy(dtype=np.float32)
        w = w * mw
    return w


def train_lgb_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    cat_cols: list[str],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, lgb.LGBMClassifier]:
    params = dict(LGB_BASE_PARAMS)
    params["random_state"] = seed
    model = lgb.LGBMClassifier(**params, n_estimators=1500)
    model.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    p_tr = model.predict_proba(X_tr)[:, 1]
    p_va = model.predict_proba(X_va)[:, 1]
    return p_tr, p_va, model


def evaluate_experiment(
    name: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    splits_gkf: list[tuple[np.ndarray, np.ndarray]],
    use_iforest: bool = False,
    pos_weight_mult: float = 1.0,
    month_weights: dict[str, float] | None = None,
    collect_importance: bool = False,
) -> dict[str, object]:
    """Corre Examen 1 (StratifiedGroupKFold 5-fold) y Examen 2 (OOT Jun y OOT Ago)."""
    t0 = time.time()
    cat_cols = [c for c in CAT_COLS if c in feature_cols]

    # --- EXAMEN 1: StratifiedGroupKFold (5 folds por CLIENT_KEY) ---
    oof_preds = np.zeros(len(df), dtype=np.float64)
    train_aucs: list[float] = []
    best_iters: list[int] = []
    importances = np.zeros(len(feature_cols) + (2 if use_iforest else 0), dtype=np.float64)

    for fold_i, (tr_idx, va_idx) in enumerate(splits_gkf):
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]

        X_tr = tr_df[feature_cols].copy()
        X_va = va_df[feature_cols].copy()

        if use_iforest:
            s_tr_raw, s_va_raw, s_tr_log, s_va_log = fit_score_fold_iforest(tr_df, va_df)
            X_tr["iforest_fin_raw"] = s_tr_raw
            X_va["iforest_fin_raw"] = s_va_raw
            X_tr["iforest_fin_log"] = s_tr_log
            X_va["iforest_fin_log"] = s_va_log

        w_tr = build_sample_weights(tr_df, pos_weight_mult=pos_weight_mult, month_weights=month_weights)
        # Si algun mes tiene peso 0, excluirlo del fit pero manteniendo el fold
        keep_mask = w_tr > 0
        p_tr, p_va, model = train_lgb_fold(
            X_tr.iloc[keep_mask],
            tr_df["TARGET"].to_numpy()[keep_mask],
            w_tr[keep_mask],
            X_va,
            va_df["TARGET"].to_numpy(),
            cat_cols=cat_cols,
            seed=42 + fold_i,
        )
        oof_preds[va_idx] = p_va
        train_aucs.append(float(roc_auc_score(tr_df["TARGET"].to_numpy()[keep_mask], p_tr)))
        best_iters.append(int(model.best_iteration_))
        if collect_importance:
            importances += model.booster_.feature_importance(importance_type="gain") / len(splits_gkf)

    gkf_aucs = compute_intra_month_aucs(df, oof_preds)

    # --- EXAMEN 2A: OOT Junio (May -> Jun) ---
    may_mask = df["FECHA"] == "2025-05-31"
    jun_mask = df["FECHA"] == "2025-06-30"
    tr_j = df[may_mask]
    va_j = df[jun_mask]
    X_tr_j = tr_j[feature_cols].copy()
    X_va_j = va_j[feature_cols].copy()
    if use_iforest:
        s_tr_r, s_va_r, s_tr_l, s_va_l = fit_score_fold_iforest(tr_j, va_j)
        X_tr_j["iforest_fin_raw"] = s_tr_r
        X_va_j["iforest_fin_raw"] = s_va_r
        X_tr_j["iforest_fin_log"] = s_tr_l
        X_va_j["iforest_fin_log"] = s_va_l
    w_tr_j = build_sample_weights(tr_j, pos_weight_mult=pos_weight_mult, month_weights=None)
    _, p_va_j, _ = train_lgb_fold(
        X_tr_j, tr_j["TARGET"].to_numpy(), w_tr_j, X_va_j, va_j["TARGET"].to_numpy(), cat_cols=cat_cols, seed=100
    )
    oot_jun_auc = float(roc_auc_score(va_j["TARGET"], p_va_j))

    # --- EXAMEN 2B: OOT Agosto (May-Jul -> Ago, completo y disjoint) ---
    mj_mask = df["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"])
    ago_mask = df["FECHA"] == "2025-08-31"
    tr_a = df[mj_mask]
    va_a = df[ago_mask]
    X_tr_a = tr_a[feature_cols].copy()
    X_va_a = va_a[feature_cols].copy()
    if use_iforest:
        s_tr_r, s_va_r, s_tr_l, s_va_l = fit_score_fold_iforest(tr_a, va_a)
        X_tr_a["iforest_fin_raw"] = s_tr_r
        X_va_a["iforest_fin_raw"] = s_va_r
        X_tr_a["iforest_fin_log"] = s_tr_l
        X_va_a["iforest_fin_log"] = s_va_l
    w_tr_a = build_sample_weights(tr_a, pos_weight_mult=pos_weight_mult, month_weights=month_weights)
    keep_a = w_tr_a > 0
    _, p_va_a, _ = train_lgb_fold(
        X_tr_a.iloc[keep_a],
        tr_a["TARGET"].to_numpy()[keep_a],
        w_tr_a[keep_a],
        X_va_a,
        va_a["TARGET"].to_numpy(),
        cat_cols=cat_cols,
        seed=200,
    )
    oot_ago_all_auc = float(roc_auc_score(va_a["TARGET"], p_va_a))
    seen_clients = set(tr_a["CLIENT_KEY"].unique())
    disjoint_mask = ~va_a["CLIENT_KEY"].isin(seen_clients).to_numpy()
    oot_ago_disjoint_auc = float(roc_auc_score(va_a["TARGET"].to_numpy()[disjoint_mask], p_va_a[disjoint_mask]))

    elapsed = round(time.time() - t0, 1)
    res: dict[str, object] = {
        "experiment": name,
        "n_features": len(feature_cols) + (2 if use_iforest else 0),
        "pos_weight_mult": pos_weight_mult,
        "month_weights": month_weights or "uniform",
        "gkf_clean_mean_auc": round(gkf_aucs["clean_mean"], 5),
        "gkf_all4_mean_auc": round(gkf_aucs["all4_mean"], 5),
        "gkf_may_auc": round(gkf_aucs["2025-05-31"], 5),
        "gkf_jun_auc": round(gkf_aucs["2025-06-30"], 5),
        "gkf_jul_auc": round(gkf_aucs["2025-07-31"], 5),
        "gkf_ago_auc": round(gkf_aucs["2025-08-31"], 5),
        "gkf_train_auc_mean": round(float(np.mean(train_aucs)), 5),
        "gap_train_minus_clean": round(float(np.mean(train_aucs)) - gkf_aucs["clean_mean"], 5),
        "oot_jun_auc": round(oot_jun_auc, 5),
        "oot_ago_all_auc": round(oot_ago_all_auc, 5),
        "oot_ago_disjoint_auc": round(oot_ago_disjoint_auc, 5),
        "avg_best_iter": round(float(np.mean(best_iters)), 1),
        "seconds": elapsed,
    }
    if collect_importance:
        names = feature_cols + (["iforest_fin_raw", "iforest_fin_log"] if use_iforest else [])
        imp_df = pd.DataFrame({"feature": names, "gain": importances}).sort_values("gain", ascending=False)
        res["top25_importance"] = imp_df.head(25).round(2).to_dict(orient="records")
    return res


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups: dict[str, list[str]] = json.load(f)

    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    # Definir splits fijos de StratifiedGroupKFold(k=5) por CLIENT_KEY
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits_gkf = list(sgkf.split(df, df["TARGET"], groups=df["CLIENT_KEY"]))

    # Verificar 0 solapamiento de CLIENT_KEY en folds
    for i, (tr_i, va_i) in enumerate(splits_gkf):
        overlap = len(set(df["CLIENT_KEY"].iloc[tr_i]) & set(df["CLIENT_KEY"].iloc[va_i]))
        assert overlap == 0, f"Leakage en fold {i}: {overlap} clientes compartidos"

    b0_cols = groups["raw_kept"] + groups["hygiene_new"]
    b1_cols = b0_cols + groups["block1_financial"] + groups["block2_cycle"]
    panel_no_flag = [c for c in groups["block3_panel_deltas"] if c != "has_prev_1m"]
    b3_cols = b1_cols + panel_no_flag

    results: list[dict[str, object]] = []

    print("=== FASE 2A: ABLACION POR BLOQUES DE FEATURES (pesos = 1.0) ===")
    for exp_name, cols, use_iso in [
        ("B0_base_clean", b0_cols, False),
        ("B1_plus_fin_cycle", b1_cols, False),
        ("B2_plus_iforest_fold", b1_cols, True),
        ("B3_plus_panel_deltas", b3_cols, False),
        ("B4_all_blocks", b3_cols, True),
    ]:
        r = evaluate_experiment(exp_name, df, cols, splits_gkf, use_iforest=use_iso)
        results.append(r)
        print(
            f"{exp_name:22s} | GKF_clean={r['gkf_clean_mean_auc']:.5f} "
            f"(Jun={r['gkf_jun_auc']:.5f}, Ago={r['gkf_ago_auc']:.5f}) | "
            f"OOT_Jun={r['oot_jun_auc']:.5f} | OOT_Ago={r['oot_ago_all_auc']:.5f} "
            f"(Disj={r['oot_ago_disjoint_auc']:.5f}) | Gap={r['gap_train_minus_clean']:.5f} | {r['seconds']}s"
        )

    # Elegir ganador de ablacion segun GKF_clean_mean_auc + OOT
    best_ablation = max(results, key=lambda x: (x["gkf_clean_mean_auc"] + x["oot_jun_auc"] + x["oot_ago_all_auc"]) / 3.0)
    win_name = str(best_ablation["experiment"])
    win_use_iso = win_name in ("B2_plus_iforest_fold", "B4_all_blocks")
    win_cols = b0_cols if win_name == "B0_base_clean" else (b3_cols if win_name in ("B3_plus_panel_deltas", "B4_all_blocks") else b1_cols)
    print(f"\n-> Bloque ganador para experimento de pesos: {win_name} ({len(win_cols) + (2 if win_use_iso else 0)} features)")

    print("\n=== FASE 2B: EXPERIMENTO DE PESOS (CLASE + PESO DE JULIO) ===")
    weight_configs = [
        ("W_unif_pos1.0", 1.0, None),
        ("W_pos1.5", 1.5, None),
        ("W_pos2.0", 2.0, None),
        ("W_pos3.75_bal", 3.75, None),
        ("W_jul0.50_pos1.0", 1.0, {"2025-07-31": 0.50}),
        ("W_jul0.25_pos1.0", 1.0, {"2025-07-31": 0.25}),
        ("W_jul0.00_drop_jul", 1.0, {"2025-07-31": 0.0}),
        ("W_recency_jul0.4_pos1.5", 1.5, {"2025-05-31": 0.8, "2025-06-30": 1.0, "2025-07-31": 0.4, "2025-08-31": 1.3}),
    ]

    weight_results: list[dict[str, object]] = []
    for w_name, pw, mw in weight_configs:
        r = evaluate_experiment(
            w_name,
            df,
            win_cols,
            splits_gkf,
            use_iforest=win_use_iso,
            pos_weight_mult=pw,
            month_weights=mw,
            collect_importance=(w_name == "W_unif_pos1.0"),
        )
        weight_results.append(r)
        print(
            f"{w_name:24s} | GKF_clean={r['gkf_clean_mean_auc']:.5f} "
            f"(Jun={r['gkf_jun_auc']:.5f}, Ago={r['gkf_ago_auc']:.5f}) | "
            f"OOT_Jun={r['oot_jun_auc']:.5f} | OOT_Ago={r['oot_ago_all_auc']:.5f} "
            f"(Disj={r['oot_ago_disjoint_auc']:.5f}) | Gap={r['gap_train_minus_clean']:.5f} | {r['seconds']}s"
        )

    all_res = results + weight_results
    summary_cols = [
        "experiment", "n_features", "pos_weight_mult", "gkf_clean_mean_auc",
        "gkf_may_auc", "gkf_jun_auc", "gkf_jul_auc", "gkf_ago_auc",
        "oot_jun_auc", "oot_ago_all_auc", "oot_ago_disjoint_auc",
        "gkf_train_auc_mean", "gap_train_minus_clean", "avg_best_iter", "seconds",
    ]
    pd.DataFrame([{k: r[k] for k in summary_cols} for r in all_res]).to_csv(
        REPORTS_DIR / "baseline_cv_summary.csv", index=False, encoding="utf-8"
    )
    with open(REPORTS_DIR / "baseline_cv_results.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)

    print("\n=== TOP 20 VARIABLES POR GAIN (W_unif_pos1.0) ===")
    top_imp = weight_results[0].get("top25_importance", [])[:20]
    for item in top_imp:
        print(f"{item['feature']:35s} : {item['gain']:.1f}")


if __name__ == "__main__":
    main()
