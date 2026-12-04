"""Fase 4 (Modelo 6): Red Neuronal Tabular (MLPClassifier) sobre exactamente los mismos
5 folds de StratifiedGroupKFold por CLIENT_KEY.

Reglas anti-leakage:
- Clip [p0.1, p99.9], SimpleImputer, QuantileTransformer(normal), StandardScaler y
  OneHotEncoder se ajustan EXCLUSIVAMENTE dentro de cada train_fold (y sobre train_df
  para el refit final; Test nunca participa en ningun fit).
- Soporta sample_weight nativo (w_jul=0.353).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = [
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
    "PEOR_CALIFICACION_RCC_ULT12M",
]
CLEAN_MONTHS = ["2025-05-31", "2025-06-30", "2025-08-31"]


def build_preprocessor(cont_cols: list[str], bin_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    cont_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)),
        ]
    )
    bin_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("cont", cont_pipe, cont_cols),
            ("bin", bin_pipe, bin_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def eval_month_summary(df: pd.DataFrame, preds: np.ndarray) -> dict[str, object]:
    aucs = {}
    for dt in sorted(df["FECHA"].unique()):
        m = df["FECHA"].values == dt
        aucs[dt] = round(float(roc_auc_score(df.loc[m, "TARGET"], preds[m])), 5)
    clean_mean = round(float(np.mean([aucs[m] for m in CLEAN_MONTHS])), 5)
    return {"clean_mean": clean_mean, "month_aucs": aucs}


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    features = list(cfg["features"])
    w_jul = float(cfg["w_jul"])

    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")

    for c in CAT_COLS:
        cats = sorted(train_df[c].astype(str).unique().tolist())
        cat_type = pd.CategoricalDtype(categories=cats, ordered=False)
        train_df[c] = train_df[c].astype(str).astype(cat_type)
        test_df[c] = test_df[c].astype(str).astype(cat_type)

    cat_cols = [c for c in CAT_COLS if c in features]
    num_cols = [c for c in features if c not in cat_cols]
    cont_cols = [c for c in num_cols if train_df[c].nunique(dropna=True) > 10]
    bin_cols = [c for c in num_cols if c not in cont_cols]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df, train_df["TARGET"], groups=train_df["CLIENT_KEY"]))

    mlp_params = dict(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.05,
        batch_size=1024,
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=35,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        tol=1e-4,
    )

    oof = np.zeros(len(train_df), dtype=np.float64)
    print("=== ENTRENANDO MLP TABULAR (5-FOLD GROUPKFOLD, FIT 100% POR FOLD) ===", flush=True)
    for fi, (tr_i, va_i) in enumerate(splits):
        tf = time.time()
        tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
        w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        X_tr = tr_f[features].copy()
        X_va = va_f[features].copy()
        q_low = X_tr[cont_cols].quantile(0.001)
        q_high = X_tr[cont_cols].quantile(0.999)
        X_tr[cont_cols] = X_tr[cont_cols].clip(q_low, q_high, axis=1)
        X_va[cont_cols] = X_va[cont_cols].clip(q_low, q_high, axis=1)

        pre = build_preprocessor(cont_cols, bin_cols, cat_cols)
        X_tr_t = pre.fit_transform(X_tr).astype(np.float32)
        X_va_t = pre.transform(X_va).astype(np.float32)

        mlp = MLPClassifier(**mlp_params, random_state=42 + fi)
        mlp.fit(X_tr_t, tr_f["TARGET"].to_numpy(), sample_weight=w_tr)
        oof[va_i] = mlp.predict_proba(X_va_t)[:, 1]
        print(f"  Fold {fi}: n_iter={mlp.n_iter_} | {time.time() - tf:.1f}s", flush=True)

    summary = eval_month_summary(train_df, oof)
    print(f"  -> MLP OOF clean_mean={summary['clean_mean']:.5f} (Jun={summary['month_aucs']['2025-06-30']:.5f}, Ago={summary['month_aucs']['2025-08-31']:.5f})", flush=True)

    # Full Refit 100% May-Ago con 3 semillas (clip & pre ajustados SOLO en train_df)
    print("\n=== FULL REFIT MLP (3 SEMILLAS SOBRE 100% MAY-AGO) ===", flush=True)
    X_full = train_df[features].copy()
    X_test = test_df[features].copy()
    q_low_f = X_full[cont_cols].quantile(0.001)
    q_high_f = X_full[cont_cols].quantile(0.999)
    X_full[cont_cols] = X_full[cont_cols].clip(q_low_f, q_high_f, axis=1)
    X_test[cont_cols] = X_test[cont_cols].clip(q_low_f, q_high_f, axis=1)

    pre_full = build_preprocessor(cont_cols, bin_cols, cat_cols)
    X_full_t = pre_full.fit_transform(X_full).astype(np.float32)
    X_test_t = pre_full.transform(X_test).astype(np.float32)
    w_full = np.where(train_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)
    y_full = train_df["TARGET"].to_numpy()

    test_preds = np.zeros(len(test_df), dtype=np.float64)
    seeds = [42, 1024, 2026]
    for s in seeds:
        mf = MLPClassifier(**mlp_params, random_state=s)
        mf.fit(X_full_t, y_full, sample_weight=w_full)
        p_s = mf.predict_proba(X_test_t)[:, 1]
        test_preds += p_s / len(seeds)
        print(f"  Seed {s}: n_iter={mf.n_iter_}, mean_prob={p_s.mean():.5f}", flush=True)

    np.save(MODELS_DIR / "oof_mlp.npy", oof)
    np.save(MODELS_DIR / "test_mlp.npy", test_preds)

    res = {"model": "mlp", "seeds": seeds, "seconds": round(time.time() - t0, 1), **summary}
    with open(REPORTS_DIR / "phase4_mlp_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nCompletado en {res['seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
