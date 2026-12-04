"""Carta 1: Evaluacion rapida y sin data leakage de 3 mejoras sobre el benchmark actual (99 cols):
1. Trayectoria causal 2-3 meses (roll3_mean, d2_*, diff_vs_roll3) sin usar TARGET ni Test.
2. Target Encoding Out-of-Fold suavizado (nested GroupKFold interno por CLIENT_KEY).
3. Peso de recencia temporal hacia los meses recientes (sin tocar Test).

Todo corre SOLO sobre entrenamiento.csv (May-Ago). Septiembre (prueba.csv) NO se toca.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")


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


def add_3m_causal_panel_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Agrega historia causal de 2-3 meses hacia atras (t, t-1, t-2) por CLIENT_KEY."""
    src_cols = [
        "SALCAP_TOT_RCC",
        "MTOUSO_TARJETA_RCC",
        "SOW_ENT",
        "SALDO_VIGENTE",
        "NROENT_TOT_RCC",
        "RATIOSALDO_RCC_3M",
        "TASA_MAXIMA_ACTUAL_ENT",
    ]

    p1 = df[["CLIENT_KEY", "m_idx"] + src_cols].copy()
    p1["m_idx"] = p1["m_idx"] + 1
    p1 = p1.rename(columns={c: f"{c}__p1" for c in src_cols})

    p2 = df[["CLIENT_KEY", "m_idx"] + src_cols].copy()
    p2["m_idx"] = p2["m_idx"] + 2
    p2 = p2.rename(columns={c: f"{c}__p2" for c in src_cols})

    m = df.merge(p1, on=["CLIENT_KEY", "m_idx"], how="left", validate="one_to_one")
    m = m.merge(p2, on=["CLIENT_KEY", "m_idx"], how="left", validate="one_to_one")

    new_cols: list[str] = []
    for c in src_cols:
        c1 = f"{c}__p1"
        c2 = f"{c}__p2"
        # Promedio movil causal sobre los meses disponibles hasta t (sin fugas futuras)
        vals = np.vstack([m[c].to_numpy(dtype=float), m[c1].to_numpy(dtype=float), m[c2].to_numpy(dtype=float)])
        cnt = np.sum(~np.isnan(vals), axis=0)
        roll3 = np.nanmean(vals, axis=0)
        m[f"roll3_mean_{c}"] = roll3
        # Desviacion respecto al promedio previo (t-1, t-2) solo cuando existe historia previa
        prev_vals = np.vstack([m[c1].to_numpy(dtype=float), m[c2].to_numpy(dtype=float)])
        prev_cnt = np.sum(~np.isnan(prev_vals), axis=0)
        prev_mean = np.where(prev_cnt > 0, np.nanmean(prev_vals, axis=0), np.nan)
        m[f"diff_vs_prev2m_{c}"] = m[c] - prev_mean
        m[f"d2_{c}"] = m[c] - m[c2]
        new_cols.extend([f"roll3_mean_{c}", f"diff_vs_prev2m_{c}", f"d2_{c}"])

    # Eliminar columnas auxiliares __p1 y __p2
    drop_aux = [f"{c}__p1" for c in src_cols] + [f"{c}__p2" for c in src_cols]
    m = m.drop(columns=drop_aux)
    return m, new_cols


def build_te_interaction_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Construye llaves categoricas de negocio para Target Encoding OOF."""
    keys = pd.DataFrame(index=df.index)
    keys["te_civ_viv"] = df["ESTADO_CIVIL"].astype(str) + "|" + df["TIPO_VIVIENDA"].astype(str)
    keys["te_edu_gen"] = df["NIVEL_EDUCATIVO"].astype(str) + "|" + df["GENERO"].astype(str)
    keys["te_sow_tarj_fin"] = (
        df["ES_EXCLUSIVO_SOW100"].astype(str)
        + "|"
        + df["tiene_tarjeta_rcc"].astype(str)
        + "|"
        + df["PROX_FIN_CREDITO_3M"].astype(str)
    )
    keys["te_calif_conv"] = df["PEOR_CALIFICACION_RCC_ULT12M"].astype(str) + "|" + df["tiene_convenio_rcc"].astype(str)
    edad_bin = pd.cut(df["EDAD"], bins=[0, 26, 36, 46, 56, 120], labels=["18_26", "27_36", "37_46", "47_56", "57p"])
    sow_bin = pd.cut(df["SOW_ENT"], bins=[-1, 25, 60, 99.9, 101], labels=["lt25", "25_60", "60_99", "100"])
    keys["te_edad_sow"] = edad_bin.astype(str) + "|" + sow_bin.astype(str)
    return keys


def compute_oof_target_encoding(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    tr_keys: pd.DataFrame,
    va_keys: pd.DataFrame,
    w_tr: np.ndarray,
    smoothing: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula TE suavizado con inner GroupKFold dentro de tr_df (cero fuga de TARGET)."""
    y_tr = tr_df["TARGET"].to_numpy(dtype=np.float64)
    w = w_tr.astype(np.float64)
    global_mean = float(np.sum(w * y_tr) / np.sum(w))

    inner_gkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=77)
    inner_splits = list(inner_gkf.split(tr_df, tr_df["TARGET"], groups=tr_df["CLIENT_KEY"]))

    tr_encoded = pd.DataFrame(index=tr_df.index)
    va_encoded = pd.DataFrame(index=va_df.index)

    for col in tr_keys.columns:
        tr_out = np.full(len(tr_df), global_mean, dtype=np.float32)
        s_tr = tr_keys[col].to_numpy()
        for in_tr, in_va in inner_splits:
            tmp = pd.DataFrame({"k": s_tr[in_tr], "wy": w[in_tr] * y_tr[in_tr], "w": w[in_tr]})
            agg = tmp.groupby("k", observed=False)[["wy", "w"]].sum()
            te_map = (agg["wy"] + smoothing * global_mean) / (agg["w"] + smoothing)
            tr_out[in_va] = pd.Series(s_tr[in_va]).map(te_map).fillna(global_mean).to_numpy(dtype=np.float32)

        # Para val_fold ajustar sobre todo tr_df (cero fuga hacia val)
        tmp_full = pd.DataFrame({"k": s_tr, "wy": w * y_tr, "w": w})
        agg_full = tmp_full.groupby("k", observed=False)[["wy", "w"]].sum()
        te_full_map = (agg_full["wy"] + smoothing * global_mean) / (agg_full["w"] + smoothing)
        va_out = va_keys[col].map(te_full_map).fillna(global_mean).to_numpy(dtype=np.float32)

        tr_encoded[f"{col}_te"] = tr_out
        va_encoded[f"{col}_te"] = va_out

    return tr_encoded, va_encoded


def run_eval(
    label: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    splits4: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, object],
    month_weights: dict[str, float],
    use_te: bool = False,
    te_keys_all: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Evalua en 4M GKF y OOT Agosto (Train May-Jul -> Ago) con lr=0.04 para comparacion rapida."""
    t0 = time.time()
    p_fast = dict(params)
    p_fast["learning_rate"] = 0.04

    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    eval_months = {"2025-05-31", "2025-06-30", "2025-08-31"}

    oof = np.zeros(len(df), dtype=np.float64)
    tr_aucs = []
    iters = []

    for fi, (tr_i, va_i) in enumerate(splits4):
        tr_f = df.iloc[tr_i]
        va_f = df.iloc[va_i]
        X_tr = tr_f[feature_cols].copy()
        X_va = va_f[feature_cols].copy()
        w_tr = tr_f["FECHA"].map(month_weights).fillna(1.0).to_numpy(dtype=np.float32)

        if use_te and te_keys_all is not None:
            tr_te, va_te = compute_oof_target_encoding(
                tr_f, va_f, te_keys_all.iloc[tr_i], te_keys_all.iloc[va_i], w_tr, smoothing=100.0
            )
            for tc in tr_te.columns:
                X_tr[tc] = tr_te[tc].values
                X_va[tc] = va_te[tc].values

        va_cl = va_f["FECHA"].isin(eval_months).to_numpy()
        p = dict(p_fast)
        p["random_state"] = 42 + fi
        m = lgb.LGBMClassifier(**p, n_estimators=1400)
        m.fit(
            X_tr,
            tr_f["TARGET"].to_numpy(),
            sample_weight=w_tr,
            eval_set=[(X_va.iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        p_tr = m.predict_proba(X_tr)[:, 1]
        p_va = m.predict_proba(X_va)[:, 1]
        oof[va_i] = p_va
        iters.append(int(m.best_iteration_))

        tr_m = [
            roc_auc_score(tr_f.loc[tr_f["FECHA"] == dt, "TARGET"], p_tr[tr_f["FECHA"].values == dt])
            for dt in sorted(eval_months)
        ]
        tr_aucs.append(float(np.mean(tr_m)))

    m_aucs = {}
    for dt in sorted(df["FECHA"].unique()):
        msk = df["FECHA"].values == dt
        m_aucs[dt] = round(float(roc_auc_score(df.loc[msk, "TARGET"], oof[msk])), 5)
    clean_mean = round(float(np.mean([m_aucs[m] for m in sorted(eval_months)])), 5)
    gap = round(float(np.mean(tr_aucs)) - clean_mean, 5)

    # OOT Agosto (May-Jul -> Ago) con med_iter * 0.95 (sin mirar Ago para parar!)
    mj_mask = df["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"])
    ago_mask = df["FECHA"] == "2025-08-31"
    tr_a = df[mj_mask]
    va_a = df[ago_mask]
    X_tr_a = tr_a[feature_cols].copy()
    X_va_a = va_a[feature_cols].copy()
    w_tr_a = tr_a["FECHA"].map(month_weights).fillna(1.0).to_numpy(dtype=np.float32)

    if use_te and te_keys_all is not None:
        tr_te_a, va_te_a = compute_oof_target_encoding(
            tr_a, va_a, te_keys_all[mj_mask], te_keys_all[ago_mask], w_tr_a, smoothing=100.0
        )
        for tc in tr_te_a.columns:
            X_tr_a[tc] = tr_te_a[tc].values
            X_va_a[tc] = va_te_a[tc].values

    oot_trees = max(50, int(round(np.median(iters) * 0.95)))
    p_oot = dict(p_fast)
    p_oot["random_state"] = 1024
    m_oot = lgb.LGBMClassifier(**p_oot, n_estimators=oot_trees)
    m_oot.fit(X_tr_a, tr_a["TARGET"].to_numpy(), sample_weight=w_tr_a, categorical_feature=cat_cols)
    p_ago = m_oot.predict_proba(X_va_a)[:, 1]
    oot_ago_all = round(float(roc_auc_score(va_a["TARGET"], p_ago)), 5)
    seen = set(tr_a["CLIENT_KEY"].unique())
    disj = ~va_a["CLIENT_KEY"].isin(seen).to_numpy()
    oot_ago_disj = round(float(roc_auc_score(va_a["TARGET"].to_numpy()[disj], p_ago[disj])), 5)

    res = {
        "experiment": label,
        "n_cols": len(feature_cols) + (5 if use_te else 0),
        "gkf_clean_mean": clean_mean,
        "gkf_may": m_aucs["2025-05-31"],
        "gkf_jun": m_aucs["2025-06-30"],
        "gkf_ago": m_aucs["2025-08-31"],
        "gap": gap,
        "oot_ago_all": oot_ago_all,
        "oot_ago_disj": oot_ago_disj,
        "med_iter": int(np.median(iters)),
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"{label:26s} ({res['n_cols']:3d}) | GKF_clean={clean_mean:.5f} "
        f"(Jun={res['gkf_jun']:.5f}, Ago={res['gkf_ago']:.5f}) | "
        f"OOT_Ago={oot_ago_all:.5f} (Disj={oot_ago_disj:.5f}) | Gap={gap:.5f} | {res['seconds']}s",
        flush=True,
    )
    return res


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    base_cols = list(cfg["features"])
    params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])

    # Construir features de trayectoria 2-3 meses SOLO sobre entrenamiento
    df_v2, panel3_cols = add_3m_causal_panel_features(df)
    for c in CAT_COLS:
        df_v2[c] = df_v2[c].astype("category")
    te_keys_all = build_te_interaction_keys(df_v2)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits4 = list(sgkf.split(df_v2, df_v2["TARGET"], groups=df_v2["CLIENT_KEY"]))

    w_base = {"2025-05-31": 1.0, "2025-06-30": 1.0, "2025-07-31": w_jul, "2025-08-31": 1.0}
    w_rec = {"2025-05-31": 0.80, "2025-06-30": 1.00, "2025-07-31": w_jul, "2025-08-31": 1.30}

    print("=== EVALUACION CARTA 1 (SIN TOCAR SEPTIEMBRE, lr=0.04) ===", flush=True)
    results = [
        run_eval("C0_ref_99cols", df_v2, base_cols, splits4, params, w_base, use_te=False),
        run_eval("C1_plus_panel3m", df_v2, base_cols + panel3_cols, splits4, params, w_base, use_te=False),
        run_eval("C2_plus_TE_OOF", df_v2, base_cols, splits4, params, w_base, use_te=True, te_keys_all=te_keys_all),
        run_eval("C3_plus_panel3m_and_TE", df_v2, base_cols + panel3_cols, splits4, params, w_base, use_te=True, te_keys_all=te_keys_all),
        run_eval("C4_ref_recency_ago", df_v2, base_cols, splits4, params, w_rec, use_te=False),
    ]

    out_path = REPORTS_DIR / "carta1_eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en {out_path}", flush=True)


if __name__ == "__main__":
    main()
