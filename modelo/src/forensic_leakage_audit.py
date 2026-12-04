"""Auditoria forense profunda de posible data leakage y desajuste Train vs Test:
1. Adversarial Validation (Train 4M vs Test Sep, Ago vs Sep, y May vs Jun-Ago)
2. Auditoria de posibles clientes partidos entre folds por redondeo de desem_orig o cambio de INGRESO
3. Prueba limpia OOT_Ago (May-Jul -> Ago) y OOT_Jun (May -> Jun) comparando:
   - B1_puro (89) vs B1_10d (99)
   - Con vs sin percentiles intra-FECHA sobre variables de drift (TASA_*, etc.)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO", "PEOR_CALIFICACION_RCC_ULT12M"]


def adversarial_auc(df_a: pd.DataFrame, df_b: pd.DataFrame, features: list[str], label: str) -> dict[str, object]:
    X = pd.concat([df_a[features], df_b[features]], ignore_index=True)
    y = np.concatenate([np.zeros(len(df_a)), np.ones(len(df_b))])
    cat_cols = [c for c in CAT_COLS if c in features]
    for c in cat_cols:
        X[c] = X[c].astype("category")

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    gain = np.zeros(len(features))
    for tr_i, va_i in skf.split(X, y):
        m = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31, max_depth=5,
            min_child_samples=200, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42, verbose=-1
        )
        m.fit(X.iloc[tr_i], y[tr_i], categorical_feature=cat_cols)
        oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
        gain += m.booster_.feature_importance(importance_type="gain") / 3.0

    auc = round(float(roc_auc_score(y, oof)), 5)
    top = pd.DataFrame({"feature": features, "gain": gain}).sort_values("gain", ascending=False).head(10)
    print(f"\n=== ADVERSARIAL VALIDATION: {label} -> AUC={auc:.5f} ===", flush=True)
    print(top.round(1).to_string(index=False), flush=True)
    return {"auc": auc, "top10": top.round(2).to_dict(orient="records")}


def audit_split_client_leakage(train_df: pd.DataFrame) -> dict[str, object]:
    """Verifica si clientes reales quedaron partidos en folds distintos por cambio de INGRESO o redondeo."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_id = np.empty(len(train_df), dtype=int)
    for fi, (_, va_i) in enumerate(sgkf.split(train_df, train_df["TARGET"], groups=train_df["CLIENT_KEY"])):
        fold_id[va_i] = fi

    # Huella alternativa SIN INGRESO y SIN round(ANTIGUEDAD_PRIMER_DESEM_ENT):
    # Usando GENERO + EDAD_aprox + ESTADO_CIVIL + MONTO_DESEMBOLSADO_ENT + TASA_MIN_ENT + TASA_MAX_ENT + PLAZO_MIN_ORI_MESES
    # + (ANTIGUEDAD_SF_CAPPED - m_idx cuando < 225)
    alt = train_df.copy()
    alt["fold"] = fold_id
    alt["alt_sig"] = (
        alt["GENERO"].astype(str)
        + "|"
        + alt["ESTADO_CIVIL"].astype(str)
        + "|"
        + alt["TIPO_VIVIENDA"].astype(str)
        + "|"
        + alt["MONTO_DESEMBOLSADO_ENT"].round(0).astype(str)
        + "|"
        + alt["TASA_MIN_ENT"].round(2).astype(str)
        + "|"
        + alt["TASA_MAX_ENT"].round(2).astype(str)
        + "|"
        + alt["PLAZO_MIN_ORI_MESES"].round(2).astype(str)
    )
    # Filtrar firmas que ocurren exactamente 1 vez por mes (baja colision)
    cnt_pm = alt.groupby(["FECHA", "alt_sig"])["alt_sig"].transform("count")
    clean_alt = alt[(cnt_pm == 1) & alt["MONTO_DESEMBOLSADO_ENT"].notna()]
    # Ver cuantas firmas alt_sig caen en >1 fold distinto o en >1 CLIENT_KEY distinto
    n_folds_per_sig = clean_alt.groupby("alt_sig")["fold"].nunique()
    n_ck_per_sig = clean_alt.groupby("alt_sig")["CLIENT_KEY"].nunique()
    split_sigs = int((n_folds_per_sig > 1).sum())
    split_ck = int((n_ck_per_sig > 1).sum())
    total_sigs = int(len(n_folds_per_sig))
    pct_split_folds = round(split_sigs / max(total_sigs, 1) * 100, 3)

    # Tambien verificar si los "split_sigs" inflan el AUC dentro de los folds
    split_sig_set = set(n_folds_per_sig[n_folds_per_sig > 1].index)
    is_split_row = alt["alt_sig"].isin(split_sig_set) & (cnt_pm == 1)

    res = {
        "total_clean_alt_signatures": total_sigs,
        "signatures_with_multiple_client_keys": split_ck,
        "signatures_split_across_folds": split_sigs,
        "pct_signatures_split_across_folds": pct_split_folds,
        "rows_in_split_signatures": int(is_split_row.sum()),
        "pct_rows_in_split_signatures": round(float(is_split_row.mean() * 100), 3),
    }
    print("\n=== AUDITORIA CLIENTES PARTIDOS ENTRE FOLDS ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    return res


def test_oot_clean_hypotheses(train_df: pd.DataFrame, test_df: pd.DataFrame, groups: dict, cfg: dict) -> dict[str, object]:
    """Prueba OOT_Ago (May-Jul -> Ago) y OOT_Jun (May -> Jun) comparando:
    1) B1_puro (89) vs B1_10d (99)
    2) Con vs sin ranks intra-FECHA en variables de tasa/drift
    """
    b1_cols = groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"] + groups["block2_cycle"]
    b1_10d = list(cfg["features"])
    params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])

    # Añadir percentiles intra-FECHA (calculados por cada FECHA por separado)
    rank_src = ["TASA_MAXIMA_ACTUAL_ENT", "TASA_MAX_ENT", "TASA_MIN_ENT", "GAP_AVANCE_CUO_MONTO", "MESES_PENDIENTES_MAX", "SALDO_VIG_SOBRE_INGRESO"]
    tr_r = train_df.copy()
    for c in rank_src:
        tr_r[f"{c}__m_pct"] = tr_r.groupby("FECHA")[c].rank(pct=True)
    rank_cols = [f"{c}__m_pct" for c in rank_src]

    for c in CAT_COLS:
        tr_r[c] = tr_r[c].astype("category")

    may_df = tr_r[tr_r["FECHA"] == "2025-05-31"]
    jun_df = tr_r[tr_r["FECHA"] == "2025-06-30"]
    mj_df = tr_r[tr_r["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"])]
    ago_df = tr_r[tr_r["FECHA"] == "2025-08-31"]
    seen_mj = set(mj_df["CLIENT_KEY"].unique())
    disj_ago = ~ago_df["CLIENT_KEY"].isin(seen_mj).to_numpy()

    out = {}
    print("\n=== PRUEBA OOT LIMPIA: DELTAS Y PERCENTILES INTRA-FECHA ===", flush=True)
    for name, cols, n_trees_ago, n_trees_jun in [
        ("B1_puro_89", b1_cols, 700, 500),
        ("B1_10d_99", b1_10d, 700, 500),
        ("B1_puro_89_plus_m_pct", b1_cols + rank_cols, 700, 500),
        ("B1_10d_99_plus_m_pct", b1_10d + rank_cols, 700, 500),
    ]:
        cat_c = [c for c in CAT_COLS if c in cols]
        w_mj = np.where(mj_df["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        # 3 seeds en OOT Ago
        p_ago = np.zeros(len(ago_df))
        p_jun = np.zeros(len(jun_df))
        for s in [42, 1024, 2026]:
            pa = dict(params); pa["random_state"] = s
            ma = lgb.LGBMClassifier(**pa, n_estimators=n_trees_ago)
            ma.fit(mj_df[cols], mj_df["TARGET"].to_numpy(), sample_weight=w_mj, categorical_feature=cat_c)
            p_ago += ma.predict_proba(ago_df[cols])[:, 1] / 3.0

            mj = lgb.LGBMClassifier(**pa, n_estimators=n_trees_jun)
            mj.fit(may_df[cols], may_df["TARGET"].to_numpy(), categorical_feature=cat_c)
            p_jun += mj.predict_proba(jun_df[cols])[:, 1] / 3.0

        auc_ago_all = round(float(roc_auc_score(ago_df["TARGET"], p_ago)), 5)
        auc_ago_disj = round(float(roc_auc_score(ago_df["TARGET"].to_numpy()[disj_ago], p_ago[disj_ago])), 5)
        auc_jun = round(float(roc_auc_score(jun_df["TARGET"], p_jun)), 5)
        out[name] = {"oot_jun": auc_jun, "oot_ago_all": auc_ago_all, "oot_ago_disj": auc_ago_disj}
        print(f"  {name:24s} | OOT_Jun={auc_jun:.5f} | OOT_Ago_All={auc_ago_all:.5f} | OOT_Ago_Disj={auc_ago_disj:.5f}", flush=True)

    return out


def main() -> None:
    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups = json.load(f)
    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    features_99 = list(cfg["features"])
    features_89 = groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"] + groups["block2_cycle"]

    adv_4m_sep = adversarial_auc(train_df, test_df, features_99, "Train(May-Ago) vs Test(Sep) [99 cols]")
    adv_ago_sep = adversarial_auc(train_df[train_df["FECHA"] == "2025-08-31"], test_df, features_99, "Ago vs Test(Sep) [99 cols]")
    adv_may_rest = adversarial_auc(train_df[train_df["FECHA"] == "2025-05-31"], train_df[train_df["FECHA"] != "2025-05-31"], features_99, "May vs Jun-Ago [99 cols]")
    adv_4m_sep_89 = adversarial_auc(train_df, test_df, features_89, "Train(May-Ago) vs Test(Sep) [89 cols sin d1_*]")

    split_leak = audit_split_client_leakage(train_df)
    oot_res = test_oot_clean_hypotheses(train_df, test_df, groups, cfg)

    report = {
        "adversarial_4m_vs_sep_99": adv_4m_sep,
        "adversarial_ago_vs_sep_99": adv_ago_sep,
        "adversarial_may_vs_rest_99": adv_may_rest,
        "adversarial_4m_vs_sep_89": adv_4m_sep_89,
        "client_split_leakage_audit": split_leak,
        "oot_deltas_and_rank_test": oot_res,
    }
    with open(REPORTS_DIR / "forensic_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
