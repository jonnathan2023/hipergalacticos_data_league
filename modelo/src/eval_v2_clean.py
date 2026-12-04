"""Paso 2 & 3 (v2): Auditoria anti-fuga sobre datos v2 + reevaluacion limpia OOT/GKF.

Verifica:
1. Adversarial Validation (Train vs Sep, Ago vs Sep, May vs Jun-Ago) en v2 sin deltas.
2. Auditoria de clientes partidos entre folds tras Union-Find.
3. Ablacion limpia OOT_Jun (May -> Jun) y OOT_Ago (May-Jul -> Ago, All y Disj):
   - Sin deltas (89) vs +Algebraicas (101) vs +Deltas (111)
   - w_jul = 0.353 vs w_jul = 0.0 (sin Julio) vs d1_* entrenado solo en Jun-Jul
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed_v2"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"

CAT_COLS = ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO", "PEOR_CALIFICACION_RCC_ULT12M"]


def adv_auc(df_a: pd.DataFrame, df_b: pd.DataFrame, features: list[str], label: str) -> dict[str, object]:
    X = pd.concat([df_a[features], df_b[features]], ignore_index=True)
    y = np.concatenate([np.zeros(len(df_a)), np.ones(len(df_b))])
    cat_c = [c for c in CAT_COLS if c in features]
    for c in cat_c:
        X[c] = X[c].astype("category")

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    gain = np.zeros(len(features))
    for tr_i, va_i in skf.split(X, y):
        m = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=31, max_depth=5,
            min_child_samples=200, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42, verbose=-1
        )
        m.fit(X.iloc[tr_i], y[tr_i], categorical_feature=cat_c)
        oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
        gain += m.booster_.feature_importance(importance_type="gain") / 3.0

    auc = round(float(roc_auc_score(y, oof)), 5)
    top5 = pd.DataFrame({"feature": features, "gain": gain}).sort_values("gain", ascending=False).head(5)
    print(f"  ADV {label:42s} -> AUC={auc:.5f}", flush=True)
    print(top5.round(1).to_string(index=False), flush=True)
    return {"auc": auc, "top5": top5.round(2).to_dict(orient="records")}


def check_split_leakage(train_df: pd.DataFrame) -> dict[str, object]:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_id = np.empty(len(train_df), dtype=int)
    for fi, (_, va_i) in enumerate(sgkf.split(train_df[["TARGET"]], train_df["TARGET"], groups=train_df["CLIENT_KEY"])):
        fold_id[va_i] = fi

    sub = train_df[["FECHA", "CLIENT_KEY", "GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA",
                    "MONTO_DESEMBOLSADO_ENT", "TASA_MIN_ENT", "TASA_MAX_ENT", "PLAZO_MIN_ORI_MESES"]].copy()
    sub["fold"] = fold_id
    sub["alt_sig"] = (
        sub["GENERO"].astype(str) + "|" + sub["ESTADO_CIVIL"].astype(str) + "|" + sub["TIPO_VIVIENDA"].astype(str)
        + "|" + sub["MONTO_DESEMBOLSADO_ENT"].round(0).astype(str)
        + "|" + sub["TASA_MIN_ENT"].round(2).astype(str)
        + "|" + sub["TASA_MAX_ENT"].round(2).astype(str)
        + "|" + sub["PLAZO_MIN_ORI_MESES"].round(2).astype(str)
    )
    cnt_pm = sub.groupby(["FECHA", "alt_sig"])["alt_sig"].transform("count")
    clean = sub[(cnt_pm == 1) & sub["MONTO_DESEMBOLSADO_ENT"].notna()]
    nf = clean.groupby("alt_sig")["fold"].nunique()
    nck = clean.groupby("alt_sig")["CLIENT_KEY"].nunique()
    res = {
        "total_clean_alt_sigs": int(len(nf)),
        "multi_ck_sigs": int((nck > 1).sum()),
        "split_across_folds": int((nf > 1).sum()),
        "pct_split": round(float((nf > 1).mean() * 100), 4),
    }
    print(f"  SPLIT AUDIT v2: {json.dumps(res)}", flush=True)
    return res


def eval_oot_variant(
    label: str,
    train_df: pd.DataFrame,
    cols: list[str],
    params: dict[str, object],
    w_jul: float,
    train_ago_months: list[str],
    n_trees_ago: int = 700,
    n_trees_jun: int = 500,
) -> dict[str, object]:
    t0 = time.time()
    cat_c = [c for c in CAT_COLS if c in cols]
    may_df = train_df[train_df["FECHA"] == "2025-05-31"]
    jun_df = train_df[train_df["FECHA"] == "2025-06-30"]
    tr_ago = train_df[train_df["FECHA"].isin(train_ago_months)]
    ago_df = train_df[train_df["FECHA"] == "2025-08-31"]

    seen = set(train_df.loc[train_df["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"]), "CLIENT_KEY"].unique())
    disj_ago = ~ago_df["CLIENT_KEY"].isin(seen).to_numpy()
    w_tr = np.where(tr_ago["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

    p_ago = np.zeros(len(ago_df))
    p_jun = np.zeros(len(jun_df))
    seeds = [42, 1024, 2026]
    for s in seeds:
        pa = dict(params); pa["random_state"] = s
        ma = lgb.LGBMClassifier(**pa, n_estimators=n_trees_ago)
        ma.fit(tr_ago[cols], tr_ago["TARGET"].to_numpy(), sample_weight=w_tr, categorical_feature=cat_c)
        p_ago += ma.predict_proba(ago_df[cols])[:, 1] / len(seeds)

        mj = lgb.LGBMClassifier(**pa, n_estimators=n_trees_jun)
        mj.fit(may_df[cols], may_df["TARGET"].to_numpy(), categorical_feature=cat_c)
        p_jun += mj.predict_proba(jun_df[cols])[:, 1] / len(seeds)

    res = {
        "variant": label,
        "n_cols": len(cols),
        "w_jul": w_jul,
        "train_months_ago": train_ago_months,
        "oot_jun": round(float(roc_auc_score(jun_df["TARGET"], p_jun)), 5),
        "oot_ago_all": round(float(roc_auc_score(ago_df["TARGET"], p_ago)), 5),
        "oot_ago_seen": round(float(roc_auc_score(ago_df["TARGET"].to_numpy()[~disj_ago], p_ago[~disj_ago])), 5),
        "oot_ago_disj": round(float(roc_auc_score(ago_df["TARGET"].to_numpy()[disj_ago], p_ago[disj_ago])), 5),
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"  {label:28s} ({len(cols):3d}) | OOT_Jun={res['oot_jun']:.5f} "
        f"| OOT_Ago={res['oot_ago_all']:.5f} (Seen={res['oot_ago_seen']:.5f}, Disj={res['oot_ago_disj']:.5f}) | {res['seconds']}s",
        flush=True,
    )
    return res


def eval_4m_gkf(label: str, train_df: pd.DataFrame, cols: list[str], params: dict[str, object], w_jul: float) -> dict[str, object]:
    cat_c = [c for c in CAT_COLS if c in cols]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    eval_months = {"2025-05-31", "2025-06-30", "2025-08-31"}
    oof = np.zeros(len(train_df))
    iters = []
    gain = np.zeros(len(cols))

    for fi, (tr_i, va_i) in enumerate(sgkf.split(train_df[["TARGET"]], train_df["TARGET"], groups=train_df["CLIENT_KEY"])):
        tr_f, va_f = train_df.iloc[tr_i], train_df.iloc[va_i]
        va_cl = va_f["FECHA"].isin(eval_months).to_numpy()
        if w_jul == 0.0:
            tr_f = tr_f[tr_f["FECHA"] != "2025-07-31"]
            w_tr = np.ones(len(tr_f), dtype=np.float32)
        else:
            w_tr = np.where(tr_f["FECHA"].values == "2025-07-31", w_jul, 1.0).astype(np.float32)

        p = dict(params); p["random_state"] = 42 + fi
        m = lgb.LGBMClassifier(**p, n_estimators=2000)
        m.fit(
            tr_f[cols], tr_f["TARGET"].to_numpy(), sample_weight=w_tr,
            eval_set=[(va_f[cols].iloc[va_cl], va_f["TARGET"].to_numpy()[va_cl])],
            categorical_feature=cat_c, callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof[va_i] = m.predict_proba(va_f[cols])[:, 1]
        iters.append(int(m.best_iteration_))
        gain += m.booster_.feature_importance(importance_type="gain") / 5.0

    m_aucs = {dt: round(float(roc_auc_score(train_df.loc[train_df["FECHA"] == dt, "TARGET"], oof[train_df["FECHA"] == dt])), 5)
              for dt in sorted(train_df["FECHA"].unique())}
    clean_mean = round(float(np.mean([m_aucs[m] for m in sorted(eval_months)])), 5)
    top15 = pd.DataFrame({"feature": cols, "gain": gain}).sort_values("gain", ascending=False).head(15).round(1).to_dict(orient="records")
    print(f"  4M GKF [{label}]: clean_mean={clean_mean:.5f} | month_aucs={m_aucs} | med_iter={int(np.median(iters))}", flush=True)
    return {"label": label, "clean_mean": clean_mean, "month_aucs": m_aucs, "med_iter": int(np.median(iters)), "top15": top15}


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")
    with open(PROC_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        groups = json.load(f)
    with open(MODELS_DIR / "lgbm_phase3_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    for c in CAT_COLS:
        train_df[c] = train_df[c].astype("category")
        test_df[c] = test_df[c].astype("category")

    b1_89 = groups["raw_kept"] + groups["hygiene_new"] + groups["block1_financial"] + groups["block2_cycle"]
    b1_alg_101 = b1_89 + groups["block2b_algebraic"]
    b1_alg_d1_111 = b1_alg_101 + groups["block3_panel_deltas"]
    params = dict(cfg["params"])
    w_jul = float(cfg["w_jul"])

    print("=== 1. AUDITORIA ANTI-FUGA V2 ===", flush=True)
    adv_res = {
        "4m_vs_sep_alg_101": adv_auc(train_df, test_df, b1_alg_101, "Train(4M) vs Test(Sep) [101 sin d1]"),
        "ago_vs_sep_alg_101": adv_auc(train_df[train_df["FECHA"] == "2025-08-31"], test_df, b1_alg_101, "Ago vs Test(Sep) [101 sin d1]"),
        "may_vs_rest_alg_101": adv_auc(train_df[train_df["FECHA"] == "2025-05-31"], train_df[train_df["FECHA"] != "2025-05-31"], b1_alg_101, "May vs Jun-Ago [101 sin d1]"),
    }
    split_res = check_split_leakage(train_df)

    print("\n=== 2. ABLACION LIMPIA OOT (MAY->JUN y MAY-JUL->AGO) ===", flush=True)
    oot_res = [
        eval_oot_variant("v2_B1_89_clean", train_df, b1_89, params, w_jul, ["2025-05-31", "2025-06-30", "2025-07-31"]),
        eval_oot_variant("v2_B1_alg_101_wjul", train_df, b1_alg_101, params, w_jul, ["2025-05-31", "2025-06-30", "2025-07-31"]),
        eval_oot_variant("v2_B1_alg_101_no_jul", train_df, b1_alg_101, params, 0.0, ["2025-05-31", "2025-06-30"]),
        eval_oot_variant("v2_B1_alg_d1_111_wjul", train_df, b1_alg_d1_111, params, w_jul, ["2025-05-31", "2025-06-30", "2025-07-31"]),
        eval_oot_variant("v2_B1_alg_d1_junjul_only", train_df, b1_alg_d1_111, params, w_jul, ["2025-06-30", "2025-07-31"]),
    ]

    print("\n=== 3. VALIDACION 4M GKF LIMPIA (SIN CLIENTES PARTIDOS) ===", flush=True)
    gkf_res = [
        eval_4m_gkf("v2_B1_alg_101_wjul", train_df, b1_alg_101, params, w_jul),
        eval_4m_gkf("v2_B1_alg_101_no_jul", train_df, b1_alg_101, params, 0.0),
    ]

    report = {
        "adversarial_v2": adv_res,
        "split_leakage_v2": split_res,
        "oot_ablation_v2": oot_res,
        "gkf_4m_v2": gkf_res,
    }
    with open(REPORTS_DIR / "eval_v2_clean_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nReporte guardado en modelo/reports/eval_v2_clean_report.json", flush=True)


if __name__ == "__main__":
    main()
