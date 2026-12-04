"""Fase 4B: Evaluacion del ensamble diverso usando Nested GroupKFold (cero sobreajuste
de pesos) y generacion verificada de submissions/sub_phase4_ensemble.csv.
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
PROC_DIR = ROOT / "modelo" / "processed"
MODELS_DIR = ROOT / "modelo" / "models"
REPORTS_DIR = ROOT / "modelo" / "reports"
SUB_DIR = ROOT / "modelo" / "submissions"

CLEAN_MONTHS = ["2025-05-31", "2025-06-30", "2025-08-31"]
CANDIDATES = ["lgbm_phase3", "lgb_et", "xgb", "catboost", "spline_logit", "mlp"]


def to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return logit(p_clip)


def to_rank(p: np.ndarray) -> np.ndarray:
    return (rankdata(p) - 0.5) / len(p)


def eval_aucs(df: pd.DataFrame, preds: np.ndarray) -> dict[str, object]:
    aucs = {}
    for dt in sorted(df["FECHA"].unique()):
        m = df["FECHA"].values == dt
        aucs[dt] = round(float(roc_auc_score(df.loc[m, "TARGET"], preds[m])), 5)
    clean_mean = round(float(np.mean([aucs[m] for m in CLEAN_MONTHS])), 5)
    return {"clean_mean": clean_mean, "month_aucs": aucs}


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a)
    b = np.sort(b)
    g = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, g, side="right") / len(a) - np.searchsorted(b, g, side="right") / len(b))))


def fit_regularized_weights(
    X_mat: np.ndarray, y: np.ndarray, fechas: np.ndarray, l2_reg: float = 0.002
) -> np.ndarray:
    """Ajusta pesos no-negativos que suman 1 con penalizacion L2 hacia pesos uniformes."""
    k = X_mat.shape[1]
    u = np.ones(k) / k
    masks = [fechas == dt for dt in CLEAN_MONTHS]

    def loss(raw_w: np.ndarray) -> float:
        e = np.exp(raw_w - np.max(raw_w))
        w = e / np.sum(e)
        pred = X_mat @ w
        aucs = [roc_auc_score(y[m], pred[m]) for m in masks]
        return -float(np.mean(aucs)) + l2_reg * float(np.sum((w - u) ** 2))

    res = minimize(loss, np.zeros(k), method="Nelder-Mead", options={"maxiter": 400})
    e = np.exp(res.x - np.max(res.x))
    return e / np.sum(e)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
    test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")
    plantilla = pd.read_csv(DATA_DIR / "plantilla_envio.csv", low_memory=False)

    avail = [m for m in CANDIDATES if (MODELS_DIR / f"oof_{m}.npy").exists() and (MODELS_DIR / f"test_{m}.npy").exists()]
    print(f"Modelos disponibles ({len(avail)}): {avail}")

    oof_dict = {m: np.load(MODELS_DIR / f"oof_{m}.npy") for m in avail}
    test_dict = {m: np.load(MODELS_DIR / f"test_{m}.npy") for m in avail}

    print("\n=== 1. RESULTADOS INDIVIDUALES ===")
    indiv = {}
    for m in avail:
        r = eval_aucs(train_df, oof_dict[m])
        indiv[m] = r
        print(f"  {m:15s} | clean_mean={r['clean_mean']:.5f} | Jun={r['month_aucs']['2025-06-30']:.5f} | Ago={r['month_aucs']['2025-08-31']:.5f}")

    # Matriz de correlacion en rangos
    rank_oof_df = pd.DataFrame({m: to_rank(oof_dict[m]) for m in avail})
    print("\n=== 2. CORRELACION DE RANGOS ENTRE MODELOS ===")
    print(rank_oof_df.corr().round(4).to_string())

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df, train_df["TARGET"], groups=train_df["CLIENT_KEY"]))
    y_all = train_df["TARGET"].to_numpy()
    fechas_all = train_df["FECHA"].values

    # Preparar matrices Logit y Rank
    logit_oof = np.column_stack([to_logit(oof_dict[m]) for m in avail])
    logit_test = np.column_stack([to_logit(test_dict[m]) for m in avail])

    # Evaluar Rank intra-mes en OOF (por mes para evaluar AUC limpio sin sesgo de jul) y global en Test
    rank_oof = np.zeros_like(logit_oof)
    for dt in sorted(train_df["FECHA"].unique()):
        msk = fechas_all == dt
        for j, m in enumerate(avail):
            rank_oof[msk, j] = to_rank(oof_dict[m][msk])
    rank_test = np.column_stack([to_rank(test_dict[m]) for m in avail])

    # Metodos de ensamble
    ensembles: dict[str, dict[str, object]] = {}

    # A) Promedio uniforme de arboles (en Rank y en Logit)
    non_tree = {"spline_logit", "mlp"}
    tree_idx = [i for i, m in enumerate(avail) if m not in non_tree]
    oof_eq_rank_trees = np.mean(rank_oof[:, tree_idx], axis=1)
    test_eq_rank_trees = np.mean(rank_test[:, tree_idx], axis=1)
    ensembles["Eq_Rank_Trees"] = {
        **eval_aucs(train_df, oof_eq_rank_trees),
        "weights": {avail[i]: round(1.0 / len(tree_idx), 4) for i in tree_idx},
        "test_pred": expit(np.mean(logit_test[:, tree_idx], axis=1)),
        "test_rank": test_eq_rank_trees,
    }

    oof_eq_logit_trees = expit(np.mean(logit_oof[:, tree_idx], axis=1))
    test_eq_logit_trees = expit(np.mean(logit_test[:, tree_idx], axis=1))
    ensembles["Eq_Logit_Trees"] = {
        **eval_aucs(train_df, oof_eq_logit_trees),
        "weights": {avail[i]: round(1.0 / len(tree_idx), 4) for i in tree_idx},
        "test_pred": test_eq_logit_trees,
    }

    # B) Pesos fijos limpios incluyendo no-arboles (cero optimizacion de pesos!)
    if "spline_logit" in avail:
        sp_i = avail.index("spline_logit")
        w_sp = np.zeros(len(avail))
        for i in tree_idx:
            w_sp[i] = 0.95 / len(tree_idx)
        w_sp[sp_i] = 0.05
        ensembles["Fixed_95Trees_05Spline_Logit"] = {
            **eval_aucs(train_df, expit(logit_oof @ w_sp)),
            "weights": {avail[i]: round(float(w_sp[i]), 4) for i in range(len(avail))},
            "test_pred": expit(logit_test @ w_sp),
        }

    if "mlp" in avail and "spline_logit" in avail:
        for non_tree_total, label_tag in [(0.10, "90Trees_05MLP_05Spline"), (0.12, "88Trees_08MLP_04Spline")]:
            w_nt = np.zeros(len(avail))
            for i in tree_idx:
                w_nt[i] = (1.0 - non_tree_total) / len(tree_idx)
            if label_tag.startswith("90"):
                w_nt[avail.index("mlp")] = 0.05
                w_nt[avail.index("spline_logit")] = 0.05
            else:
                w_nt[avail.index("mlp")] = 0.08
                w_nt[avail.index("spline_logit")] = 0.04
            ensembles[f"Fixed_{label_tag}_Logit"] = {
                **eval_aucs(train_df, expit(logit_oof @ w_nt)),
                "weights": {avail[i]: round(float(w_nt[i]), 4) for i in range(len(avail))},
                "test_pred": expit(logit_test @ w_nt),
            }

    # C) Nested-CV pesos regularizados en Rank y en Logit (fit en 4 folds, eval en fold 5)
    for mode_name, mat_oof, mat_test, is_logit in [
        ("Nested_Reg_Rank_All", rank_oof, rank_test, False),
        ("Nested_Reg_Logit_All", logit_oof, logit_test, True),
        ("Nested_Reg_Logit_Trees", logit_oof[:, tree_idx], logit_test[:, tree_idx], True),
    ]:
        cols_used = avail if "All" in mode_name else [avail[i] for i in tree_idx]
        nested_oof = np.zeros(len(train_df), dtype=np.float64)
        fold_weights = []
        for tr_i, va_i in splits:
            w_f = fit_regularized_weights(mat_oof[tr_i], y_all[tr_i], fechas_all[tr_i], l2_reg=0.002)
            fold_weights.append(w_f)
            raw_va = mat_oof[va_i] @ w_f
            nested_oof[va_i] = expit(raw_va) if is_logit else raw_va
        mean_w = np.mean(fold_weights, axis=0)
        mean_w = mean_w / np.sum(mean_w)
        raw_te = mat_test @ mean_w
        test_out = expit(raw_te) if is_logit else np.clip(raw_te, 1e-6, 1.0 - 1e-6)
        ensembles[mode_name] = {
            **eval_aucs(train_df, nested_oof),
            "weights": {cols_used[i]: round(float(mean_w[i]), 4) for i in range(len(cols_used))},
            "test_pred": test_out,
        }

    print("\n=== 3. COMPARACION DE ENSAMBLES (NESTED CV SIN FUGA DE PESOS) ===")
    for ename, er in ensembles.items():
        print(
            f"  {ename:28s} | clean_mean={er['clean_mean']:.5f} | "
            f"Jun={er['month_aucs']['2025-06-30']:.5f} | Ago={er['month_aucs']['2025-08-31']:.5f} | "
            f"weights={er['weights']}"
        )

    # Elegir ganador segun clean_mean (priorizando simplicidad en empate)
    best_name = max(ensembles, key=lambda k: ensembles[k]["clean_mean"])
    best_ens = ensembles[best_name]
    print(f"\n-> Mejor ensamble: {best_name} (clean_mean={best_ens['clean_mean']:.5f})")

    # Guardar submission verificada (usando test_rank si es rank average para preservar escala/orden exacto, o prob logit)
    final_preds = best_ens.get("test_rank", best_ens["test_pred"])
    sub = pd.DataFrame({
        "ID_REGISTRO": test_df["ID_REGISTRO"].values,
        "PROBABILIDAD": np.round(final_preds, 8),
    })
    assert len(sub) == len(plantilla)
    assert (sub["ID_REGISTRO"].values == plantilla["ID_REGISTRO"].values).all()
    assert not sub["PROBABILIDAD"].isna().any()
    assert (sub["PROBABILIDAD"] > 0.0).all() and (sub["PROBABILIDAD"] < 1.0).all()

    sub_path = SUB_DIR / "sub_phase4_ensemble.csv"
    sub.to_csv(sub_path, index=False, encoding="utf-8")

    # Reporte JSON sin arrays grandes
    clean_ens_report = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("test_pred", "test_rank")}
        for k, v in ensembles.items()
    }
    report = {
        "individual_models": indiv,
        "rank_correlations": rank_oof_df.corr().round(4).to_dict(),
        "ensembles": clean_ens_report,
        "best_ensemble": best_name,
        "submission_file": str(sub_path),
        "test_stats": {
            "min": round(float(sub["PROBABILIDAD"].min()), 6),
            "p50": round(float(sub["PROBABILIDAD"].median()), 6),
            "mean": round(float(sub["PROBABILIDAD"].mean()), 6),
            "max": round(float(sub["PROBABILIDAD"].max()), 6),
            "std": round(float(sub["PROBABILIDAD"].std()), 6),
        },
        "ks_vs_lgbm_phase3_test": round(ks_statistic(final_preds, test_dict["lgbm_phase3"]), 5),
    }
    with open(REPORTS_DIR / "phase4_ensemble_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Submission guardada en {sub_path}")


if __name__ == "__main__":
    main()
