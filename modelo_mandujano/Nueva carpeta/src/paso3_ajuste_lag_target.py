"""PASO 3 — Ajuste por el target del mes anterior y submission final `submission_lagy.csv`.

Idea: el TARGET de agosto dice si el cliente recibió un desembolso DURANTE SEPTIEMBRE.
Al corte del test (30-sep) eso ya se sabe, así que es información legítima para predecir octubre.
No se puede validar en agosto (ahí el target de julio está contaminado), así que se valida en JUNIO,
el único mes con rezago limpio (y_May) y target limpio (y_Jun).

Pasos:
1. Modelo base LightGBM (variables de model_lgbm.py) con validación cruzada por cliente dentro de junio.
2. Ajuste posterior: regresión logística con [logit(base), LAG1_TARGET, HAS_LAG1], fuera de fold.
3. Bootstrap pareado: ajuste vs base, y versión "variable dentro del modelo" vs base.
4. Aplica los coeficientes promedio a outputs/test_ensemble.npy y escribe resultados/submission_lagy.csv.

Uso:  python src/paso3_ajuste_lag_target.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    DATA_DIR,
    DATE_COL,
    ID_COL,
    OUTPUTS_DIR,
    SUB_PROB_COL,
    TARGET_COL,
    validate_submission,
)
from src.model_lgbm import LAG1_FEATURES, SELECTED_FEATURES  # noqa: E402
from src.utils_eval import (  # noqa: E402
    RESULTS_DIR,
    add_lag_target,
    fmt_boot,
    load_all_frames,
    paired_boot,
    split_frames,
    start_log,
)

FEATS = SELECTED_FEATURES + LAG1_FEATURES
JUN_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 23,
    "max_depth": 5,
    "min_child_samples": 200,
    "colsample_bytree": 0.50,
    "subsample": 0.75,
    "subsample_freq": 1,
    "reg_alpha": 5.0,
    "reg_lambda": 20.0,
    "n_jobs": 8,
    "verbose": -1,
    "random_state": 42,
}
JUN_ROUNDS = 400


def clip_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def main() -> np.ndarray:
    start_log("paso3")
    allx = add_lag_target(load_all_frames())
    tr, te = split_frames(allx)

    jun = tr[tr[DATE_COL] == "2025-06-30"].reset_index(drop=True)
    y = jun[TARGET_COL].values
    g = jun["PSEUDO_CLIENT_ID"].values
    folds = list(GroupKFold(n_splits=5).split(jun, y, g))

    def cv_lgbm(feats: list[str]) -> np.ndarray:
        oof = np.zeros(len(jun))
        for a, b in folds:
            mdl = lgb.train(JUN_PARAMS, lgb.Dataset(jun.iloc[a][feats], y[a]), num_boost_round=JUN_ROUNDS)
            oof[b] = mdl.predict(jun.iloc[b][feats])
        return oof

    print("=== 1. Junio: modelo base vs con target del mes anterior ===")
    base = cv_lgbm(FEATS)
    in_model = cv_lgbm(FEATS + ["LAG1_TARGET", "HAS_LAG1"])

    lag = jun["LAG1_TARGET"].fillna(0.0).values
    has = jun["HAS_LAG1"].values
    X = np.column_stack([clip_logit(base), lag, has])
    post = np.zeros(len(jun))
    coefs = []
    for a, b in folds:
        lr = LogisticRegression(C=10.0, max_iter=1000).fit(X[a], y[a])
        post[b] = lr.decision_function(X[b])
        coefs.append(lr.coef_[0])
    coefs = np.asarray(coefs)
    c_mean = coefs.mean(axis=0)

    print(f"  AUC base            = {roc_auc_score(y, base):.5f}")
    print(f"  AUC variable dentro = {roc_auc_score(y, in_model):.5f} | vs base {fmt_boot(paired_boot(y, in_model, base, g))}")
    print(f"  AUC ajuste posterior= {roc_auc_score(y, post):.5f} | vs base {fmt_boot(paired_boot(y, post, base, g))}")
    print(f"  coeficientes [logit_base, lag_y, has_lag] media={np.round(c_mean, 4)} sd={np.round(coefs.std(axis=0), 4)}")

    print("\n=== 2. Submission con el ajuste aplicado al ensemble ===")
    tmpl = pd.read_csv(DATA_DIR / "plantilla_envio.csv")
    assert (te[ID_COL].values == tmpl[ID_COL].values).all(), "El orden de test no coincide con la plantilla"
    p = np.load(OUTPUTS_DIR / "test_ensemble.npy")
    z0 = clip_logit(p)
    z = c_mean[0] * z0 + c_mean[1] * te["LAG1_TARGET"].fillna(0.0).values + c_mean[2] * te["HAS_LAG1"].values
    q = expit(z - (z.mean() - z0.mean()))  # recentra para conservar la media; el AUC no cambia
    q = np.clip(q, 1e-6, 1.0 - 1e-6)

    k = int(0.2 * len(p))
    top_overlap = len(set(np.argsort(-p)[:k]) & set(np.argsort(-q)[:k])) / k
    print(f"  cobertura lag en septiembre={te['HAS_LAG1'].mean():.3f} | clientes con lag_y=1: {int(te['LAG1_TARGET'].fillna(0).sum())}")
    print(f"  Spearman vs ensemble original={spearmanr(p, q)[0]:.4f} | coincidencia top 20 %={top_overlap:.3f}")
    print(f"  media original={p.mean():.4f} | media nueva={q.mean():.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "submission_lagy.csv"
    pd.DataFrame({ID_COL: tmpl[ID_COL].values, SUB_PROB_COL: q}).to_csv(out, index=False)
    rep = validate_submission(out)
    print(f"  {out} -> valid={rep['valid']} errors={rep['errors']}")
    return c_mean


if __name__ == "__main__":
    main()
