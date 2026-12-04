"""PASO 6 — Variantes nuevas: validar, mezclar con el ensemble y generar un submission por cada una.

Para cada variante:
1. Validación disjoint en agosto (mismos folds que model_lgbm.py).
2. Modelo final con todos los meses de entrenamiento -> predicción de septiembre (3 semillas).
3. Mezcla con el ensemble de tu amigo: peso elegido con folds anidados en agosto
   y bootstrap pareado vs el ensemble solo.
4. Escribe resultados/subs/sub_<variante>.csv (+ versión con ajuste del target anterior si pasas --lagy).

Variantes:
  julio_corr          LGB_Reg, mayo-julio (test: mayo-agosto), julio corregido a 1 mes
  julio_corr_grande   modelo más grande + julio corregido
  jj_corr_grande      solo junio-julio (test: junio-agosto) + modelo grande + julio corregido
  grande              modelo más grande, etiquetas originales
  julio_corr_reciente julio_corr_grande + doble peso al mes más reciente (agosto en el modelo final)
  dart_julio_corr     LightGBM DART + julio corregido (más lento; no corre por defecto)

Uso:
  python src/paso6_variantes_submission.py
  python src/paso6_variantes_submission.py --var julio_corr_grande
  python src/paso6_variantes_submission.py --lagy 0.992 0.176 -0.049   # coeficientes que imprima el paso 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    DATA_DIR,
    DATE_COL,
    ID_COL,
    OOT_VAL_MONTH,
    OUTPUTS_DIR,
    SUB_PROB_COL,
    TARGET_COL,
    validate_submission,
)
from src.model_lgbm import LAG1_FEATURES, SELECTED_FEATURES  # noqa: E402
from src.paso4_experimentos import (  # noqa: E402
    JUN_JUL,
    LGB_BIG,
    LGB_REG,
    MAY_JUL,
    relabel_july,
    run_disjoint,
)
from src.utils_eval import (  # noqa: E402
    RESULTS_DIR,
    add_lag_target,
    aug_folds,
    fmt_boot,
    load_all_frames,
    paired_boot,
    split_frames,
    start_log,
)

FEATS = SELECTED_FEATURES + LAG1_FEATURES
AUG = "2025-08-31"
TEST_SEEDS = (42, 1337, 2025)
WEIGHTS = np.linspace(0.0, 0.7, 15)

LGB_DART = {**LGB_REG, "boosting_type": "dart", "learning_rate": 0.06, "drop_rate": 0.1, "skip_drop": 0.5}

# recent = peso extra para el mes más reciente del entrenamiento
# (julio en la validación de agosto, agosto en el modelo final para septiembre)
VARIANTS = {
    "julio_corr": dict(months=MAY_JUL, params=LGB_REG, r_oot=885, r_test=940, relabel=True),
    "julio_corr_grande": dict(months=MAY_JUL, params=LGB_BIG, r_oot=1200, r_test=1280, relabel=True),
    "julio_corr_reciente": dict(months=MAY_JUL, params=LGB_BIG, r_oot=1200, r_test=1280, relabel=True, recent=2.0),
    "jj_corr_grande": dict(months=JUN_JUL, params=LGB_BIG, r_oot=900, r_test=1000, relabel=True),
    "grande": dict(months=MAY_JUL, params=LGB_BIG, r_oot=1200, r_test=1280, relabel=False),
    "dart_julio_corr": dict(months=MAY_JUL, params=LGB_DART, r_oot=500, r_test=530, relabel=True),
}
DEFAULT_VARS = ["julio_corr_grande", "julio_corr_reciente", "jj_corr_grande", "julio_corr", "grande"]


def clip_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def fit_full_predict(tr, te, months, params, rounds, y_train, w_train) -> np.ndarray:
    """Entrena con los meses de `months` + agosto y predice septiembre, promediando semillas."""
    f = tr[DATE_COL].values
    idx = np.flatnonzero(np.isin(f, list(months | {AUG})) & (w_train > 0))
    pred = np.zeros(len(te))
    for s in TEST_SEEDS:
        ds = lgb.Dataset(tr.iloc[idx][FEATS], y_train[idx], weight=w_train[idx])
        mdl = lgb.train({**params, "random_state": s}, ds, num_boost_round=rounds)
        pred += mdl.predict(te[FEATS]) / len(TEST_SEEDS)
    return pred


def write_sub(path: Path, ids: np.ndarray, probs: np.ndarray) -> None:
    pd.DataFrame({ID_COL: ids, SUB_PROB_COL: np.clip(probs, 1e-6, 1.0 - 1e-6)}).to_csv(path, index=False)
    rep = validate_submission(path)
    print(f"    -> {path.name}: valid={rep['valid']} {rep['errors'] if rep['errors'] else ''}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", nargs="+", default=DEFAULT_VARS, choices=list(VARIANTS))
    ap.add_argument("--lagy", nargs=3, type=float, default=None,
                    metavar=("C_LOGIT", "C_LAG", "C_HAS"), help="coeficientes del paso 3")
    args = ap.parse_args()
    start_log("paso6")
    subs_dir = RESULTS_DIR / "subs"
    subs_dir.mkdir(parents=True, exist_ok=True)

    tr, te = split_frames(add_lag_target(load_all_frames()))
    tmpl = pd.read_csv(DATA_DIR / "plantilla_envio.csv")
    assert (te[ID_COL].values == tmpl[ID_COL].values).all(), "El orden de test no coincide con la plantilla"
    folds = aug_folds(tr)
    va = tr[DATE_COL].values == OOT_VAL_MONTH
    y_val = tr[TARGET_COL].values[va]
    g_val = tr["PSEUDO_CLIENT_ID"].values[va]

    ens_oof = np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy")
    ens_test = np.load(OUTPUTS_DIR / "test_ensemble.npy")
    z_ens_oof, z_ens_test = clip_logit(ens_oof), clip_logit(ens_test)
    print(f"Ensemble de tu amigo: AUC disjoint agosto = {roc_auc_score(y_val, ens_oof):.5f}", flush=True)

    blend_folds = list(GroupKFold(n_splits=5).split(y_val, y_val, g_val))
    y_rel, w_rel = relabel_july(tr)
    y_orig, w_orig = tr[TARGET_COL].values, np.ones(len(tr))
    summary = []

    for name in args.var:
        cfg = VARIANTS[name]
        t0 = time.time()
        print(f"\n>>> {name}", flush=True)
        y_tr, w_tr = (y_rel, w_rel) if cfg["relabel"] else (y_orig, w_orig)
        f_tr = tr[DATE_COL].values
        recent = cfg.get("recent", 1.0)
        w_oot = w_tr * np.where(f_tr == "2025-07-31", recent, 1.0)
        w_test = w_tr * np.where(f_tr == AUG, recent, 1.0)

        # 1. Validación disjoint
        oof = run_disjoint(tr, FEATS, cfg["months"], cfg["params"], cfg["r_oot"], folds,
                           y_train=y_tr, w_train=w_oot)
        np.save(subs_dir / f"oof_{name}.npy", oof)
        auc_var = roc_auc_score(y_val, oof)

        # 2. Mezcla con el ensemble, peso anidado
        z_var = clip_logit(oof)
        nested = np.zeros(len(y_val))
        ws = []
        for a, b in blend_folds:
            w = max(WEIGHTS, key=lambda w: roc_auc_score(y_val[a], (1 - w) * z_ens_oof[a] + w * z_var[a]))
            ws.append(float(w))
            nested[b] = (1 - w) * z_ens_oof[b] + w * z_var[b]
        w_final = float(np.mean(ws))
        boot = paired_boot(y_val, nested, ens_oof, g_val, n_boot=300)
        print(f"  AUC variante sola={auc_var:.5f} | pesos por fold={np.round(ws, 2)} -> w={w_final:.3f}", flush=True)
        print(f"  ensemble+variante AUC anidado={roc_auc_score(y_val, nested):.5f} | vs ensemble {fmt_boot(boot)}", flush=True)

        # 3. Modelo final y submission
        test_pred = fit_full_predict(tr, te, cfg["months"], cfg["params"], cfg["r_test"], y_tr, w_test)
        np.save(subs_dir / f"test_{name}.npy", test_pred)
        z_blend = (1 - w_final) * z_ens_test + w_final * clip_logit(test_pred)
        p_blend = expit(z_blend)
        print(f"  test: Spearman variante vs ensemble={spearmanr(test_pred, ens_test)[0]:.4f} | "
              f"blend vs ensemble={spearmanr(p_blend, ens_test)[0]:.4f}", flush=True)
        write_sub(subs_dir / f"sub_{name}.csv", tmpl[ID_COL].values, p_blend)

        if args.lagy is not None:
            c0, c1, c2 = args.lagy
            z_adj = c0 * z_blend + c1 * te["LAG1_TARGET"].fillna(0.0).values + c2 * te["HAS_LAG1"].values
            write_sub(subs_dir / f"sub_{name}_lagy.csv", tmpl[ID_COL].values, expit(z_adj - (z_adj.mean() - z_blend.mean())))

        summary.append((name, auc_var, roc_auc_score(y_val, nested), w_final, boot["diff"], boot["ic_lo"], boot["ic_hi"]))
        print(f"  ({time.time() - t0:.0f}s)", flush=True)

    print("\n=== RESUMEN (ordenado por ganancia sobre el ensemble) ===")
    print(f"  {'variante':20s} {'AUC sola':>9s} {'AUC blend':>10s} {'peso':>6s} {'ganancia':>9s}  IC95")
    for n, a, b, w, d, lo, hi in sorted(summary, key=lambda r: -r[4]):
        flag = "  <- mejora real" if lo > 0 else ""
        print(f"  {n:20s} {a:9.5f} {b:10.5f} {w:6.3f} {d:+9.5f}  [{lo:+.5f}, {hi:+.5f}]{flag}")


if __name__ == "__main__":
    main()
