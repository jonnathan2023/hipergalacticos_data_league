"""TODO EN UNO (parte 3, la última prueba).

Punto de partida = el mejor submission hasta ahora: resultados/subs2/sub_ranking.csv
    (ensemble de tu amigo + julio_corr_grande + modelo de ranking)

Ideas:
  1. pipeline_corregido  Reentrena el LightGBM de tu amigo (LGB_Reg, LGB_ET, LGB_Lag1, mismos parámetros,
                         variables y pesos 0.30/0.20/0.50) con la etiqueta de julio CORREGIDA, y lo reemplaza
                         dentro del ensemble. Es aplicar el hallazgo de julio a todo el pipeline.
                         (CatBoost no se reentrena: pesa solo 0.04 en el ensemble y es lento.)
  2. semillas10          julio_corr_grande con 10 semillas en vez de 3 (menos ruido en septiembre).
  4. peso_adversarial    Más peso a los clientes de entrenamiento que se parecen al mes a predecir
                         (sin las variables con efecto de calendario).

Al final arma `final_todo`: incluye la 1 y la 4 solo si ganan en >= 90 % de los remuestreos, y la 2 siempre
(solo reduce ruido). Todos los submissions salen también en versión _lagy.

Requiere haber corrido mejorar_auc.py y mejorar_auc_2.py antes.

Salidas:
  resultados/subs3/sub_<idea>.csv (+ _lagy)
  resultados/mejora3_salida.txt   -> pásaselo a Claude

Uso:  botón ▶ en VS Code, o  python src/mejorar_auc_3.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import ID_COL, OUTPUTS_DIR, SUB_PROB_COL  # noqa: E402
from src.mejorar_auc_2 import FEATS, W_JCG, Ctx, clip_logit  # noqa: E402
from src.model_lgbm import LAG1_FEATURES, SELECTED_FEATURES  # noqa: E402
from src.paso4_experimentos import BASE_LGB, JUN_JUL, LGB_BIG, LGB_LAG, LGB_REG, MAY_JUL, run_disjoint  # noqa: E402
from src.utils_eval import RESULTS_DIR, fmt_boot, paired_boot, start_log  # noqa: E402

AUG = "2025-08-31"
W_RANK = 0.20          # peso del modelo de ranking en sub_ranking (salida de mejorar_auc_2)
W_LGBM_ENS = 0.81      # peso de lgbm dentro del ensemble de tu amigo (ensemble_metrics.json)
SEEDS3 = (42, 1337, 2025)
SEEDS10 = (42, 1337, 2025, 7, 11, 77, 123, 777, 999, 2024)

LGB_ET = {**BASE_LGB, "learning_rate": 0.035, "extra_trees": True, "num_leaves": 24, "max_depth": 6,
          "min_child_samples": 300, "colsample_bytree": 0.65, "subsample": 0.80, "reg_alpha": 5.0, "reg_lambda": 40.0}
FRIEND_LGBM = {
    "lgb_reg": dict(feats=SELECTED_FEATURES, months=MAY_JUL, params=LGB_REG, r_oot=885, r_test=940, w=0.30),
    "lgb_et": dict(feats=SELECTED_FEATURES, months=MAY_JUL, params=LGB_ET, r_oot=1285, r_test=1350, w=0.20),
    "lgb_lag1": dict(feats=SELECTED_FEATURES + LAG1_FEATURES, months=JUN_JUL, params=LGB_LAG, r_oot=630, r_test=740, w=0.50),
}
# variables con efecto de calendario (30/31 días): fuera del modelo adversarial
CALENDAR_FEATS = {"MESES_VIG_CREORI_MIN", "ANTIGUEDAD_PRIMER_DESEM_ENT", "ELAPSED_TERM_FRAC", "TENURE_SPAN_ENT",
                  "DESEM_FREQ_60M", "ACTIVE_DENSITY_60M"}


def fit_full(c: Ctx, feats, months, params, rounds, seeds, weights=None) -> np.ndarray:
    """Modelo final: meses de `months` + agosto, julio corregido, promedio de semillas -> septiembre."""
    w_all = c.w_rel if weights is None else c.w_rel * weights
    idx = np.flatnonzero(np.isin(c.f, list(months | {AUG})) & (w_all > 0))
    pred = np.zeros(len(c.te))
    for s in seeds:
        ds = lgb.Dataset(c.tr.iloc[idx][feats], c.y_rel[idx], weight=w_all[idx])
        pred += lgb.train({**params, "random_state": s}, ds, num_boost_round=rounds).predict(c.te[feats]) / len(seeds)
    return pred


def adversarial_weights(c: Ctx, source: np.ndarray, target_df: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Peso por fila de `source` = cuánto se parece al mes objetivo (p/(1-p) con predicción fuera de fold)."""
    feats = [f for f in FEATS if f not in CALENDAR_FEATS]
    src = c.tr.iloc[source][feats]
    X = pd.concat([src, target_df[feats]], ignore_index=True)
    y = np.r_[np.zeros(len(src)), np.ones(len(target_df))]
    p = np.zeros(len(X))
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 200,
              "verbose": -1, "n_jobs": 8, "random_state": 0}
    for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(X, y):
        p[b] = lgb.train(params, lgb.Dataset(X.iloc[a], y[a]), num_boost_round=200).predict(X.iloc[b])
    auc = roc_auc_score(y, p)
    ps = np.clip(p[: len(src)], 0.01, 0.99)
    w = ps / (1 - ps)
    w = np.clip(w / w.mean(), 0.3, 3.0)
    w = w / w.mean()
    out = np.ones(len(c.tr))
    out[source] = w
    return out, auc


def main() -> None:
    start_log("mejora3")
    c = Ctx()
    c.out_dir = RESULTS_DIR / "subs3"
    c.out_dir.mkdir(parents=True, exist_ok=True)
    subs = RESULTS_DIR / "subs"

    rank_sub = pd.read_csv(RESULTS_DIR / "subs2" / "sub_ranking.csv")
    assert (rank_sub[ID_COL].values == c.tmpl[ID_COL].values).all()
    z_rank_test = clip_logit(rank_sub[SUB_PROB_COL].values)
    keep: dict[str, np.ndarray] = {}   # cambios en logit sobre z_rank_test que entran a final_todo

    # ------------------------------------------------------------------ 1
    t0 = time.time()
    print("\n>>> IDEA 1: LightGBM de tu amigo reentrenado con julio corregido (reemplaza al original)", flush=True)
    oof_c = np.zeros(c.va.sum())
    test_c = np.zeros(len(c.te))
    for name, cfg in FRIEND_LGBM.items():
        print(f"  {name}:", flush=True)
        o = run_disjoint(c.tr, cfg["feats"], cfg["months"], cfg["params"], cfg["r_oot"], c.folds,
                         y_train=c.y_rel, w_train=c.w_rel)
        print(f"    {name} corregido AUC disjoint={roc_auc_score(c.y, o):.5f}", flush=True)
        oof_c += cfg["w"] * o
        test_c += cfg["w"] * fit_full(c, cfg["feats"], cfg["months"], cfg["params"], cfg["r_test"], SEEDS3)
    lgbm_orig_oof = np.load(OUTPUTS_DIR / "oof_lgbm_disjoint.npy")
    lgbm_orig_test = np.load(OUTPUTS_DIR / "test_lgbm.npy")
    r = paired_boot(c.y, oof_c, lgbm_orig_oof, c.g, n_boot=300)
    print(f"  LGBM corregido={roc_auc_score(c.y, oof_c):.5f} vs LGBM de tu amigo={roc_auc_score(c.y, lgbm_orig_oof):.5f} | {fmt_boot(r)}", flush=True)
    # reemplazo dentro del ensemble (álgebra en logit): z_ens_nuevo = z_ens + 0.81*(z_lgbm_corr - z_lgbm_orig)
    d_oof = W_LGBM_ENS * (clip_logit(oof_c) - clip_logit(lgbm_orig_oof))
    d_test = W_LGBM_ENS * (clip_logit(test_c) - clip_logit(lgbm_orig_test))
    nested_like = c.z_base_oof + (1 - W_JCG) * d_oof
    r1 = c.report("pipeline_corregido", nested_like)
    delta1 = (1 - W_RANK) * (1 - W_JCG) * d_test
    c.write("pipeline_corregido", z_rank_test + delta1)
    if r1["p_a_gana"] >= 0.9:
        keep["pipeline_corregido"] = delta1
    print(f"  ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ 2
    t0 = time.time()
    print("\n>>> IDEA 2: julio_corr_grande con 10 semillas", flush=True)
    jcg3 = np.load(subs / "test_julio_corr_grande.npy")
    jcg10 = fit_full(c, FEATS, MAY_JUL, LGB_BIG, 1280, SEEDS10)
    print(f"  Spearman 10 semillas vs 3 semillas={spearmanr(jcg10, jcg3)[0]:.5f} (no se valida: solo quita ruido)", flush=True)
    delta2 = (1 - W_RANK) * W_JCG * (clip_logit(jcg10) - clip_logit(jcg3))
    c.write("semillas10", z_rank_test + delta2)
    keep["semillas10"] = delta2
    print(f"  ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ 4
    t0 = time.time()
    print("\n>>> IDEA 4: más peso a clientes parecidos al mes a predecir", flush=True)
    src_val = np.flatnonzero(np.isin(c.f, list(MAY_JUL)))
    w_val, auc_val = adversarial_weights(c, src_val, c.tr.iloc[np.flatnonzero(c.va)])
    print(f"  adversarial may-jul vs agosto AUC={auc_val:.4f} | pesos: p5={np.percentile(w_val[src_val], 5):.2f} "
          f"mediana={np.median(w_val[src_val]):.2f} p95={np.percentile(w_val[src_val], 95):.2f}", flush=True)
    oof_a = run_disjoint(c.tr, FEATS, MAY_JUL, LGB_REG, 885, c.folds, y_train=c.y_rel, w_train=c.w_rel * w_val)
    ref = np.load(subs / "oof_julio_corr.npy")
    r = paired_boot(c.y, oof_a, ref, c.g, n_boot=300)
    print(f"  con pesos AUC={roc_auc_score(c.y, oof_a):.5f} | vs mismo modelo sin pesos {fmt_boot(r)}", flush=True)
    nested, w, _ = c.nested_blend(clip_logit(oof_a))
    r4 = c.report("peso_adversarial", nested, extra=f"(peso={w:.2f})")
    src_test = np.flatnonzero(np.isin(c.f, list(MAY_JUL | {AUG})))
    w_test, auc_test = adversarial_weights(c, src_test, c.te)
    print(f"  adversarial may-ago vs septiembre AUC={auc_test:.4f}", flush=True)
    test_a = fit_full(c, FEATS, MAY_JUL, LGB_REG, 940, SEEDS3, weights=w_test)
    z4 = (1 - w) * z_rank_test + w * clip_logit(test_a)
    c.write("peso_adversarial", z4)
    if r4["p_a_gana"] >= 0.9 and w > 0:
        keep["peso_adversarial"] = z4 - z_rank_test
    print(f"  ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ final
    print(f"\n>>> FINAL: sub_ranking + {list(keep)}", flush=True)
    z_final = z_rank_test + sum(keep.values())
    print(f"  Spearman final vs sub_ranking={spearmanr(z_final, z_rank_test)[0]:.5f}", flush=True)
    c.write("final_todo", z_final)

    print("\n=== RESUMEN: cuánto suma cada idea (validación en agosto) ===")
    for n, d, lo, hi, p in sorted(c.summary, key=lambda r: -r[1]):
        flag = "  <- mejora real" if lo > 0 else ("  <- probable" if p >= 0.9 else "")
        print(f"  {n:22s} {d:+.5f}  IC95 [{lo:+.5f}, {hi:+.5f}]  P(gana)={p:.2f}{flag}")
    print("  semillas10             (no se valida; solo reduce ruido)")
    print("\nLISTO. Pásale a Claude el archivo resultados/mejora3_salida.txt")


if __name__ == "__main__":
    main()
