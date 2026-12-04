"""TODO EN UNO (parte 6) — historial de targets: mes anterior + hace 2 meses.

Hoy usamos LAG1 = "¿pidió crédito el mes pasado?". Aquí se agrega LAG2 = "¿pidió hace 2 meses?".

Significado (siempre desembolsos ya ocurridos, información pasada y legítima):
  fila de SEPTIEMBRE (test):  LAG1 = y_Aug = desembolsó en septiembre
                              LAG2 = y_Jul CORREGIDO = desembolsó en agosto (ambiguos -> sin dato)
  fila de JULIO (validación): LAG1 = y_Jun = desembolsó en julio
                              LAG2 = y_May = desembolsó en junio
                              target = julio CORREGIDO = desembolsó en agosto
Julio es el único mes donde LAG1, LAG2 y el target están limpios a la vez -> ahí se valida.

Pasos:
1. Modelo base sin rezagos de target: LightGBM entrenado con junio (otros clientes) -> predice julio.
2. Ajuste posterior (regresión logística, fuera de fold) en julio:
     A = [base, LAG1, HAS1]               (lo que usamos hoy)
     B = [base, LAG1, HAS1, LAG2, HAS2]   (con historial)
3. Bootstrap pareado B vs A. Si B suma, aplica sus coeficientes a sub_ranking -> sub_historial_lagy.csv

Requiere haber corrido mejorar_auc.py y mejorar_auc_2.py.  (~3-5 min)
Salidas: resultados/subs6/sub_historial_lagy.csv y resultados/mejora6_salida.txt
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, ID_COL, SUB_PROB_COL, TARGET_COL, validate_submission  # noqa: E402
from src.mejorar_auc_2 import FEATS, Ctx, clip_logit  # noqa: E402
from src.paso3_ajuste_lag_target import JUN_PARAMS, JUN_ROUNDS  # noqa: E402
from src.utils_eval import RESULTS_DIR, fmt_boot, lag_merge, paired_boot, start_log  # noqa: E402

JUN, JUL = "2025-06-30", "2025-07-31"


def add_lag2(c: Ctx) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """LAG2 (target de hace 2 meses, con julio corregido) y HAS2 para train y test."""
    cols = [DATE_COL, "MONTH_IDX", "PSEUDO_CLIENT_ID"]
    allc = pd.concat([
        c.tr[cols].assign(Y_REL=c.y_rel.astype(float), W_REL=c.w_rel),
        c.te[cols].assign(Y_REL=np.nan, W_REL=np.nan),
    ], ignore_index=True)
    m = lag_merge(allc, ["Y_REL", "W_REL"], 2, "L2_")
    lag2 = np.where(m["L2_W_REL"].values > 0, m["L2_Y_REL"].values, np.nan)
    has2 = (m["_SEEN"].notna().values & (m["L2_W_REL"].values > 0)).astype(float)  # ambiguos = sin dato
    n = len(c.tr)
    return lag2[:n], has2[:n], lag2[n:], has2[n:]


def main() -> None:
    t0 = time.time()
    start_log("mejora6")
    c = Ctx()
    out_dir = RESULTS_DIR / "subs6"
    out_dir.mkdir(parents=True, exist_ok=True)
    lag2_tr, has2_tr, lag2_te, has2_te = add_lag2(c)

    # ---------- 1. base sin rezagos: junio (otros clientes) -> julio corregido
    y_orig = c.tr[TARGET_COL].values
    jun, jul = c.f == JUN, c.f == JUL
    val_ok = jul & (c.w_rel > 0)
    p_base = np.full(len(c.tr), np.nan)
    for k, (ti, vi) in enumerate(GroupKFold(n_splits=5).split(c.tr, y_orig, c.tr["PSEUDO_CLIENT_ID"])):
        ti_j, vi_j = ti[jun[ti]], vi[val_ok[vi]]
        mdl = lgb.train(JUN_PARAMS, lgb.Dataset(c.tr.iloc[ti_j][FEATS], y_orig[ti_j]), num_boost_round=JUN_ROUNDS)
        p_base[vi_j] = mdl.predict(c.tr.iloc[vi_j][FEATS])
        print(f"    fold {k + 1}/5 listo ({time.time() - t0:.0f}s)", flush=True)

    m = val_ok
    y, g = c.y_rel[m], c.tr["PSEUDO_CLIENT_ID"].values[m]
    z = clip_logit(p_base[m])
    lag1 = c.tr["LAG1_TARGET"].fillna(0.0).values[m]
    has1 = c.tr["HAS_LAG1"].values[m]
    lag2 = np.nan_to_num(lag2_tr[m], nan=0.0)
    has2 = has2_tr[m]
    print(f"\n  julio: cobertura LAG1={has1.mean():.3f} LAG2={has2.mean():.3f} | "
          f"P(y=1|LAG2=1)={y[(has2 == 1) & (lag2 == 1)].mean():.3f} P(y=1|LAG2=0)={y[(has2 == 1) & (lag2 == 0)].mean():.3f}", flush=True)

    # ---------- 2. ajustes posteriores fuera de fold
    folds = list(GroupKFold(n_splits=5).split(y, y, g))

    def posthoc(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out, coefs = np.zeros(len(y)), []
        for a, b in folds:
            lr = LogisticRegression(C=10.0, max_iter=2000).fit(X[a], y[a])
            out[b] = lr.decision_function(X[b])
            coefs.append(lr.coef_[0])
        return out, np.mean(coefs, axis=0)

    pa, ca = posthoc(np.column_stack([z, lag1, has1]))
    pb, cb = posthoc(np.column_stack([z, lag1, has1, lag2, has2]))
    print(f"\n  AUC julio: base={roc_auc_score(y, z):.5f} | A (mes anterior)={roc_auc_score(y, pa):.5f} | "
          f"B (+ hace 2 meses)={roc_auc_score(y, pb):.5f}", flush=True)
    print(f"    A - base : {fmt_boot(paired_boot(y, pa, z, g, n_boot=400))}", flush=True)
    print(f"    B - base : {fmt_boot(paired_boot(y, pb, z, g, n_boot=400))}", flush=True)
    rb = paired_boot(y, pb, pa, g, n_boot=400)
    print(f"    B - A    : {fmt_boot(rb)}   <- lo que suma el historial", flush=True)
    print(f"  coef A [base, lag1, has1]             = {np.round(ca, 4)}", flush=True)
    print(f"  coef B [base, lag1, has1, lag2, has2] = {np.round(cb, 4)}", flush=True)

    # ---------- 3. submission
    rank_sub = pd.read_csv(RESULTS_DIR / "subs2" / "sub_ranking.csv")
    lagy_sub = pd.read_csv(RESULTS_DIR / "subs2" / "sub_ranking_lagy.csv")
    assert (rank_sub[ID_COL].values == c.tmpl[ID_COL].values).all()
    z_rank = clip_logit(rank_sub[SUB_PROB_COL].values)
    l1 = c.te["LAG1_TARGET"].fillna(0.0).values
    h1 = c.te["HAS_LAG1"].values
    l2 = np.nan_to_num(lag2_te, nan=0.0)
    print(f"\n  septiembre: cobertura LAG2={has2_te.mean():.3f} | con LAG2=1: {int(l2.sum())} clientes", flush=True)
    zf = cb[0] * z_rank + cb[1] * l1 + cb[2] * h1 + cb[3] * l2 + cb[4] * has2_te
    zf = zf - (zf.mean() - z_rank.mean())
    prob = np.clip(expit(zf), 1e-6, 1 - 1e-6)
    out = out_dir / "sub_historial_lagy.csv"
    pd.DataFrame({ID_COL: c.tmpl[ID_COL].values, SUB_PROB_COL: prob}).to_csv(out, index=False)
    print(f"  {out.name}: valid={validate_submission(out)['valid']} | "
          f"Spearman vs sub_ranking_lagy (el subido)={spearmanr(prob, lagy_sub[SUB_PROB_COL])[0]:.5f}", flush=True)

    print("\n=== VEREDICTO ===")
    if rb["ic_lo"] > 0:
        print("  El historial SUMA (mejora real). Subir resultados/subs6/sub_historial_lagy.csv")
    elif rb["p_a_gana"] >= 0.9:
        print("  El historial PROBABLEMENTE suma. Se puede subir sub_historial_lagy.csv")
    else:
        print("  El historial NO suma lo suficiente. Quedarse con sub_ranking_lagy.csv")
    print(f"\nLISTO en {time.time() - t0:.0f}s. Pásale a Claude el archivo resultados/mejora6_salida.txt")


if __name__ == "__main__":
    main()
