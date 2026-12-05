"""Replica sub_ranking_lagy.csv (public 0.725772) desde cero, en un solo script.

Necesita (lo que ya existe en el repo):
  - data/entrenamiento.csv, data/prueba.csv, data/plantilla_envio.csv  (los CSV reales, no los punteros de LFS)
  - src/data_prep.py, src/model_lgbm.py
  - outputs/oof_ensemble_disjoint.npy y outputs/test_ensemble.npy  (salen de ensemble.py)

Qué hace (en orden):
  1. Variables de model_lgbm.py + target del mes anterior (LAG1_TARGET) + etiqueta de julio corregida.
  2. julio_corr_grande: LightGBM grande entrenado con julio corregido a 1 mes.
  3. ranking: LightGBM con objetivo rank_xendcg (ordena clientes, que es lo que mide el AUC).
  4. Mezcla en logit:  base = 0.83*ensemble + 0.17*julio_corr_grande
                       final = 0.80*base + 0.20*ranking
  5. Ajuste por el target del mes anterior:  0.9287*final + 0.1843*LAG1_TARGET - 0.0385*HAS_LAG1
  6. Escribe submissions/sub_ranking_lagy.csv y lo valida contra la plantilla.
  7. Lo compara con el que se subió a Kaggle (si encuentra submissions/sub_ranking_lagy_SUBIDO.csv)
     y dice IGUAL / PRÁCTICAMENTE IGUAL / DIFERENTE.

Los pesos (0.17, 0.20) y coeficientes (0.9287, 0.1843, -0.0385) se eligieron con validación disjoint
por cliente en agosto (pesos anidados) y en junio (ajuste del target anterior). Con --recalcular
se vuelven a estimar en vez de usar los fijos.

Por qué cada pieza (para defenderlo en la presencial):
  - Julio corregido: y_Jul cubre agosto+septiembre (28.4 % de positivos vs ~18-19 % del resto).
    Cruzándolo con y_Aug se reconstruye "desembolsó solo en agosto"; la tasa corregida queda en 18.8 %.
  - Target del mes anterior: y_Aug = desembolso DURANTE septiembre, conocido al corte (30-sep).
    Es legítimo para predecir octubre. En agosto no se usa (y_Jul se solapa con y_Aug).
  - Ranking: entrenado con otro objetivo, se equivoca en clientes distintos y suma al mezclarlo.

Tiempo: ~15-20 min.
Uso:  python src/replicar_sub_ranking.py
      python src/replicar_sub_ranking.py --recalcular                   # re-estima pesos y coeficientes
      python src/replicar_sub_ranking.py --comparar ruta/al/sub_ranking_lagy.csv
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
    OOT_VAL_MONTH,
    OUTPUTS_DIR,
    SUB_PROB_COL,
    SUBMISSIONS_DIR,
    TARGET_COL,
    clean_base_features,
    load_raw_data,
    validate_submission,
)
from src.model_lgbm import LAG1_FEATURES, SELECTED_FEATURES, build_lgbm_features  # noqa: E402

# ---------------------------------------------------------------------------
# Configuración (la misma que generó el submission de 0.725772)
# ---------------------------------------------------------------------------
FEATS = SELECTED_FEATURES + LAG1_FEATURES
MAY, JUN, JUL, AUG = "2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31"
MAY_JUL = {MAY, JUN, JUL}
MAY_AUG = MAY_JUL | {AUG}
AUG_IDX = 3
SEEDS = (42, 1337, 2025)

W_JCG, W_RANK = 0.17, 0.20
LAGY = (0.9287, 0.1843, -0.0385)

BASE_LGB = {"objective": "binary", "metric": "auc", "boosting_type": "gbdt", "subsample_freq": 1, "n_jobs": 8, "verbose": -1}
LGB_BIG = {**BASE_LGB, "learning_rate": 0.035, "num_leaves": 48, "max_depth": 7, "min_child_samples": 250,
           "colsample_bytree": 0.50, "subsample": 0.75, "reg_alpha": 5.0, "reg_lambda": 30.0}
JCG_ROUNDS_OOT, JCG_ROUNDS_TEST = 1200, 1280
LGB_RANK = {**BASE_LGB, "objective": "rank_xendcg", "metric": "ndcg", "learning_rate": 0.035, "num_leaves": 23,
            "max_depth": 5, "min_child_samples": 300, "colsample_bytree": 0.50, "subsample": 0.75,
            "reg_alpha": 0.0, "reg_lambda": 1.0, "min_split_gain": 0.0}
RANK_ROUNDS_OOT, RANK_ROUNDS_TEST, RANK_GROUP = 885, 940, 2000
JUN_PARAMS = {**BASE_LGB, "learning_rate": 0.05, "num_leaves": 23, "max_depth": 5, "min_child_samples": 200,
              "colsample_bytree": 0.50, "subsample": 0.75, "reg_alpha": 5.0, "reg_lambda": 20.0, "random_state": 42}
GRID = np.linspace(0.0, 0.6, 13)

# Archivo que se subió a Kaggle (public 0.725772). Si existe en alguna de estas rutas, se compara solo.
REF_CANDIDATES = [
    PROJECT_ROOT / "submissions" / "sub_ranking_lagy_SUBIDO.csv",
    PROJECT_ROOT / "resultados" / "subs2" / "sub_ranking_lagy.csv",
]


def clip_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def lag_merge(df: pd.DataFrame, cols: list[str], lag: int, prefix: str) -> pd.DataFrame:
    """Valores del mismo PSEUDO_CLIENT_ID `lag` meses atrás (lag=1) o adelante (lag=-1); solo IDs únicos en su mes."""
    cnt = df.groupby([DATE_COL, "PSEUDO_CLIENT_ID"])[DATE_COL].transform("size")
    uniq = df.loc[cnt == 1, ["MONTH_IDX", "PSEUDO_CLIENT_ID"] + cols].copy()
    uniq["MONTH_IDX"] = uniq["MONTH_IDX"].astype(int) + lag
    uniq["_SEEN"] = 1.0
    uniq = uniq.rename(columns={c: f"{prefix}{c}" for c in cols})
    left = df[["MONTH_IDX", "PSEUDO_CLIENT_ID"]].copy()
    left["MONTH_IDX"] = left["MONTH_IDX"].astype(int)
    out = left.merge(uniq, on=["MONTH_IDX", "PSEUDO_CLIENT_ID"], how="left").drop(columns=["MONTH_IDX", "PSEUDO_CLIENT_ID"])
    out.index = df.index
    out.loc[(cnt != 1).values, :] = np.nan
    return out


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_raw, te_raw, _ = load_raw_data()
    tr, te = clean_base_features(tr_raw, te_raw, cat_mode="category")
    tr_fe, te_fe = build_lgbm_features(tr, te)
    allx = pd.concat([tr_fe.assign(_IS_TEST=0), te_fe.assign(_IS_TEST=1)], ignore_index=True)

    # target del mes anterior (NaN en agosto: y_Jul está contaminado)
    m = lag_merge(allx, [TARGET_COL], 1, "L1_")
    lag = m[f"L1_{TARGET_COL}"].values.astype(float)
    lag[allx["MONTH_IDX"].values == AUG_IDX] = np.nan
    allx["LAG1_TARGET"] = lag
    allx["HAS_LAG1"] = m["_SEEN"].notna().astype(float).values

    tr = allx[allx["_IS_TEST"] == 0].drop(columns="_IS_TEST").reset_index(drop=True)
    te = allx[allx["_IS_TEST"] == 1].drop(columns="_IS_TEST").reset_index(drop=True)
    tr[TARGET_COL] = tr[TARGET_COL].astype(int)
    return tr, te


def relabel_july(tr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Etiqueta de julio a 1 mes: y_Jul=1 & (y_Aug=0 o no aparece en agosto) -> 1; y_Jul=1 & y_Aug=1 -> ambiguo (peso 0)."""
    f = tr[DATE_COL].values
    y = tr[TARGET_COL].values.copy()
    nx = lag_merge(tr, [TARGET_COL], -1, "N_")
    amb = (f == JUL) & (y == 1) & nx["_SEEN"].notna().values & (nx[f"N_{TARGET_COL}"].values == 1)
    w = np.where(amb, 0.0, 1.0)
    jul = f == JUL
    print(f"  julio: tasa original={y[jul].mean():.3f} | ambiguos={amb[jul].mean():.3f} | corregida={y[jul & ~amb].mean():.3f}", flush=True)
    return y, w


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def rank_dataset(tr, idx, y, seed) -> lgb.Dataset:
    """Ordena por mes y arma grupos aleatorios de ~2000 filas dentro de cada mes (requisito de rank_xendcg)."""
    f = tr[DATE_COL].values
    rng = np.random.default_rng(seed)
    idx = idx[np.lexsort((rng.random(len(idx)), f[idx]))]
    mo = pd.factorize(f[idx])[0]
    within = pd.Series(mo).groupby(mo).cumcount().values
    _, sizes = np.unique(mo * 1_000_000 + within // RANK_GROUP, return_counts=True)
    return lgb.Dataset(tr.iloc[idx][FEATS], y[idx], group=sizes)


def train_predict(kind: str, tr, idx, y, w, x_eval: pd.DataFrame, rounds: int, seeds) -> np.ndarray:
    pred = np.zeros(len(x_eval))
    for s in seeds:
        if kind == "jcg":
            ds = lgb.Dataset(tr.iloc[idx][FEATS], y[idx], weight=w[idx])
            mdl = lgb.train({**LGB_BIG, "random_state": s}, ds, num_boost_round=rounds)
        else:
            mdl = lgb.train({**LGB_RANK, "random_state": s}, rank_dataset(tr, idx, y, s), num_boost_round=rounds)
        pred += mdl.predict(x_eval[FEATS]) / len(seeds)
    return pred


def disjoint_oof(kind, tr, y, w, folds, rounds) -> np.ndarray:
    """Validación disjoint por cliente: mayo-julio (4 folds de clientes) -> agosto (5.º fold). Mismos folds que model_lgbm.py."""
    f = tr[DATE_COL].values
    val_idx = np.flatnonzero(f == OOT_VAL_MONTH)
    pos = np.full(len(tr), -1)
    pos[val_idx] = np.arange(len(val_idx))
    oof = np.zeros(len(val_idx))
    for k, (ti, vi) in enumerate(folds):
        ti = ti[np.isin(f[ti], list(MAY_JUL)) & (w[ti] > 0)]
        oof[pos[vi]] = train_predict(kind, tr, ti, y, w, tr.iloc[vi], rounds, (42,))
        print(f"    {kind} fold {k + 1}/5", flush=True)
    return oof


def nested_weight(y, g, z_base, z_new) -> tuple[float, np.ndarray]:
    nested, ws = np.zeros(len(y)), []
    for a, b in GroupKFold(n_splits=5).split(y, y, g):
        wb = max(GRID, key=lambda w: roc_auc_score(y[a], (1 - w) * z_base[a] + w * z_new[a]))
        ws.append(wb)
        nested[b] = (1 - wb) * z_base[b] + wb * z_new[b]
    return float(np.mean(ws)), nested


def lag_coefficients(tr) -> np.ndarray:
    """Coeficientes del ajuste por el target anterior, estimados en junio (rezago y target limpios)."""
    jun = tr[tr[DATE_COL] == JUN].reset_index(drop=True)
    y, g = jun[TARGET_COL].values, jun["PSEUDO_CLIENT_ID"].values
    folds = list(GroupKFold(n_splits=5).split(jun, y, g))
    base = np.zeros(len(jun))
    for a, b in folds:
        base[b] = lgb.train(JUN_PARAMS, lgb.Dataset(jun.iloc[a][FEATS], y[a]), num_boost_round=400).predict(jun.iloc[b][FEATS])
    X = np.column_stack([clip_logit(base), jun["LAG1_TARGET"].fillna(0.0).values, jun["HAS_LAG1"].values])
    coefs, post = [], np.zeros(len(jun))
    for a, b in folds:
        lr = LogisticRegression(C=10.0, max_iter=1000).fit(X[a], y[a])
        post[b] = lr.decision_function(X[b])
        coefs.append(lr.coef_[0])
    print(f"  junio: AUC base={roc_auc_score(y, base):.5f} | con ajuste={roc_auc_score(y, post):.5f}", flush=True)
    return np.mean(coefs, axis=0)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recalcular", action="store_true", help="re-estima pesos y coeficientes en vez de usar los fijos")
    ap.add_argument("--comparar", type=str, default=None, help="CSV de referencia para comparar (p. ej. el que se subió)")
    args = ap.parse_args()
    t0 = time.time()

    print("1. Cargando datos y variables...", flush=True)
    tr, te = load_frames()
    tmpl = pd.read_csv(DATA_DIR / "plantilla_envio.csv")
    assert (te[ID_COL].values == tmpl[ID_COL].values).all(), "El orden de test no coincide con la plantilla"
    y_rel, w_rel = relabel_july(tr)
    f = tr[DATE_COL].values
    va = f == OOT_VAL_MONTH
    y_val, g_val = tr[TARGET_COL].values[va], tr["PSEUDO_CLIENT_ID"].values[va]
    folds = [(ti, vi[f[vi] == OOT_VAL_MONTH]) for ti, vi in GroupKFold(n_splits=5).split(tr, tr[TARGET_COL], tr["PSEUDO_CLIENT_ID"])]

    z_ens_oof = clip_logit(np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy"))
    z_ens_test = clip_logit(np.load(OUTPUTS_DIR / "test_ensemble.npy"))

    print("2. Validación disjoint en agosto (necesaria para la escala del ranking)...", flush=True)
    oof_jcg = disjoint_oof("jcg", tr, y_rel, w_rel, folds, JCG_ROUNDS_OOT)
    oof_rank = disjoint_oof("rank", tr, y_rel, w_rel, folds, RANK_ROUNDS_OOT)

    w_jcg, w_rank, lagy = W_JCG, W_RANK, LAGY
    if args.recalcular:
        w_jcg, _ = nested_weight(y_val, g_val, z_ens_oof, clip_logit(oof_jcg))
    z_base_oof = (1 - w_jcg) * z_ens_oof + w_jcg * clip_logit(oof_jcg)
    mu, sd = oof_rank.mean(), oof_rank.std()
    zb_mu, zb_sd = z_base_oof.mean(), z_base_oof.std()
    to_z = lambda s: (s - mu) / sd * zb_sd + zb_mu  # noqa: E731  (ranking a la escala de la base)
    if args.recalcular:
        w_rank, _ = nested_weight(y_val, g_val, z_base_oof, to_z(oof_rank))
        lagy = tuple(lag_coefficients(tr))
    z_final_oof = (1 - w_rank) * z_base_oof + w_rank * to_z(oof_rank)
    print(f"  AUC agosto: ensemble={roc_auc_score(y_val, z_ens_oof):.5f} | +julio_corr_grande={roc_auc_score(y_val, z_base_oof):.5f} "
          f"| +ranking={roc_auc_score(y_val, z_final_oof):.5f}", flush=True)
    print(f"  pesos: julio_corr_grande={w_jcg:.3f} ranking={w_rank:.3f} | ajuste lag={np.round(lagy, 4)}", flush=True)

    print("3. Modelos finales (mayo-agosto, 3 semillas) -> septiembre...", flush=True)
    full = np.flatnonzero(np.isin(f, list(MAY_AUG)) & (w_rel > 0))
    test_jcg = train_predict("jcg", tr, full, y_rel, w_rel, te, JCG_ROUNDS_TEST, SEEDS)
    test_rank = train_predict("rank", tr, full, y_rel, w_rel, te, RANK_ROUNDS_TEST, SEEDS)

    print("4. Mezcla y ajuste por el target del mes anterior...", flush=True)
    z_base = (1 - w_jcg) * z_ens_test + w_jcg * clip_logit(test_jcg)
    z_final = (1 - w_rank) * z_base + w_rank * to_z(test_rank)
    c0, c1, c2 = lagy
    z_adj = c0 * z_final + c1 * te["LAG1_TARGET"].fillna(0.0).values + c2 * te["HAS_LAG1"].values
    z_adj = z_adj - (z_adj.mean() - z_final.mean())
    prob = np.clip(expit(z_adj), 1e-6, 1.0 - 1e-6)

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    out = SUBMISSIONS_DIR / "sub_ranking_lagy.csv"
    pd.DataFrame({ID_COL: tmpl[ID_COL].values, SUB_PROB_COL: prob}).to_csv(out, index=False)
    rep = validate_submission(out)
    print(f"  {out} -> valid={rep['valid']} {rep['errors'] if rep['errors'] else ''}", flush=True)
    print(f"  Spearman vs ensemble original={spearmanr(prob, expit(z_ens_test))[0]:.4f}", flush=True)

    print("5. Comparación con el archivo que se subió a Kaggle...", flush=True)
    ref_path = Path(args.comparar) if args.comparar else next((p for p in REF_CANDIDATES if p.exists()), None)
    if ref_path is None or not ref_path.exists():
        print("  No encontré el archivo subido. Copia el sub_ranking_lagy.csv que subieron a "
              "submissions/sub_ranking_lagy_SUBIDO.csv y vuelve a correr.", flush=True)
    else:
        ref = pd.read_csv(ref_path)
        assert (ref[ID_COL].values == tmpl[ID_COL].values).all(), "El archivo de referencia tiene otro orden de IDs"
        rho = spearmanr(prob, ref[SUB_PROB_COL])[0]
        dmax = np.abs(prob - ref[SUB_PROB_COL].values).max()
        k = int(0.2 * len(prob))
        top = len(set(np.argsort(-prob)[:k]) & set(np.argsort(-ref[SUB_PROB_COL].values)[:k])) / k
        print(f"  vs {ref_path.name}: Spearman={rho:.6f} | dif. máx={dmax:.6f} | coincidencia top 20 %={top:.4f}", flush=True)
        if rho > 0.99999 and dmax < 1e-4:
            print("  >>> IGUAL al que se subió", flush=True)
        elif rho > 0.999:
            print("  >>> PRÁCTICAMENTE IGUAL (diferencias mínimas de decimales; el AUC no cambia de forma apreciable)", flush=True)
        else:
            print("  >>> DIFERENTE: revisar datos, .npy del ensemble o versión de LightGBM", flush=True)
    print(f"Listo en {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
