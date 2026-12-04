"""TODO EN UNO (parte 2) — 4 ideas nuevas, cada una validada y con su submission.

Punto de partida (BASE ACTUAL) = lo mejor que ya tenemos:
    ensemble de tu amigo + julio_corr_grande (peso 0.17)   [del paso 6]
Cada idea se mide por cuánto le SUMA a esa base, con bootstrap pareado por cliente.

Ideas (en el orden en que corren):
  2. segmento_nuevos  Tratamiento distinto para clientes sin mes anterior (los que peor se predicen):
                      otro componente con más peso para ellos y/o un ajuste de nivel. Usa OOF que ya existen.
  4. monotono         Restricciones monótonas en las variables clave (lógica de negocio).
  3. ranking          LightGBM entrenado para ORDENAR (rank_xendcg), que es lo que mide el AUC.
  1. lag_en_modelo    Target del mes anterior DENTRO del modelo. Validación honesta: entrena con junio
                      y valida en julio con la etiqueta corregida (rezago y etiqueta limpios en ambos).

Requiere: haber corrido mejorar_auc.py antes (usa resultados/subs/oof_julio_corr.npy,
oof_julio_corr_grande.npy y test_julio_corr_grande.npy).

Salidas:
  resultados/subs2/sub_<idea>.csv (+ _lagy)   -> submissions listos
  resultados/mejora2_salida.txt               -> pásaselo a Claude

Uso:  botón ▶ en VS Code, o  python src/mejorar_auc_2.py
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
    TARGET_COL,
    validate_submission,
)
from src.model_lgbm import LAG1_FEATURES, SELECTED_FEATURES  # noqa: E402
from src.paso3_ajuste_lag_target import JUN_PARAMS, JUN_ROUNDS  # noqa: E402
from src.paso4_experimentos import LGB_REG, MAY_JUL, relabel_july, run_disjoint  # noqa: E402
from src.paso6_variantes_submission import fit_full_predict  # noqa: E402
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
FEATS_LAG = FEATS + ["LAG1_TARGET", "HAS_LAG1"]
JUN, JUL, AUG = "2025-06-30", "2025-07-31", "2025-08-31"
W_JCG = 0.17                                # peso de julio_corr_grande en la base actual (paso 6)
LAGY = (0.9287, 0.1843, -0.0385)            # coeficientes de tu paso 3
SEEDS = (42, 1337, 2025)
GRID_W = np.linspace(0.0, 0.6, 13)
GRID_B = np.linspace(-0.4, 0.4, 17)


def clip_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


# ---------------------------------------------------------------------------
# Contexto compartido
# ---------------------------------------------------------------------------
class Ctx:
    def __init__(self) -> None:
        self.tr, self.te = split_frames(add_lag_target(load_all_frames()))
        self.tmpl = pd.read_csv(DATA_DIR / "plantilla_envio.csv")
        assert (self.te[ID_COL].values == self.tmpl[ID_COL].values).all()
        self.f = self.tr[DATE_COL].values
        self.va = self.f == OOT_VAL_MONTH
        self.y = self.tr[TARGET_COL].values[self.va]
        self.g = self.tr["PSEUDO_CLIENT_ID"].values[self.va]
        self.folds = aug_folds(self.tr)
        self.blend_folds = list(GroupKFold(n_splits=5).split(self.y, self.y, self.g))
        self.y_rel, self.w_rel = relabel_july(self.tr)

        subs = RESULTS_DIR / "subs"
        z_ens_oof = clip_logit(np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy"))
        z_ens_test = clip_logit(np.load(OUTPUTS_DIR / "test_ensemble.npy"))
        z_jcg_oof = clip_logit(np.load(subs / "oof_julio_corr_grande.npy"))
        z_jcg_test = clip_logit(np.load(subs / "test_julio_corr_grande.npy"))
        self.z_base_oof = (1 - W_JCG) * z_ens_oof + W_JCG * z_jcg_oof
        self.z_base_test = (1 - W_JCG) * z_ens_test + W_JCG * z_jcg_test
        self.out_dir = RESULTS_DIR / "subs2"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.summary: list[tuple] = []
        print(f"BASE ACTUAL (ensemble + julio_corr_grande): AUC agosto = {roc_auc_score(self.y, self.z_base_oof):.5f}", flush=True)

    def nested_blend(self, z_new: np.ndarray) -> tuple[np.ndarray, float, list[float]]:
        nested = np.zeros(len(self.y))
        ws = []
        for a, b in self.blend_folds:
            w = max(GRID_W, key=lambda w: roc_auc_score(self.y[a], (1 - w) * self.z_base_oof[a] + w * z_new[a]))
            ws.append(float(w))
            nested[b] = (1 - w) * self.z_base_oof[b] + w * z_new[b]
        return nested, float(np.mean(ws)), ws

    def report(self, name: str, nested: np.ndarray, extra: str = "") -> dict:
        r = paired_boot(self.y, nested, self.z_base_oof, self.g, n_boot=400)
        print(f"  [{name}] base+idea AUC anidado={roc_auc_score(self.y, nested):.5f} | vs BASE ACTUAL {fmt_boot(r)} {extra}", flush=True)
        self.summary.append((name, r["diff"], r["ic_lo"], r["ic_hi"], r["p_a_gana"]))
        return r

    def write(self, name: str, z_test: np.ndarray, with_lagy: bool = True) -> None:
        def _w(path: Path, z: np.ndarray) -> None:
            pd.DataFrame({ID_COL: self.tmpl[ID_COL].values, SUB_PROB_COL: np.clip(expit(z), 1e-6, 1 - 1e-6)}).to_csv(path, index=False)
            print(f"    -> {path.name}: valid={validate_submission(path)['valid']}", flush=True)
        _w(self.out_dir / f"sub_{name}.csv", z_test)
        if with_lagy:
            c0, c1, c2 = LAGY
            z = c0 * z_test + c1 * self.te["LAG1_TARGET"].fillna(0.0).values + c2 * self.te["HAS_LAG1"].values
            _w(self.out_dir / f"sub_{name}_lagy.csv", z - (z.mean() - z_test.mean()))


# ---------------------------------------------------------------------------
# Idea 2: clientes nuevos (sin mes anterior)
# ---------------------------------------------------------------------------
def idea_segmento(c: Ctx) -> None:
    print("\n>>> IDEA 2: tratamiento distinto para clientes nuevos", flush=True)
    nuevo = c.tr["HAS_LAG1"].values[c.va] == 0
    nuevo_te = c.te["HAS_LAG1"].values == 0
    print(f"  nuevos: {nuevo.mean():.3f} de agosto | {nuevo_te.mean():.3f} de septiembre", flush=True)
    print(f"  AUC base: nuevos={roc_auc_score(c.y[nuevo], c.z_base_oof[nuevo]):.5f} | recurrentes={roc_auc_score(c.y[~nuevo], c.z_base_oof[~nuevo]):.5f}", flush=True)

    comps = {n: (np.load(OUTPUTS_DIR / f"oof_{n}_disjoint.npy"), np.load(OUTPUTS_DIR / f"test_{n}.npy"))
             for n in ["lgbm", "catboost", "xgb_main", "xgb_lag1", "spline"]}
    comps["ninguno"] = (expit(c.z_base_oof), expit(c.z_base_test))  # solo ajuste de nivel

    best = None
    for name, (oof_c, test_c) in comps.items():
        z_c = clip_logit(oof_c)
        nested = c.z_base_oof.copy()
        params = []
        for a, b in c.blend_folds:
            def score(wb):
                w, bb = wb
                z = np.where(nuevo[a], (1 - w) * c.z_base_oof[a] + w * z_c[a] + bb, c.z_base_oof[a])
                return roc_auc_score(c.y[a], z)
            grid = [(w, bb) for w in (GRID_W if name != "ninguno" else [0.0]) for bb in GRID_B]
            w, bb = max(grid, key=score)
            params.append((w, bb))
            nested[b] = np.where(nuevo[b], (1 - w) * c.z_base_oof[b] + w * z_c[b] + bb, c.z_base_oof[b])
        auc = roc_auc_score(c.y, nested)
        w_m, b_m = float(np.mean([p[0] for p in params])), float(np.mean([p[1] for p in params]))
        print(f"  componente={name:9s} peso={w_m:.2f} ajuste_nivel={b_m:+.2f} | AUC anidado={auc:.5f} "
              f"(nuevos={roc_auc_score(c.y[nuevo], nested[nuevo]):.5f})", flush=True)
        if best is None or auc > best[1]:
            best = (name, auc, nested, w_m, b_m, test_c)

    name, _, nested, w_m, b_m, test_c = best
    c.report("segmento_nuevos", nested, extra=f"(mejor: {name}, peso={w_m:.2f}, nivel={b_m:+.2f})")
    z_c_test = clip_logit(test_c)
    z_test = np.where(nuevo_te, (1 - w_m) * c.z_base_test + w_m * z_c_test + b_m, c.z_base_test)
    c.write("segmento_nuevos", z_test)


# ---------------------------------------------------------------------------
# Idea 4: restricciones monótonas
# ---------------------------------------------------------------------------
def idea_monotono(c: Ctx) -> None:
    print("\n>>> IDEA 4: restricciones monótonas en las variables clave", flush=True)
    train_mask = np.isin(c.f, list(MAY_JUL))
    nums = [f for f in FEATS if str(c.tr[f].dtype) != "category"]
    rho = c.tr.loc[train_mask, nums].replace([np.inf, -np.inf], np.nan).corrwith(
        pd.Series(c.tr[TARGET_COL].values[train_mask], index=c.tr.index[train_mask]), method="spearman")
    top = rho.abs().sort_values(ascending=False)
    top = top[top > 0.05].head(15).index
    signs = {f: int(np.sign(rho[f])) for f in top}
    print("  restringidas (+1 = sube la prob., -1 = la baja):", flush=True)
    for f, s in signs.items():
        print(f"    {s:+d}  {f}  (rho={rho[f]:+.3f})", flush=True)
    cons = [signs.get(f, 0) for f in FEATS]
    params = {**LGB_REG, "monotone_constraints": cons, "monotone_constraints_method": "advanced"}

    oof = run_disjoint(c.tr, FEATS, MAY_JUL, params, 885, c.folds, y_train=c.y_rel, w_train=c.w_rel)
    ref = np.load(RESULTS_DIR / "subs" / "oof_julio_corr.npy")  # mismo modelo sin restricciones
    r = paired_boot(c.y, oof, ref, c.g, n_boot=300)
    print(f"  monótono solo AUC={roc_auc_score(c.y, oof):.5f} | vs mismo modelo sin restricciones {fmt_boot(r)}", flush=True)
    nested, w, ws = c.nested_blend(clip_logit(oof))
    c.report("monotono", nested, extra=f"(peso={w:.2f})")
    test = fit_full_predict(c.tr, c.te, MAY_JUL, params, 940, c.y_rel, c.w_rel)
    c.write("monotono", (1 - w) * c.z_base_test + w * clip_logit(test))


# ---------------------------------------------------------------------------
# Idea 3: objetivo de ranking
# ---------------------------------------------------------------------------
def _rank_dataset(c: Ctx, idx: np.ndarray, seed: int) -> lgb.Dataset:
    """Ordena por mes y arma grupos aleatorios de ~2000 filas dentro de cada mes."""
    rng = np.random.default_rng(seed)
    idx = idx[np.lexsort((rng.random(len(idx)), c.f[idx]))]
    mo = pd.factorize(c.f[idx])[0]
    within = pd.Series(mo).groupby(mo).cumcount().values
    key = mo * 1_000_000 + within // 2000
    _, sizes = np.unique(key, return_counts=True)
    return lgb.Dataset(c.tr.iloc[idx][FEATS], c.y_rel[idx], group=sizes), idx


def idea_ranking(c: Ctx) -> None:
    print("\n>>> IDEA 3: LightGBM entrenado para ordenar (rank_xendcg)", flush=True)
    # Con rank_xendcg los gradientes son mucho más chicos que en binario: la regularización de LGB_REG
    # (min_split_gain=0.1, reg_lambda=60) bloquea todos los cortes. Se usa una regularización suave.
    params = {**LGB_REG, "objective": "rank_xendcg", "metric": "ndcg",
              "min_split_gain": 0.0, "reg_lambda": 1.0, "reg_alpha": 0.0, "min_child_samples": 300}
    pos = np.full(len(c.tr), -1)
    pos[np.flatnonzero(c.va)] = np.arange(c.va.sum())
    oof = np.zeros(c.va.sum())
    for k, (ti, vi) in enumerate(c.folds):
        ti = ti[np.isin(c.f[ti], list(MAY_JUL)) & (c.w_rel[ti] > 0)]
        for s in SEEDS[:1]:
            ds, _ = _rank_dataset(c, ti, s)
            mdl = lgb.train({**params, "random_state": s}, ds, num_boost_round=885)
            oof[pos[vi]] += mdl.predict(c.tr.iloc[vi][FEATS])
        print(f"    fold {k + 1}/5 listo", flush=True)

    if oof.std() < 1e-9:
        print("  !! el modelo de ranking no aprendió nada (predicciones constantes); se omite", flush=True)
        return
    ref = np.load(RESULTS_DIR / "subs" / "oof_julio_corr.npy")  # mismo modelo con objetivo binario
    r = paired_boot(c.y, oof, ref, c.g, n_boot=300)
    print(f"  ranking solo AUC={roc_auc_score(c.y, oof):.5f} | vs mismo modelo binario {fmt_boot(r)}", flush=True)
    mu, sd = oof.mean(), oof.std()
    zb_mu, zb_sd = c.z_base_oof.mean(), c.z_base_oof.std()
    to_z = lambda s: (s - mu) / sd * zb_sd + zb_mu  # misma escala que la base  # noqa: E731
    nested, w, ws = c.nested_blend(to_z(oof))
    c.report("ranking", nested, extra=f"(peso={w:.2f})")

    full = np.flatnonzero(np.isin(c.f, list(MAY_JUL | {AUG})) & (c.w_rel > 0))
    test = np.zeros(len(c.te))
    for s in SEEDS:
        ds, _ = _rank_dataset(c, full, s)
        mdl = lgb.train({**params, "random_state": s}, ds, num_boost_round=940)
        test += mdl.predict(c.te[FEATS]) / len(SEEDS)
    c.write("ranking", (1 - w) * c.z_base_test + w * to_z(test))


# ---------------------------------------------------------------------------
# Idea 1: target del mes anterior dentro del modelo (validado en julio corregido)
# ---------------------------------------------------------------------------
def idea_lag_modelo(c: Ctx) -> None:
    print("\n>>> IDEA 1: target del mes anterior DENTRO del modelo (valida en julio corregido)", flush=True)
    y_orig = c.tr[TARGET_COL].values
    jun, jul = c.f == JUN, c.f == JUL
    val_ok = jul & (c.w_rel > 0)  # julio sin ambiguos
    p_no = np.full(len(c.tr), np.nan)
    p_lag = np.full(len(c.tr), np.nan)
    gkf = GroupKFold(n_splits=5).split(c.tr, y_orig, c.tr["PSEUDO_CLIENT_ID"])
    for k, (ti, vi) in enumerate(gkf):
        ti_j, vi_j = ti[jun[ti]], vi[val_ok[vi]]
        for feats, store in ((FEATS, p_no), (FEATS_LAG, p_lag)):
            mdl = lgb.train(JUN_PARAMS, lgb.Dataset(c.tr.iloc[ti_j][feats], y_orig[ti_j]), num_boost_round=JUN_ROUNDS)
            store[vi_j] = mdl.predict(c.tr.iloc[vi_j][feats])
        print(f"    fold {k + 1}/5 listo", flush=True)

    m = val_ok
    yj, gj = c.y_rel[m], c.tr["PSEUDO_CLIENT_ID"].values[m]
    zn, zl = clip_logit(p_no[m]), clip_logit(p_lag[m])
    lag = c.tr["LAG1_TARGET"].fillna(0.0).values[m]
    has = c.tr["HAS_LAG1"].values[m]
    X = np.column_stack([zn, lag, has])
    post = np.zeros(len(yj))
    jfolds = list(GroupKFold(n_splits=5).split(yj, yj, gj))
    for a, b in jfolds:
        post[b] = LogisticRegression(C=10.0, max_iter=1000).fit(X[a], yj[a]).decision_function(X[b])
    print(f"  julio corregido: AUC sin lag={roc_auc_score(yj, zn):.5f} | lag dentro={roc_auc_score(yj, zl):.5f} | ajuste posterior={roc_auc_score(yj, post):.5f}", flush=True)
    print(f"    lag dentro - sin lag      : {fmt_boot(paired_boot(yj, zl, zn, gj, n_boot=300))}", flush=True)
    print(f"    ajuste posterior - sin lag: {fmt_boot(paired_boot(yj, post, zn, gj, n_boot=300))}", flush=True)
    r = paired_boot(yj, zl, post, gj, n_boot=300)
    print(f"    lag dentro - ajuste post. : {fmt_boot(r)}", flush=True)

    # peso para mezclar el modelo con lag con la base (proxy: modelo sin lag en julio)
    ws = []
    for a, b in jfolds:
        ws.append(float(max(GRID_W, key=lambda w: roc_auc_score(yj[a], (1 - w) * zn[a] + w * zl[a]))))
    w = float(np.mean(ws))
    print(f"  peso elegido en julio para el modelo con lag: {w:.2f} (por fold {np.round(ws, 2)})", flush=True)
    c.summary.append(("lag_en_modelo (vs ajuste post., julio)", r["diff"], r["ic_lo"], r["ic_hi"], r["p_a_gana"]))

    # modelo final: junio + julio corregido (rezagos limpios), sin agosto (rezago contaminado)
    idx = np.flatnonzero((jun | jul) & (c.w_rel > 0))
    test = np.zeros(len(c.te))
    for s in SEEDS:
        mdl = lgb.train({**JUN_PARAMS, "random_state": s}, lgb.Dataset(c.tr.iloc[idx][FEATS_LAG], c.y_rel[idx]),
                        num_boost_round=int(JUN_ROUNDS * 1.3))
        test += mdl.predict(c.te[FEATS_LAG]) / len(SEEDS)
    c.write("lag_en_modelo", (1 - w) * c.z_base_test + w * clip_logit(test), with_lagy=False)


def main() -> None:
    all_ideas = {"segmento": idea_segmento, "monotono": idea_monotono, "ranking": idea_ranking, "lag_modelo": idea_lag_modelo}
    ap = argparse.ArgumentParser()
    # Por defecto solo corre ranking (las otras 3 ya se corrieron). Para todas: --ideas segmento monotono ranking lag_modelo
    ap.add_argument("--ideas", nargs="+", default=["ranking"], choices=list(all_ideas))
    args = ap.parse_args()
    start_log("mejora2_" + "_".join(args.ideas) if len(args.ideas) == 1 else "mejora2")
    c = Ctx()
    for name in args.ideas:
        t0 = time.time()
        try:
            all_ideas[name](c)
        except Exception as e:  # una idea que falle no detiene las demás
            print(f"  !! la idea {name} falló: {type(e).__name__}: {e}", flush=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)

    print("\n=== RESUMEN: cuánto le suma cada idea a lo mejor que ya tenemos ===")
    for n, d, lo, hi, p in sorted(c.summary, key=lambda r: -r[1]):
        flag = "  <- mejora real" if lo > 0 else ("  <- probable" if p >= 0.9 else "")
        print(f"  {n:40s} {d:+.5f}  IC95 [{lo:+.5f}, {hi:+.5f}]  P(gana)={p:.2f}{flag}")
    print("\nLISTO. Pásale a Claude el archivo resultados/mejora2_salida.txt")


if __name__ == "__main__":
    main()
