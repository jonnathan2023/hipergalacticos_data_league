"""make_final.py - Envios finales (paso 8) para el modelo o ensamble elegido con OOF.

  (a) con todos los meses (may-ago): usa artifacts/preds/test_<modelo>.csv ya generados.
  (b) SIN julio (may, jun, ago): reentrena cada componente con los MISMOS parametros,
      iteraciones y semillas, y combina con los MISMOS pesos/espacio del ensamble.
Septiembre no interviene en ninguna decision: solo se predice.

    python scripts/make_final.py --weights artifacts/ensemble/weights.json --tag ensemble
    python scripts/make_final.py --single catboost --tag catboost
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import load_config, load_modeling_data  # noqa: E402
from dl_models import final_fit_predict  # noqa: E402
from ensemble import transform  # noqa: E402

# Como se entreno el test_<modelo>.csv de cada componente (para replicarlo sin julio)
SPECS = {
    "catboost": dict(algo="catboost", params="artifacts/catboost/best_params.json", n_iter=1850,  # log de cb_optimize
                     seeds=[2000, 2001, 2002]),
    "lightgbm_tuned": dict(algo="lightgbm", params="artifacts/boosting/lightgbm_tuned_params.json",
                           comp="artifacts/boosting/comparison_tuned.csv", seeds=[500, 501]),
    "xgboost_tuned": dict(algo="xgboost", params="artifacts/boosting/xgboost_tuned_params.json",
                          comp="artifacts/boosting/comparison_tuned.csv", seeds=[500, 501]),
    "hgb_fe_reg": dict(algo="hgb", params="artifacts/boosting/hgb_fe_reg_params.json",
                       comp="artifacts/boosting/comparison_fe_reg.csv", seeds=[500, 501]),
}
JULIO = "2025-07-31"


def n_iter_of(name, s):
    if "n_iter" in s:
        return int(s["n_iter"])
    c = pd.read_csv(s["comp"])
    return int(c.loc[c.modelo == name, "iter_final"].iloc[0])


def write_sub(plantilla, ids, prob, path):
    sub = plantilla[["ID_REGISTRO"]].merge(
        pd.DataFrame({"ID_REGISTRO": ids, "PROBABILIDAD": np.clip(prob, 0, 1)}), on="ID_REGISTRO", how="left")
    assert sub.PROBABILIDAD.notna().all() and len(sub) == len(plantilla), "ids sin prediccion"
    sub.to_csv(path, index=False, float_format="%.6f")
    lines = open(path).read().splitlines()
    assert lines[0] == "ID_REGISTRO,PROBABILIDAD"
    assert all(re.fullmatch(r"DL\d+,[01]\.\d{6}", l) for l in lines[1:]), "formato 6 decimales"
    print(f"[OK] {path}: {len(lines) - 1} filas | media={sub.PROBABILIDAD.mean():.5f} "
          f"| distintos={sub.PROBABILIDAD.nunique():,}")
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--single", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="submissions")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    cfg = load_config("dl_config.json")
    plantilla = pd.read_csv(cfg["submission"]["sample_path"])

    if a.weights:
        W = json.load(open(a.weights))
        names, w, space = W["models"], np.array(W["weights"]), W["space"]
    else:
        names, w, space = [a.single], np.array([1.0]), "prob"
    keep = [(n, wi) for n, wi in zip(names, w) if wi > 1e-9]
    print("componentes:", keep, "| espacio:", space)

    tr, te, feats, cats = load_modeling_data(cfg)
    ids = te["ID_REGISTRO"].values
    m = (tr["FECHA"].astype(str) != JULIO).values
    print(f"filas con julio={len(tr):,} | sin julio={int(m.sum()):,}")

    full, nojul = {}, {}
    for n, _ in keep:
        t = pd.read_csv(f"artifacts/preds/test_{n}.csv").set_index("ID_REGISTRO").pred
        full[n] = t.loc[ids].values
        s = SPECS[n]
        params = json.load(open(s["params"]))["params"]
        it = n_iter_of(n, s)
        ps = [final_fit_predict(s["algo"], params, tr.loc[m, feats], tr.loc[m, "TARGET"].astype(int).values,
                                te[feats], cats, it, seed=sd)[0] for sd in s["seeds"]]
        nojul[n] = np.mean(ps, 0)
        pd.DataFrame({"ID_REGISTRO": ids, "pred": nojul[n]}).to_csv(f"artifacts/preds/test_{n}_sin_julio.csv", index=False)
        print(f"  {n}: {s['algo']} iter={it} semillas={s['seeds']} | spearman con/sin julio="
              f"{pd.Series(full[n]).corr(pd.Series(nojul[n]), method='spearman'):.4f}", flush=True)

    def blend(P):
        if len(keep) == 1:
            return P[keep[0][0]]
        Z = transform(np.column_stack([P[n] for n, _ in keep]), np.zeros(len(ids)), space)
        b = Z @ np.array([wi for _, wi in keep])
        if space == "logit":
            from scipy.special import expit
            b = expit(b)
        return b

    pa, pb = blend(full), blend(nojul)
    if a.weights:  # chequeo: (a) debe coincidir con test_ensemble.csv de ensemble.py
        te_ens = pd.read_csv("artifacts/preds/test_ensemble.csv").set_index("ID_REGISTRO").pred.loc[ids].values
        assert np.abs(te_ens - pa).max() < 1e-9, "no coincide con test_ensemble.csv"
    write_sub(plantilla, ids, pa, os.path.join(a.outdir, f"submission_{a.tag}.csv"))
    write_sub(plantilla, ids, pb, os.path.join(a.outdir, f"submission_{a.tag}_sin_julio.csv"))
    pd.DataFrame({"ID_REGISTRO": ids, "pred": pb}).to_csv(f"artifacts/preds/test_{a.tag}_sin_julio_final.csv", index=False)
    print(f"spearman (a) vs (b): {pd.Series(pa).corr(pd.Series(pb), method='spearman'):.4f}")


if __name__ == "__main__":
    main()
