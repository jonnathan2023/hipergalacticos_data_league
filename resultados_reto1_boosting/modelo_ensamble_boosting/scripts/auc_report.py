"""
auc_report.py - Evaluacion rigurosa de ROC-AUC sobre predicciones out-of-fold temporales.

Lee artifacts/preds/oof_<modelo>.csv (id, periodo, target, pred) y test_<modelo>.csv.

    python auc_report.py --config dl_config.json                  # todos los modelos
    python auc_report.py --config dl_config.json --models catboost lightgbm --n-boot 2000
    python auc_report.py --config dl_config.json --segment-col <columna> --segment-source artifacts/features/train_fe

Reporta:
  1. AUC por mes, media, std, peor mes, Gini, KS; AUC "pooled" solo como referencia.
  2. IC 95% por bootstrap estratificado por mes.
  3. Comparacion por pares: test de DeLong por mes + bootstrap pareado de la diferencia media.
  4. Curvas ROC (png) por modelo y por mes.
  5. Probabilidades: percentiles por clase, captura/lift por decil, Brier y tabla de calibracion.
  6. Estabilidad: PSI de la prediccion (ultimo mes validacion vs test), correlacion de rangos en test.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import load_config, load_frame, save_json  # noqa: E402


# --------------------------------------------------------------------------- DeLong
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong(y, p1, p2):
    """Test de DeLong (1988) para AUCs correlacionados sobre las mismas filas.
    Implementacion rapida de Sun & Xu (2014). Devuelve auc1, auc2, z, p-valor bilateral."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")
    y = y[order]
    preds = np.vstack([np.asarray(p1)[order], np.asarray(p2)[order]])
    m = int(y.sum())
    n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.vstack([_midrank(r) for r in pos])
    ty = np.vstack([_midrank(r) for r in neg])
    tz = np.vstack([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))


# --------------------------------------------------------------------------- utilidades
def boot_auc(y, p, groups, n_boot=1000, seed=0):
    """Bootstrap estratificado por (mes, clase). Devuelve matriz [n_boot, n_meses] y lista de meses."""
    rng = np.random.RandomState(seed)
    months = sorted(pd.unique(groups), key=str)
    idx = {g: (np.where((groups == g) & (y == 1))[0], np.where((groups == g) & (y == 0))[0]) for g in months}
    out = np.zeros((n_boot, len(months)))
    for b in range(n_boot):
        for j, g in enumerate(months):
            pi, ni = idx[g]
            s = np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))]
            out[b, j] = roc_auc_score(y[s], p[s])
    return out, months


def ks_stat(y, p):
    return stats.ks_2samp(p[y == 1], p[y == 0]).statistic


def decile_table(y, p, q=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["decil"] = pd.qcut(d.p.rank(method="first", ascending=False), q, labels=range(1, q + 1))
    t = d.groupby("decil", observed=True).agg(n=("y", "size"), positivos=("y", "sum"), p_media=("p", "mean"))
    t["tasa"] = t.positivos / t.n
    t["captura_acum"] = t.positivos.cumsum() / t.positivos.sum()
    t["lift"] = t.tasa / d.y.mean()
    return t


def psi(a, b, bins=10):
    qs = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    pa = np.histogram(a, qs)[0] / len(a) + 1e-6
    pb = np.histogram(b, qs)[0] / len(b) + 1e-6
    return float(((pb - pa) * np.log(pb / pa)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--preds-dir", default="artifacts/preds")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--segment-col", default=None)
    ap.add_argument("--segment-source", default=None, help="tabla (sin extension) con id, periodo y segment-col")
    ap.add_argument("--out", default="artifacts/auc")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = load_config(a.config)
    idc, per, tgt = cfg["id_col"], cfg["period_col"], cfg["target_col"]

    files = sorted(glob.glob(os.path.join(a.preds_dir, "oof_*.csv")))
    names = [os.path.basename(f)[4:-4] for f in files]
    if a.models:
        names = [n for n in names if n in a.models]
    if not names:
        sys.exit("No hay oof_*.csv en " + a.preds_dir)
    oof = None
    for n in names:
        d = pd.read_csv(os.path.join(a.preds_dir, f"oof_{n}.csv")).rename(columns={"pred": n})
        oof = d if oof is None else oof.merge(d[[idc, per, n]], on=[idc, per], how="inner")
    y = oof[tgt].astype(int).values
    g = oof[per].astype(str).values
    months = sorted(pd.unique(g), key=str)
    print(f"# Analisis ROC-AUC | modelos: {names} | filas OOF alineadas: {len(oof):,} | meses: {months}\n")

    # 1-2) AUC por mes + IC bootstrap
    rows, boots = [], {}
    for n in names:
        p = oof[n].values
        B, _ = boot_auc(y, p, g, a.n_boot)
        boots[n] = B
        aucs = [roc_auc_score(y[g == m], p[g == m]) for m in months]
        r = {"modelo": n}
        for j, m in enumerate(months):
            lo, hi = np.percentile(B[:, j], [2.5, 97.5])
            r[f"auc_{m}"] = f"{aucs[j]:.4f} [{lo:.4f}-{hi:.4f}]"
        mean_b = B.mean(1)
        r.update({"auc_media": np.mean(aucs), "ic95_media": f"[{np.percentile(mean_b, 2.5):.4f}-{np.percentile(mean_b, 97.5):.4f}]",
                  "std_meses": np.std(aucs), "peor_mes": np.min(aucs), "gini_medio": 2 * np.mean(aucs) - 1,
                  "ks_medio": np.mean([ks_stat(y[g == m], p[g == m]) for m in months]),
                  "auc_pooled_ref": roc_auc_score(y, p), "brier": brier_score_loss(y, p)})
        rows.append(r)
    tab = pd.DataFrame(rows).sort_values("auc_media", ascending=False)
    tab.to_csv(os.path.join(a.out, "auc_summary.csv"), index=False)
    print(tab.round(4).to_string(index=False))
    print("\nNota: la metrica de decision es el AUC medio por mes (cada mes imita el escenario de test). "
          "El AUC pooled mezcla meses con tasas base distintas y puede diferir.")

    # 3) Comparaciones por pares
    if len(names) > 1:
        best = tab.modelo.iloc[0]
        comp = []
        for n in names:
            if n == best:
                continue
            d = boots[best].mean(1) - boots[n].mean(1)
            r = {"mejor": best, "vs": n, "dif_auc_media": tab.set_index("modelo").auc_media[best] - tab.set_index("modelo").auc_media[n],
                 "ic95_dif_boot": f"[{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]",
                 "p_boot_(dif<=0)": float((d <= 0).mean())}
            for m in months:
                mm = g == m
                a1, a2, z, pv = delong(y[mm], oof.loc[mm, best].values, oof.loc[mm, n].values)
                r[f"delong_p_{m}"] = pv
            comp.append(r)
        cdf = pd.DataFrame(comp)
        cdf.to_csv(os.path.join(a.out, "pairwise.csv"), index=False)
        print("\n# Comparacion con el mejor modelo (DeLong por mes, bootstrap pareado en la media)\n"
              + cdf.round(4).to_string(index=False))
        print("Interpretacion: si el IC95 de la diferencia incluye 0, la mejora NO es estadisticamente robusta; "
              "preferir el modelo mas estable o ensamblar.")

    # 4) Curvas ROC
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(months), figsize=(5 * len(months), 4.6), squeeze=False)
        for j, m in enumerate(months):
            ax = axes[0, j]
            mm = g == m
            for n in names:
                fpr, tpr, _ = roc_curve(y[mm], oof.loc[mm, n])
                ax.plot(fpr, tpr, lw=1.4, label=f"{n} ({roc_auc_score(y[mm], oof.loc[mm, n]):.4f})")
            ax.plot([0, 1], [0, 1], "--", color="grey", lw=.8)
            ax.set_title(f"ROC - validacion {m}")
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            ax.legend(fontsize=8, loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, "roc_by_month.png"), dpi=130)
        print(f"\n[grafico] {a.out}/roc_by_month.png")
    except Exception as e:
        print(f"(sin graficos: {e})")

    # 5) Probabilidades
    top = tab.modelo.iloc[0]
    p = oof[top].values
    print(f"\n# Analisis de probabilidades ({top})")
    q = pd.DataFrame({"clase": y, "p": p}).groupby("clase").p.describe(percentiles=[.1, .5, .9])
    print(q.round(5).to_string())
    dt = decile_table(y, p)
    dt.to_csv(os.path.join(a.out, f"deciles_{top}.csv"))
    print("\nCaptura por decil (1 = mayor score):\n" + dt.round(4).to_string())
    cal = pd.DataFrame({"y": y, "p": p})
    cal["bin"] = pd.qcut(cal.p, 10, duplicates="drop")
    print("\nCalibracion (p media vs tasa observada por decil de score):\n"
          + cal.groupby("bin", observed=True).agg(p_media=("p", "mean"), tasa_obs=("y", "mean"), n=("y", "size")).round(4).to_string())

    # 6) Estabilidad en test
    stab = {}
    tests = {n: pd.read_csv(os.path.join(a.preds_dir, f"test_{n}.csv")) for n in names
             if os.path.exists(os.path.join(a.preds_dir, f"test_{n}.csv"))}
    if tests:
        last = months[-1]
        print(f"\n# Estabilidad de la prediccion: validacion {last} vs test")
        for n, t in tests.items():
            pv = oof.loc[g == last, n].values
            stab[n] = {"psi_pred": psi(pv, t.pred.values), "media_val": float(pv.mean()), "media_test": float(t.pred.mean()),
                       "n_test": len(t), "nulos_test": int(t.pred.isna().sum())}
            print(f"- {n}: PSI={stab[n]['psi_pred']:.4f} | media val={stab[n]['media_val']:.5f} | "
                  f"media test={stab[n]['media_test']:.5f}")
        if len(tests) > 1:
            T = pd.DataFrame({n: t.set_index(idc).pred for n, t in tests.items()})
            print("\nCorrelacion de Spearman entre modelos en test:\n" + T.corr("spearman").round(4).to_string())
        print("PSI > 0.25 en la prediccion indica cambio fuerte de poblacion: revisar drift (data-audit) "
              "y preferir variables estables / ranks por mes.")
    save_json({"stability": stab}, os.path.join(a.out, "stability.json"))

    # Segmentos
    if a.segment_col and a.segment_source:
        src = load_frame(a.segment_source)[[idc, per, a.segment_col]]
        src[per] = src[per].astype(oof[per].dtype)
        s = oof.merge(src, on=[idc, per], how="left")
        seg_rows = []
        for sv, d in s.groupby(a.segment_col, dropna=False):
            if d[tgt].nunique() == 2 and len(d) >= 200:
                seg_rows.append({"segmento": sv, "n": len(d), "tasa": d[tgt].mean(),
                                 **{n: roc_auc_score(d[tgt], d[n]) for n in names}})
        sdf = pd.DataFrame(seg_rows).sort_values("n", ascending=False)
        sdf.to_csv(os.path.join(a.out, f"auc_by_{a.segment_col}.csv"), index=False)
        print(f"\n# AUC por segmento ({a.segment_col}, n>=200)\n" + sdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
