"""
validate_submission.py - Validacion del archivo final antes de subirlo a Data League 2026.

El formato exigido NO se asume: se toma del archivo de ejemplo oficial (--sample) y/o de
argumentos explicitos. Sin --sample, las verificaciones de formato que dependan de el se
marcan como "NO VERIFICADO".

    # 1) Construir el archivo a partir de predicciones (opcional)
    python validate_submission.py build --config dl_config.json --pred artifacts/preds/test_ensemble.csv \
        --sample ruta/sample_submission.csv --out submission.csv

    # 2) Validar
    python validate_submission.py check --config dl_config.json --submission submission.csv \
        --sample ruta/sample_submission.csv

Codigo de salida 0 = todo OK; 1 = algun error bloqueante.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_io import load_config, load_frames, read_any  # noqa: E402


class Report:
    def __init__(self):
        self.items = []

    def add(self, status, check, detail=""):
        self.items.append((status, check, detail))

    def ok(self, c, d=""): self.add("OK", c, d)
    def err(self, c, d=""): self.add("ERROR", c, d)
    def warn(self, c, d=""): self.add("AVISO", c, d)
    def nv(self, c, d=""): self.add("NO VERIFICADO", c, d)

    def show(self):
        w = max(len(c) for _, c, _ in self.items)
        for s, c, d in self.items:
            print(f"[{s:^13}] {c:<{w}}  {d}")
        n_err = sum(s == "ERROR" for s, _, _ in self.items)
        print(f"\nResultado: {'APTO para subir' if n_err == 0 else f'NO APTO ({n_err} error(es))'}")
        return n_err


def sniff_format(path):
    with open(path, "rb") as f:
        raw = f.read(4096)
    info = {"bom_utf8": raw.startswith(b"\xef\xbb\xbf"), "crlf": b"\r\n" in raw}
    head = raw.decode("utf-8", errors="replace").splitlines()[:2]
    first = head[0] if head else ""
    info["sep"] = max([",", ";", "\t", "|"], key=first.count)
    info["header"] = first
    return info


def build(a, cfg):
    pred = pd.read_csv(a.pred)
    idc = cfg["id_col"]
    sub_cfg = cfg.get("submission") or {}
    sample = read_any(a.sample) if a.sample else None
    if sample is not None:
        out_cols = list(sample.columns)
        sid = a.id_col or sub_cfg.get("id_col") or out_cols[0]
        spred = a.pred_col or sub_cfg.get("pred_col") or [c for c in out_cols if c != sid][0]
        sub = sample[[sid]].merge(pred.rename(columns={idc: sid, "pred": spred})[[sid, spred]], on=sid, how="left")
        sub = sub[out_cols] if set(out_cols) <= set(sub.columns) else sub
    else:
        sid = a.id_col or sub_cfg.get("id_col")
        spred = a.pred_col or sub_cfg.get("pred_col")
        if not sid or not spred:
            sys.exit("Sin --sample debes indicar --id-col y --pred-col segun las bases de la competencia.")
        sub = pred.rename(columns={idc: sid, "pred": spred})[[sid, spred]]
    fmt = sniff_format(a.sample) if a.sample else {"sep": ",", "bom_utf8": False}
    sub.to_csv(a.out, index=False, sep=fmt["sep"], encoding="utf-8-sig" if fmt["bom_utf8"] else "utf-8",
               float_format="%.10f")
    print(f"[OK] {a.out} escrito ({len(sub):,} filas, columnas {list(sub.columns)}, sep={fmt['sep']!r})")


def check(a, cfg):
    R = Report()
    if not os.path.exists(a.submission):
        R.err("archivo existe", a.submission)
        return R.show()
    size = os.path.getsize(a.submission)
    R.ok("archivo existe", f"{size / 1e6:.2f} MB | md5 {hashlib.md5(open(a.submission, 'rb').read()).hexdigest()[:12]}")
    fmt = sniff_format(a.submission)
    sub = pd.read_csv(a.submission, sep=fmt["sep"], encoding="utf-8-sig")
    R.ok("lectura", f"{sub.shape[0]:,} filas x {sub.shape[1]} columnas | sep={fmt['sep']!r} | BOM={fmt['bom_utf8']}")

    sample = read_any(a.sample) if a.sample else None
    sub_cfg = cfg.get("submission") or {}
    sid = a.id_col or sub_cfg.get("id_col") or (sample.columns[0] if sample is not None else None)
    spred = a.pred_col or sub_cfg.get("pred_col") or (
        [c for c in sample.columns if c != sid][0] if sample is not None else None)

    # Estructura
    if sample is not None:
        sfmt = sniff_format(a.sample)
        if list(sub.columns) == list(sample.columns):
            R.ok("columnas y orden = ejemplo oficial", str(list(sub.columns)))
        else:
            R.err("columnas y orden = ejemplo oficial", f"sub={list(sub.columns)} vs ejemplo={list(sample.columns)}")
        (R.ok if fmt["sep"] == sfmt["sep"] else R.err)("separador = ejemplo", f"{fmt['sep']!r} vs {sfmt['sep']!r}")
        (R.ok if len(sub) == len(sample) else R.err)("n filas = ejemplo", f"{len(sub):,} vs {len(sample):,}")
    else:
        R.nv("formato exacto", "sin --sample: confirmar columnas/separador con las bases oficiales")
    if sid not in sub.columns or spred not in sub.columns:
        R.err("columnas id/pred presentes", f"id={sid!r} pred={spred!r} columnas={list(sub.columns)}")
        return R.show()

    # Identificadores
    ids = sub[sid]
    (R.ok if ids.isna().sum() == 0 else R.err)("ids sin nulos", f"{int(ids.isna().sum())} nulos")
    (R.ok if not ids.duplicated().any() else R.err)("ids unicos", f"{int(ids.duplicated().sum())} duplicados")
    if sample is not None:
        s_ids = sample[sid]
        if ids.dtype != s_ids.dtype:
            R.warn("dtype id = ejemplo", f"{ids.dtype} vs {s_ids.dtype} (riesgo de ceros a la izquierda)")
        a_set, b_set = set(ids.astype(str)), set(s_ids.astype(str))
        (R.ok if a_set == b_set else R.err)("mismo conjunto de ids que el ejemplo",
                                             f"faltan {len(b_set - a_set):,} | sobran {len(a_set - b_set):,}")
        if a_set == b_set and len(ids) == len(s_ids):
            (R.ok if (ids.astype(str).values == s_ids.astype(str).values).all() else R.warn)(
                "mismo orden que el ejemplo", "")
    if cfg.get("test_paths"):
        test = load_frames(cfg["test_paths"], sep=cfg.get("sep"), encoding=cfg.get("encoding"),
                           decimal=cfg.get("decimal", "."), period_regex=cfg.get("period_from_filename_regex"),
                           period_col=cfg.get("period_col"))
        t_ids = set(test[cfg["id_col"]].astype(str))
        (R.ok if set(ids.astype(str)) == t_ids else R.err)(
            "ids = ids del archivo de test", f"test={len(t_ids):,} sub={ids.nunique():,} "
            f"interseccion={len(t_ids & set(ids.astype(str))):,}")
        (R.ok if len(sub) == len(test) else R.warn)("n filas = filas de test", f"{len(sub):,} vs {len(test):,}")

    # Predicciones
    p = pd.to_numeric(sub[spred], errors="coerce")
    (R.ok if sub[spred].notna().sum() == p.notna().sum() else R.err)("predicciones numericas", "")
    (R.ok if p.isna().sum() == 0 else R.err)("predicciones sin nulos", f"{int(p.isna().sum())} nulos")
    (R.ok if np.isfinite(p.dropna()).all() else R.err)("predicciones finitas", "")
    (R.ok if p.between(0, 1).all() else R.err)("probabilidades en [0, 1]", f"min={p.min():.6g} max={p.max():.6g}")
    nun = p.nunique()
    (R.ok if nun > 0.01 * len(p) else R.warn)("variabilidad de scores", f"{nun:,} valores distintos "
                                                "(muchos empates reducen la resolucion del AUC)")
    if set(p.unique()) <= {0, 1}:
        R.err("no son etiquetas 0/1", "ROC-AUC requiere scores continuos, no clases")
    R.ok("resumen", f"media={p.mean():.5f} p50={p.median():.5f} p99={p.quantile(.99):.5f}")

    # Coherencia con la prediccion de origen
    if a.pred and os.path.exists(a.pred):
        src = pd.read_csv(a.pred).rename(columns={cfg["id_col"]: sid})
        m = sub[[sid, spred]].astype({sid: str}).merge(src.astype({sid: str})[[sid, "pred"]], on=sid, how="left")
        diff = (pd.to_numeric(m[spred]) - m["pred"]).abs().max()
        (R.ok if diff < 1e-6 else R.err)("coincide con la prediccion de origen", f"max |dif| = {diff:.2e}")
    return R.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check"])
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--submission", default="submission.csv")
    ap.add_argument("--pred", default=None, help="test_<modelo>.csv (id, periodo, pred)")
    ap.add_argument("--sample", default=None, help="archivo de ejemplo oficial de la competencia")
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--pred-col", default=None)
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.mode == "build":
        build(a, cfg)
    else:
        sys.exit(1 if check(a, cfg) else 0)


if __name__ == "__main__":
    main()
