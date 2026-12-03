"""
fe_build.py - Construye variables a partir de un `feature_spec.json` escrito con nombres
REALES de columnas (verificados contra los datos). Nunca inventa columnas: si el spec
menciona una columna inexistente, se detiene con error.

Pasos:
  python fe_build.py --config dl_config.json --suggest            # borrador de spec desde las columnas reales
  python fe_build.py --config dl_config.json --spec feature_spec.json --out artifacts/features

Salida: train_fe / test_fe (parquet o pkl), feature_catalog.csv (justificacion por variable)
y leakage_check.json (prueba de truncamiento temporal).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fe_lib as F  # noqa: E402
from dl_io import (feature_columns, infer_cat_cols, load_config,  # noqa: E402
                   load_train_test, period_rank, save_frame, save_json)

FAMILIES = {
    "monto": ("monto", "importe", "amount", "mto"),
    "saldo": ("saldo", "balance", "sld"),
    "deuda": ("deuda", "debt", "deu"),
    "linea": ("linea", "limite", "limit", "lin_"),
    "ingreso": ("ingreso", "income", "sueldo", "salario", "renta"),
    "cuota": ("cuota", "pago", "payment"),
    "dias_mora": ("mora", "atraso", "dpd", "venc"),
    "n_entidades": ("entidad", "n_ent", "num_ent", "bancos"),
    "tasa": ("tasa", "tea", "rate"),
    "antig": ("antig", "tenure", "meses_", "edad"),
}

JUSTIFICATION = {
    "fe_ratio": "Ratio financiero: normaliza magnitudes por capacidad/limite; los niveles absolutos "
                "varian por cliente, los ratios capturan utilizacion/endeudamiento relativo.",
    "fe_log": "Log con signo: reduce asimetria de montos (cola larga); util en modelos lineales, "
              "neutro en arboles.",
    "fe_rank": "Percentil dentro del mes: elimina drift de nivel entre meses (estabilidad).",
    "fe_freq": "Frecuencia de la categoria en su mes: sustituto sin objetivo de alta cardinalidad.",
    "fe_lag": "Valor del mismo cliente k meses antes: comportamiento previo.",
    "fe_delta": "Cambio absoluto vs k meses antes: tendencia (p.ej. aumento de deuda -> necesidad de credito).",
    "fe_pct": "Cambio relativo vs k meses antes.",
    "fe_roll": "Agregado de los ultimos meses del cliente (media/max/volatilidad).",
    "fe_hist": "Historia del objetivo del cliente en meses pasados (solo meses ya observados).",
    "fe_te": "Target encoding temporal: tasa por categoria con meses anteriores unicamente, suavizada.",
    "fe_row": "Conteos por fila (nulos/ceros/positivos): intensidad de relacion financiera.",
    "fe_nan": "Indicador de nulo: el faltante puede ser informativo (sin producto, sin reporte).",
    "fe_x": "Interaccion de dos variables justificadas por hipotesis de negocio.",
}


def suggest_spec(train: pd.DataFrame, cfg: dict) -> dict:
    feats = feature_columns(train, cfg)
    num = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    cats = infer_cat_cols(train, feats, cfg)
    fam = {k: [c for c in num if any(h in c.lower() for h in hs)] for k, hs in FAMILIES.items()}
    pairs = []
    for a_f, b_f in (("deuda", "ingreso"), ("saldo", "linea"), ("cuota", "ingreso"), ("deuda", "linea"),
                     ("monto", "ingreso"), ("saldo", "ingreso")):
        for a in fam[a_f][:4]:
            for b in fam[b_f][:4]:
                if a != b:
                    pairs.append([a, b])
    multi = train.groupby(cfg["id_col"])[cfg["period_col"]].nunique().max() > 1
    top_var = train[num].std().div(train[num].abs().mean() + 1e-9).sort_values(ascending=False).index[:15].tolist()
    return {
        "_nota": "BORRADOR generado por coincidencia de nombres. Revisar con el diccionario: eliminar "
                 "pares sin sentido financiero y agregar los que falten. Todas las columnas existen en train.",
        "_familias_detectadas": fam,
        "ratios": pairs[:30],
        "signed_log": (fam["monto"] + fam["saldo"] + fam["deuda"] + fam["ingreso"])[:30],
        "rank_in_period": (fam["saldo"] + fam["deuda"] + fam["ingreso"])[:20],
        "freq_encoding": [c for c in cats if train[c].nunique() > 10][:10],
        "row_stats": True,
        "missing_flags": [c for c in num if 0.05 < train[c].isna().mean() < 0.95][:20],
        "lags": {"cols": top_var[:10] if multi else [], "lags": [1, 2]},
        "deltas": {"cols": top_var[:10] if multi else [], "k": 1},
        "rolling": {"cols": top_var[:5] if multi else [], "window": 3},
        "target_history": {"enabled": bool(multi), "min_lag": 1,
                           "_nota": "CONFIRMAR que el objetivo del mes t-1 se conoce al cierre del mes t; si no, min_lag=2"},
        "target_encoding": {"cols": [c for c in cats if train[c].nunique() > 5][:5], "smoothing": 50, "min_lag": 1},
        "interactions": [],
    }


def build(panel: pd.DataFrame, spec: dict, cfg: dict) -> pd.DataFrame:
    idc, tgt = cfg["id_col"], cfg["target_col"]
    df = panel
    if spec.get("ratios"):
        df = F.add_ratios(df, spec["ratios"])
    if spec.get("signed_log"):
        df = F.add_signed_log(df, spec["signed_log"])
    if spec.get("rank_in_period"):
        df = F.add_rank_in_period(df, spec["rank_in_period"])
    if spec.get("freq_encoding"):
        df = F.add_freq_encoding(df, spec["freq_encoding"])
    if spec.get("row_stats"):
        base_num = [c for c in feature_columns(panel, cfg) if pd.api.types.is_numeric_dtype(panel[c])]
        df = F.add_row_stats(df, base_num)
    if spec.get("missing_flags"):
        df = F.add_missing_flags(df, spec["missing_flags"])
    if spec.get("interactions"):
        df = F.add_interactions(df, spec["interactions"])
    lg = spec.get("lags") or {}
    if lg.get("cols"):
        df = F.add_lags(df, idc, lg["cols"], lg.get("lags", [1]))
    dl = spec.get("deltas") or {}
    if dl.get("cols"):
        df = F.add_deltas(df, idc, dl["cols"], dl.get("k", 1))
    rl = spec.get("rolling") or {}
    if rl.get("cols"):
        df = F.add_rolling_past(df, idc, rl["cols"], rl.get("window", 3))
    th = spec.get("target_history") or {}
    if th.get("enabled"):
        df = F.add_target_history(df, idc, tgt, th.get("min_lag", 1))
    te = spec.get("target_encoding") or {}
    if te.get("cols"):
        df = F.add_temporal_target_encoding(df, te["cols"], tgt, te.get("smoothing", 50), min_lag=te.get("min_lag", 1))
    return df


def validate_spec(spec: dict, cols: set) -> None:
    used = set()
    for p in spec.get("ratios", []) + spec.get("interactions", []):
        used |= set(p)
    for k in ("signed_log", "rank_in_period", "freq_encoding", "missing_flags"):
        used |= set(spec.get(k) or [])
    for k in ("lags", "deltas", "rolling", "target_encoding"):
        used |= set((spec.get(k) or {}).get("cols", []))
    bad = [k for k in (spec.get("lags") or {}).get("lags", []) if int(k) < 1]
    if (spec.get("deltas") or {}).get("k", 1) < 1:
        bad.append("deltas.k")
    for k in ("target_history", "target_encoding"):
        if (spec.get(k) or {}).get("min_lag", 1) < 1:
            bad.append(f"{k}.min_lag")
    if bad:
        raise SystemExit(f"[ERROR] Rezagos < 1 usan informacion del mismo mes o futura: {bad}")
    missing = sorted(used - cols)
    if missing:
        raise SystemExit(f"[ERROR] El spec usa columnas que NO existen en los datos: {missing}")


def check_no_future_dependency(panel, spec, cfg, new_cols, n_sample=3000, seed=0):
    """Prueba de truncamiento: para cada mes t (excepto el ultimo), reconstruye las variables
    usando solo filas con __prank <= t y compara con la construccion completa.
    Cualquier diferencia => la variable usa informacion del futuro (FUGA)."""
    full = build(panel, spec, cfg)
    report = {}
    rng = np.random.RandomState(seed)
    for t in sorted(panel["__prank"].unique())[:-1]:
        trunc = build(panel[panel["__prank"] <= t].copy(), spec, cfg)
        idx = trunc.index[trunc["__prank"] == t]
        idx = rng.choice(idx, min(len(idx), n_sample), replace=False)
        for c in new_cols:
            a = pd.to_numeric(full.loc[idx, c], errors="coerce").values
            b = pd.to_numeric(trunc.loc[idx, c], errors="coerce").values
            same = np.isclose(a, b, equal_nan=True, rtol=1e-6, atol=1e-9)
            if not same.all():
                report.setdefault(c, []).append(int(t))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dl_config.json")
    ap.add_argument("--spec", default="feature_spec.json")
    ap.add_argument("--suggest", action="store_true")
    ap.add_argument("--out", default="artifacts/features")
    ap.add_argument("--skip-leak-check", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    train, test = load_train_test(cfg)
    per, tgt = cfg["period_col"], cfg["target_col"]
    if a.suggest:
        sp = suggest_spec(train, cfg)
        save_json(sp, "feature_spec.draft.json")
        print(json.dumps(sp, ensure_ascii=False, indent=2))
        print("\n[OK] feature_spec.draft.json creado. Revisarlo y guardarlo como feature_spec.json.")
        return

    with open(a.spec, encoding="utf-8") as f:
        spec = json.load(f)
    validate_spec(spec, set(train.columns))

    order = list(map(str, cfg.get("period_order") or sorted(train[per].astype(str).unique())))
    if test is not None:
        test[tgt] = np.nan
        tp = sorted(test[per].astype(str).unique())
        order = order + [p for p in tp if p not in order]
    train["__is_test"] = 0
    panel = pd.concat([train, test.assign(__is_test=1)] if test is not None else [train], ignore_index=True)
    panel["__prank"] = period_rank(panel[per], order)
    panel = panel.sort_values(["__prank"], kind="stable").reset_index(drop=True)
    dup = panel.duplicated([cfg["id_col"], "__prank"]).sum()
    if dup:
        print(f"[AVISO] {dup} filas duplicadas (id, periodo): los lags toman la ultima. Revisar data-audit.")

    before = set(panel.columns)
    out = build(panel, spec, cfg)
    new_cols = [c for c in out.columns if c not in before]
    num_new = [c for c in new_cols if pd.api.types.is_numeric_dtype(out[c])]
    out[num_new] = out[num_new].replace([np.inf, -np.inf], np.nan)

    if not a.skip_leak_check:
        leaks = check_no_future_dependency(panel, spec, cfg, new_cols)
        save_json({"dependen_del_futuro": leaks}, os.path.join(a.out, "leakage_check.json"))
        if leaks:
            raise SystemExit(f"[FUGA] Variables que cambian al quitar meses futuros: {list(leaks)}")
        print(f"[OK] Prueba de truncamiento superada: {len(new_cols)} variables nuevas no dependen del futuro.")

    # Catalogo con justificacion y estadisticas descriptivas (sin objetivo de test)
    tr_mask = out["__is_test"] == 0
    rows = []
    for c in new_cols:
        pref = c.split("__")[0]
        base = pref.rstrip("0123456789")
        rows.append({"variable": c, "grupo": pref, "justificacion": JUSTIFICATION.get(base, ""),
                     "pct_nulos_train": round(100 * out.loc[tr_mask, c].isna().mean(), 2),
                     "pct_nulos_test": round(100 * out.loc[~tr_mask, c].isna().mean(), 2) if (~tr_mask).any() else None})
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "feature_catalog.csv"), index=False)

    drop_aux = ["__is_test", "__prank"]
    tr = out[tr_mask].drop(columns=drop_aux)
    te = out[~tr_mask].drop(columns=drop_aux + [tgt]) if test is not None else None
    p1 = save_frame(tr, os.path.join(a.out, "train_fe"))
    if te is not None:
        save_frame(te, os.path.join(a.out, "test_fe"))
    print(f"[OK] {len(new_cols)} variables nuevas | train_fe={tr.shape} test_fe={None if te is None else te.shape} -> {p1}")
    print(pd.DataFrame(rows).groupby("grupo").size().to_string())


if __name__ == "__main__":
    main()
