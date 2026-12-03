"""
fe_lib.py - Transformaciones SIN fuga de informacion para datos panel cliente-mes.

Principio rector: una variable de la fila (id, mes t) solo puede usar
  (a) columnas de esa misma fila (foto del mes t), o
  (b) informacion de meses < t del mismo id (o agregados de meses < t),
y NUNCA el objetivo del mes t ni de meses posteriores.
Todas las funciones reciben el panel completo train+test concatenado y ordenado por
(__prank), con la columna objetivo en NaN para test.

Prefijos de salida (sirven como 'grupos' en fe_select.py):
  fe_ratio__, fe_log__, fe_rank__, fe_freq__, fe_lag{k}__, fe_delta{k}__, fe_pct{k}__,
  fe_roll{w}__, fe_hist__, fe_te__, fe_row__, fe_nan__, fe_x__ (interacciones)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

EPS = 1e-9


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# --------------------------- Variables de la misma fila ----------------------
def add_ratios(df, pairs, clip_quantile=None):
    """pairs: [[numerador, denominador], ...]. Denominador 0 -> NaN (no inf).
    clip_quantile se calcula DENTRO de cada mes (usar cuantiles globales mezclaria
    la distribucion de meses futuros). Para arboles no es necesario recortar."""
    new = {}
    for a, b in pairs:
        num, den = _num(df[a]), _num(df[b])
        r = num / den.where(den.abs() > EPS)
        if clip_quantile:
            g = r.groupby(df["__prank"])
            r = r.clip(g.transform(lambda v: v.quantile(1 - clip_quantile)),
                       g.transform(lambda v: v.quantile(clip_quantile)))
        new[f"fe_ratio__{a}__{b}"] = r
    return df.assign(**new)


def add_signed_log(df, cols):
    return df.assign(**{f"fe_log__{c}": np.sign(_num(df[c])) * np.log1p(_num(df[c]).abs()) for c in cols})


def add_rank_in_period(df, cols, period="__prank"):
    """Percentil dentro del mismo mes: neutraliza drift de nivel (inflacion, estacionalidad)."""
    return df.assign(**{f"fe_rank__{c}": _num(df[c]).groupby(df[period]).rank(pct=True) for c in cols})


def add_freq_encoding(df, cols, period="__prank"):
    """Frecuencia relativa de la categoria dentro de su propio mes (no usa objetivo)."""
    new = {}
    for c in cols:
        key = df[c].astype(str)
        cnt = key.groupby([df[period], key]).transform("size")
        tot = df.groupby(period)[period].transform("size")
        new[f"fe_freq__{c}"] = cnt / tot
    return df.assign(**new)


def add_row_stats(df, cols):
    X = df[cols].apply(_num)
    return df.assign(**{
        "fe_row__n_nulos": X.isna().sum(axis=1),
        "fe_row__n_ceros": (X == 0).sum(axis=1),
        "fe_row__n_positivos": (X > 0).sum(axis=1),
    })


def add_missing_flags(df, cols):
    return df.assign(**{f"fe_nan__{c}": df[c].isna().astype("int8") for c in cols})


def add_interactions(df, pairs, op="mul"):
    new = {}
    for a, b in pairs:
        x, y = _num(df[a]), _num(df[b])
        new[f"fe_x__{a}__{op}__{b}"] = x * y if op == "mul" else x - y
    return df.assign(**new)


# --------------------------- Historia del mismo id ---------------------------
def _lag_frame(df, id_col, cols, k, period="__prank"):
    """Valor del mismo id exactamente k meses antes (si falta ese mes -> NaN).
    Implementado por merge sobre (id, prank+k): imposible traer meses futuros."""
    base = df[[id_col, period] + cols].copy()
    base[period] = base[period] + k
    base = base.drop_duplicates([id_col, period], keep="last")
    m = df[[id_col, period]].merge(base, on=[id_col, period], how="left")
    m.index = df.index
    return m[cols]


def add_lags(df, id_col, cols, lags=(1, 2), period="__prank"):
    new = {}
    for k in lags:
        L = _lag_frame(df, id_col, cols, k, period)
        for c in cols:
            new[f"fe_lag{k}__{c}"] = _num(L[c])
    return df.assign(**new)


def add_deltas(df, id_col, cols, k=1, period="__prank"):
    L = _lag_frame(df, id_col, cols, k, period)
    new = {}
    for c in cols:
        cur, prev = _num(df[c]), _num(L[c])
        new[f"fe_delta{k}__{c}"] = cur - prev
        new[f"fe_pct{k}__{c}"] = (cur - prev) / prev.abs().where(prev.abs() > EPS)
    return df.assign(**new)


def add_rolling_past(df, id_col, cols, window=3, include_current=True, period="__prank"):
    """Media/max/min de los ultimos `window` meses del mismo id. include_current=True usa
    el mes t (la foto de t es conocida al predecir); nunca usa t+1."""
    ks = range(0 if include_current else 1, window + (0 if include_current else 1))
    stacks = {c: [] for c in cols}
    for k in ks:
        L = df[cols] if k == 0 else _lag_frame(df, id_col, cols, k, period)
        for c in cols:
            stacks[c].append(_num(L[c]).values)
    new = {}
    for c in cols:
        M = np.vstack(stacks[c]).T
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            new[f"fe_roll{window}__mean__{c}"] = np.nanmean(np.where(np.isnan(M).all(1, keepdims=True), 0, M), 1)
            new[f"fe_roll{window}__max__{c}"] = np.nanmax(np.where(np.isnan(M), -np.inf, M), 1)
            new[f"fe_roll{window}__std__{c}"] = np.nanstd(M, 1)
        new[f"fe_roll{window}__nobs__{c}"] = (~np.isnan(M)).sum(1)
        for kk in ("mean", "max"):
            v = new[f"fe_roll{window}__{kk}__{c}"]
            new[f"fe_roll{window}__{kk}__{c}"] = np.where(new[f"fe_roll{window}__nobs__{c}"] == 0, np.nan,
                                                          np.where(np.isinf(v), np.nan, v))
    return df.assign(**new)


def add_target_history(df, id_col, target, min_lag=1, period="__prank"):
    """Historia del OBJETIVO del mismo id en meses <= t - min_lag.
    min_lag=1 SOLO es valido si el objetivo del mes t-1 ya es conocido al momento de la foto
    del mes t (confirmar con el diccionario). Si hay duda, usar min_lag=2.
    Para test (septiembre) usa los objetivos de agosto/julio..., que estan en train."""
    d = df[[id_col, period, target]].copy()
    pmax = int(d[period].max())
    out_last = pd.Series(np.nan, index=df.index)
    out_sum = pd.Series(0.0, index=df.index)
    out_n = pd.Series(0.0, index=df.index)
    for k in range(min_lag, pmax + 1):
        L = _lag_frame(df, id_col, [target], k, period)[target]
        known = L.notna()
        out_last = out_last.where(out_last.notna() | ~known, L)  # el mas reciente primero
        out_sum += L.fillna(0)
        out_n += known.astype(float)
    return df.assign(**{
        f"fe_hist__{target}_ultimo": out_last,
        f"fe_hist__{target}_suma": out_sum.where(out_n > 0),
        f"fe_hist__{target}_n_meses": out_n,
        f"fe_hist__{target}_tasa": (out_sum / out_n).where(out_n > 0),
    })


def add_temporal_target_encoding(df, cols, target, smoothing=50.0, period="__prank", min_lag=1):
    """Target encoding usando SOLO meses <= t - min_lag (expanding). Para cada mes t se
    calcula la tasa por categoria con datos anteriores y se suaviza hacia la tasa global
    anterior. El primer mes queda NaN (no hay pasado) -> el modelo lo maneja como nulo."""
    new = {f"fe_te__{c}": pd.Series(np.nan, index=df.index) for c in cols}
    periods = sorted(df[period].unique())
    for t in periods:
        past = df[(df[period] <= t - min_lag) & df[target].notna()]
        cur_idx = df.index[df[period] == t]
        if past.empty:
            continue
        prior = past[target].mean()
        for c in cols:
            g = past.groupby(past[c].astype(str))[target].agg(["sum", "count"])
            enc = (g["sum"] + smoothing * prior) / (g["count"] + smoothing)
            new[f"fe_te__{c}"].loc[cur_idx] = df.loc[cur_idx, c].astype(str).map(enc).fillna(prior).values
    return df.assign(**new)
