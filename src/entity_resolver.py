"""One-to-one consecutive-month entity linker and Union-Find client grouping for Data League 2026 Reto 1.

Zero-leakage design:
- Never touches TARGET, ID_REGISTRO, or SALDO/SALCAP financial amounts during linking
  (leaving SOW_ENT == 100% exact SALCAP(t) == SALDO_VIGENTE(t-1) as an independent ground-truth check).
- Resolves 1-to-1 mutual best-match links across consecutive months using Oracle MONTHS_BETWEEN
  day alignment (`ent_orig31`), SBS cohort (`sf_orig`), `INGRESO`, birthday-tolerant `EDAD` (+0/+1),
  stable demographics, active-month counters, and contract fingerprints (`AT_CAP` disambiguation).
- Builds strictly collision-free Union-Find `CLIENT_GROUP` components across Train months (`May-Aug`),
  adding high-confidence skip-month (gap=2, 3) edges guarded by a 4-bit monthly presence mask so
  no component ever holds >1 row from the same calendar month (max component size strictly <= 4).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    ALL_MONTHS,
    DATE_COL,
    OUTPUTS_DIR,
    TARGET_COL,
    clean_base_features,
    load_raw_data,
)

CACHE_DIR = OUTPUTS_DIR / "fase0"
ENTITY_CACHE_PATH = CACHE_DIR / "entity_resolution.npz"
ENTITY_REPORT_PATH = CACHE_DIR / "entity_resolution_report.json"


def _prepare_matching_frame(both_df: pd.DataFrame) -> pd.DataFrame:
    """Extract normalized invariant helper columns for fast pairwise matching."""
    m_idx = both_df["MONTH_IDX"].values.astype(np.int64)
    is_30d = np.isin(both_df[DATE_COL].values, ["2025-06-30", "2025-09-30"])
    ent = both_df["ANTIGUEDAD_PRIMER_DESEM_ENT"].values
    is_int = np.isclose(np.nan_to_num(ent, nan=-1.0) % 1.0, 0.0, atol=1e-4)
    raw31 = np.round((ent - m_idx) * 31.0)
    ent_orig31 = np.where(
        np.isnan(ent),
        -999999,
        raw31 + np.where(is_30d & (~is_int), 1.0, 0.0),
    ).astype(np.int64)
    sf_orig = np.where(
        both_df["ANTIGÜEDAD_SF"].isna(),
        -999,
        np.round(both_df["ANTIGÜEDAD_SF"].values - m_idx),
    ).astype(np.int64)

    out = pd.DataFrame(
        {
            "_global_idx": np.arange(len(both_df), dtype=np.int64),
            DATE_COL: both_df[DATE_COL].values,
            "GENERO": both_df["GENERO"].fillna("__MISSING__").astype(str).values,
            "EDAD": both_df["EDAD"].fillna(-1.0).values,
            "ESTADO_CIVIL": both_df["ESTADO_CIVIL"].fillna("__MISSING__").astype(str).values,
            "TIPO_VIVIENDA": both_df["TIPO_VIVIENDA"].fillna("__MISSING__").astype(str).values,
            "NIVEL_EDUCATIVO": both_df["NIVEL_EDUCATIVO"].fillna("__MISSING__").astype(str).values,
            "NRO_MESES_ACTIVO_ENT_ULT60M": both_df["NRO_MESES_ACTIVO_ENT_ULT60M"].fillna(-1.0).values,
            "MESES_PENDIENTES_MAX": both_df["MESES_PENDIENTES_MAX"].fillna(-99.0).values,
            "NRO_CUO_PAG_MIN": both_df["NRO_CUO_PAG_MIN"].fillna(-99.0).values,
            "_ent_orig31": ent_orig31,
            "_sf_orig": sf_orig,
            "_ing_rnd": both_df["INGRESO"].fillna(-1.0).round(2).values,
            "_tkt_rnd": both_df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"].fillna(-1.0).round(2).values,
            "_plazo_rnd": both_df["PLAZO_PROM_MESES_ENT"].fillna(-1.0).round(2).values,
            "_tasa_rnd": both_df["TASA_MIN_ENT"].fillna(-1.0).round(2).values,
        },
        index=both_df.index,
    )
    return out


def match_pair_months(
    dp: pd.DataFrame,
    dc: pd.DataFrame,
    month_gap: int = 1,
) -> pd.DataFrame:
    """Find unambiguous 1-to-1 mutual best matches from `dp` (t-gap) to `dc` (t)."""
    if len(dp) == 0 or len(dc) == 0:
        return pd.DataFrame(columns=["_global_idx_p", "_global_idx_c", "_score"])

    candidates: list[pd.DataFrame] = []
    min_score = 14.5 if month_gap > 1 else 14.0

    def _collect(dp_sub: pd.DataFrame, dc_sub: pd.DataFrame, p_col: str, c_col: str) -> None:
        if len(dp_sub) == 0 or len(dc_sub) == 0:
            return
        dp_w = dp_sub.copy()
        dc_w = dc_sub.copy()
        dp_w["_bkey"] = dp_w["GENERO"] + "_" + dp_w[p_col].astype(str)
        dc_w["_bkey"] = dc_w["GENERO"] + "_" + dc_w[c_col].astype(str)

        vc_p = dp_w["_bkey"].value_counts()
        vc_c = dc_w["_bkey"].value_counts()
        huge = set(vc_p[vc_p > 350].index) & set(vc_c[vc_c > 350].index)
        if huge:
            dp_w = dp_w[~dp_w["_bkey"].isin(huge)]
            dc_w = dc_w[~dc_w["_bkey"].isin(huge)]

        m = dp_w.merge(dc_w, on="_bkey", suffixes=("_p", "_c"))
        if len(m) == 0:
            return

        ed_d = m["EDAD_c"].values - m["EDAD_p"].values
        ok = (ed_d >= 0) & (ed_d <= 1)

        sf_p = m["_sf_orig_p"].values
        sf_c = m["_sf_orig_c"].values
        sf_d = sf_c - sf_p
        ok &= (np.abs(sf_d) <= month_gap) | (sf_c == -999) | (sf_p == -999)

        ep, ec = m["_ent_orig31_p"].values, m["_ent_orig31_c"].values
        both_ent = (ep != -999999) & (ec != -999999)
        ent_d = np.abs(ec - ep)
        ing_p, ing_c = m["_ing_rnd_p"].values, m["_ing_rnd_c"].values
        ing_eq = (ing_p > 0) & (ing_c > 0) & (np.abs(ing_c - ing_p) <= 0.05)
        ok &= (~both_ent) | (ent_d <= 1) | (ing_eq & (sf_d == 0))

        # Guard: if income changed, require strict alignment on (ent, sf, EC, TV) to avoid false links
        log_diff = np.abs(np.log1p(np.maximum(ing_c, 0.0)) - np.log1p(np.maximum(ing_p, 0.0)))
        ing_close = ((ing_p > 0) & (ing_c > 0) & (log_diff <= 0.03)) | ((ing_p < 0) & (ing_c < 0))
        strict_anchor = (
            both_ent & (ent_d <= 1) & (sf_d == 0)
            & (m["ESTADO_CIVIL_p"].values == m["ESTADO_CIVIL_c"].values)
            & (m["TIPO_VIVIENDA_p"].values == m["TIPO_VIVIENDA_c"].values)
        )
        ok &= ing_close | strict_anchor

        ad = m["NRO_MESES_ACTIVO_ENT_ULT60M_c"].values - m["NRO_MESES_ACTIVO_ENT_ULT60M_p"].values
        ok &= (ad >= -1) & (ad <= month_gap)

        m = m.loc[ok]
        if len(m) == 0:
            return

        ing_p = m["_ing_rnd_p"].values
        ing_c = m["_ing_rnd_c"].values
        both_ing = (ing_p > 0) & (ing_c > 0)
        ing_eq = both_ing & (np.abs(ing_c - ing_p) <= 0.05)
        log_diff = np.abs(np.log1p(np.maximum(ing_c, 0.0)) - np.log1p(np.maximum(ing_p, 0.0)))
        ing_close = both_ing & (log_diff <= 0.03)

        score = np.zeros(len(m), dtype=np.float64)
        score += np.where(ing_eq, 4.5, np.where(ing_close, 2.5, np.where((ing_p < 0) & (ing_c < 0), 2.0, -1.0)))
        sf_d = m["_sf_orig_c"].values - m["_sf_orig_p"].values
        score += np.where(sf_d == 0, 3.0, -2.5)

        ep, ec = m["_ent_orig31_p"].values, m["_ent_orig31_c"].values
        ed = np.abs(ec - ep)
        score += np.where(
            (ep != -999999) & (ec != -999999),
            np.where(ed == 0, 4.0, np.where(ed == 1, 2.8, -2.0)),
            np.where((ep == -999999) & (ec == -999999), 2.0, -3.0),
        )

        ed_d = m["EDAD_c"].values - m["EDAD_p"].values
        score += np.where(ed_d == 0, 2.2, 1.2)
        score += np.where(m["ESTADO_CIVIL_p"].values == m["ESTADO_CIVIL_c"].values, 2.0, -2.5)
        score += np.where(m["TIPO_VIVIENDA_p"].values == m["TIPO_VIVIENDA_c"].values, 2.0, -2.5)
        ne_p, ne_c = m["NIVEL_EDUCATIVO_p"].values, m["NIVEL_EDUCATIVO_c"].values
        score += np.where(ne_p == ne_c, 1.8, np.where((ne_p == "__MISSING__") | (ne_c == "__MISSING__"), 0.0, -2.5))

        ad = m["NRO_MESES_ACTIVO_ENT_ULT60M_c"].values - m["NRO_MESES_ACTIVO_ENT_ULT60M_p"].values
        act_p = m["NRO_MESES_ACTIVO_ENT_ULT60M_p"].values
        score += np.where(
            ad == month_gap,
            1.5,
            np.where((ad >= 0) & (act_p >= 59 - month_gap), 1.3, np.where(ad >= 0, 0.2, -1.5)),
        )

        score += np.where(
            (m["_tkt_rnd_p"].values > 0) & (np.abs(m["_tkt_rnd_p"].values - m["_tkt_rnd_c"].values) <= 0.05), 1.2, 0.0
        )
        score += np.where(
            (m["_plazo_rnd_p"].values > 0) & (np.abs(m["_plazo_rnd_p"].values - m["_plazo_rnd_c"].values) <= 0.05),
            1.0,
            0.0,
        )
        score += np.where(
            (m["_tasa_rnd_p"].values > 0) & (np.abs(m["_tasa_rnd_p"].values - m["_tasa_rnd_c"].values) <= 0.02),
            0.8,
            0.0,
        )
        if month_gap == 1:
            mp_d = m["MESES_PENDIENTES_MAX_c"].values - m["MESES_PENDIENTES_MAX_p"].values
            cuo_d = m["NRO_CUO_PAG_MIN_c"].values - m["NRO_CUO_PAG_MIN_p"].values
            score += np.where((mp_d == -1) & (cuo_d == 1), 1.2, 0.0)

        keep = score >= min_score
        if keep.any():
            out = m.loc[keep, ["_global_idx_p", "_global_idx_c"]].copy()
            out["_score"] = score[keep]
            candidates.append(out)

    dp_ent = dp[dp["_ent_orig31"] != -999999]
    dc_ent = dc[dc["_ent_orig31"] != -999999]
    _collect(dp_ent, dc_ent, "_ent_orig31", "_ent_orig31")
    for shift in (-1, 1):
        dc_sh = dc_ent.copy()
        dc_sh["_ent_orig31_sh"] = dc_sh["_ent_orig31"] + shift
        _collect(dp_ent, dc_sh, "_ent_orig31", "_ent_orig31_sh")

    if month_gap == 1:
        dp_miss = dp[dp["_ent_orig31"] == -999999]
        dc_miss = dc[dc["_ent_orig31"] == -999999]
        _collect(dp_miss, dc_miss, "_sf_orig", "_sf_orig")
        if candidates:
            c_tmp = pd.concat(candidates, ignore_index=True)
            mp_set = set(c_tmp["_global_idx_p"].values)
            mc_set = set(c_tmp["_global_idx_c"].values)
        else:
            mp_set, mc_set = set(), set()
        dp_rem = dp[(~dp["_global_idx"].isin(mp_set)) & (dp["_ing_rnd"] > 0)].copy()
        dc_rem = dc[(~dc["_global_idx"].isin(mc_set)) & (dc["_ing_rnd"] > 0)].copy()
        if len(dp_rem) and len(dc_rem):
            dp_rem["_inc_sf"] = dp_rem["_ing_rnd"].astype(str) + "_" + dp_rem["_sf_orig"].astype(str)
            dc_rem["_inc_sf"] = dc_rem["_ing_rnd"].astype(str) + "_" + dc_rem["_sf_orig"].astype(str)
            _collect(dp_rem, dc_rem, "_inc_sf", "_inc_sf")

    if not candidates:
        return pd.DataFrame(columns=["_global_idx_p", "_global_idx_c", "_score"])

    cand = pd.concat(candidates, ignore_index=True)
    cand = cand.sort_values("_score", ascending=False).drop_duplicates(["_global_idx_p", "_global_idx_c"])

    cand_c = cand.sort_values(["_global_idx_c", "_score"], ascending=[True, False])
    c_vals = cand_c["_global_idx_c"].values
    is_c1 = np.ones(len(c_vals), dtype=bool)
    is_c1[1:] = c_vals[1:] != c_vals[:-1]
    is_c2 = np.zeros(len(c_vals), dtype=bool)
    is_c2[1:] = is_c1[:-1] & (c_vals[1:] == c_vals[:-1])
    top1_c = cand_c.loc[is_c1]
    top2_c = cand_c.loc[is_c2, ["_global_idx_c", "_score"]].rename(columns={"_score": "_s2_c"})

    cand_p = cand.sort_values(["_global_idx_p", "_score"], ascending=[True, False])
    p_vals = cand_p["_global_idx_p"].values
    is_p1 = np.ones(len(p_vals), dtype=bool)
    is_p1[1:] = p_vals[1:] != p_vals[:-1]
    is_p2 = np.zeros(len(p_vals), dtype=bool)
    is_p2[1:] = is_p1[:-1] & (p_vals[1:] == p_vals[:-1])
    top1_p = cand_p.loc[is_p1]
    top2_p = cand_p.loc[is_p2, ["_global_idx_p", "_score"]].rename(columns={"_score": "_s2_p"})

    mutual = top1_c.merge(top1_p[["_global_idx_p", "_global_idx_c"]], on=["_global_idx_p", "_global_idx_c"], how="inner")
    mutual = mutual.merge(top2_c, on="_global_idx_c", how="left").merge(top2_p, on="_global_idx_p", how="left")
    mc = mutual["_score"].values - np.nan_to_num(mutual["_s2_c"].values, nan=-999.0)
    mp = mutual["_score"].values - np.nan_to_num(mutual["_s2_p"].values, nan=-999.0)
    return mutual.loc[(mc > 0.05) & (mp > 0.05), ["_global_idx_p", "_global_idx_c", "_score"]].reset_index(drop=True)


def _eval_sow100_ground_truth(
    both_raw: pd.DataFrame,
    prev_idx: np.ndarray,
    m1: str,
    m2: str,
) -> dict[str, float | int]:
    """Measure independent precision and recall on exact SOW_ENT=100% balance handoffs."""
    d1 = both_raw[both_raw[DATE_COL] == m1].copy()
    d2 = both_raw[(both_raw[DATE_COL] == m2) & (both_raw["SOW_ENT"] == 100.0) & both_raw["SALCAP_TOT_RCC"].notna()].copy()
    d1["_gidx"] = d1.index.values
    d2["_gidx"] = d2.index.values
    d1["bal_c"] = np.round(d1["SALDO_VIGENTE"] * 100.0).astype("int64")
    d2["rcc_c"] = np.round(d2["SALCAP_TOT_RCC"] * 100.0).astype("int64")
    c1 = d1["bal_c"].value_counts()
    c2 = d2["rcc_c"].value_counts()
    uniq = set(c1[c1 == 1].index) & set(c2[c2 == 1].index)
    gt = pd.merge(
        d1[d1["bal_c"].isin(uniq) & (d1["bal_c"] >= 100000)],
        d2[d2["rcc_c"].isin(uniq)],
        left_on="bal_c",
        right_on="rcc_c",
        suffixes=("_1", "_2"),
    )
    gt = gt[(gt["GENERO_1"] == gt["GENERO_2"]) & (gt["EDAD_2"].sub(gt["EDAD_1"]).isin([0, 1]))]
    pred = prev_idx[gt["_gidx_2"].values]
    truth = gt["_gidx_1"].values
    linked = pred != -1
    return {
        "gt_pairs": int(len(gt)),
        "precision": float((pred[linked] == truth[linked]).mean()) if linked.any() else 0.0,
        "recall": float((pred == truth).mean()) if len(gt) else 0.0,
    }


def resolve_entities(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    force_recompute: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build or load 1-to-1 consecutive links and Train Union-Find `CLIENT_GROUP` clusters."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    n_tr = len(tr_df)
    n_te = len(te_df)
    n_all = n_tr + n_te

    if not force_recompute and ENTITY_CACHE_PATH.exists() and ENTITY_REPORT_PATH.exists():
        npz = np.load(ENTITY_CACHE_PATH)
        if len(npz["prev_idx"]) == n_all and len(npz["client_group"]) == n_tr:
            rep = json.loads(ENTITY_REPORT_PATH.read_text(encoding="utf-8"))
            return {k: npz[k] for k in npz.files}, rep

    t0 = time.time()
    both_raw = pd.concat(
        [tr_df.drop(columns=[TARGET_COL], errors="ignore"), te_df],
        axis=0,
        ignore_index=True,
    )
    mf = _prepare_matching_frame(both_raw)

    prev_idx = np.full(n_all, -1, dtype=np.int64)
    link_score = np.zeros(n_all, dtype=np.float32)

    parent = np.arange(n_tr, dtype=np.int64)
    months_mask = (1 << tr_df["MONTH_IDX"].values.astype(np.int64)).astype(np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union_safe(a: int, b: int) -> bool:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return False
        if (months_mask[ra] & months_mask[rb]) != 0:
            return False
        parent[rb] = ra
        months_mask[ra] |= months_mask[rb]
        return True

    transition_stats: dict[str, dict[str, float | int]] = {}
    for i in range(len(ALL_MONTHS) - 1):
        m1, m2 = ALL_MONTHS[i], ALL_MONTHS[i + 1]
        d1 = mf[mf[DATE_COL] == m1]
        d2 = mf[mf[DATE_COL] == m2]
        m = match_pair_months(d1, d2, month_gap=1)
        p_arr = m["_global_idx_p"].values
        c_arr = m["_global_idx_c"].values
        s_arr = m["_score"].values
        prev_idx[c_arr] = p_arr
        link_score[c_arr] = s_arr.astype(np.float32)

        if i < 3:
            for p, c in zip(p_arr, c_arr):
                _union_safe(int(p), int(c))

        gt_eval = _eval_sow100_ground_truth(both_raw, prev_idx, m1, m2)
        transition_stats[f"{m1}->{m2}"] = {
            "links": int(len(m)),
            "coverage": float(len(m) / len(d2)),
            **gt_eval,
        }

    # Skip-month Union-Find edges (gap=2, 3) ONLY among Train rows not already connected to target month
    skip_edges: dict[str, int] = {}
    for gap in (2, 3):
        for i in range(4 - gap):
            m1, m2 = ALL_MONTHS[i], ALL_MONTHS[i + gap]
            bit1, bit2 = 1 << i, 1 << (i + gap)
            d1_full = mf[mf[DATE_COL] == m1]
            d2_full = mf[mf[DATE_COL] == m2]
            keep1 = np.array([(months_mask[_find(idx)] & bit2) == 0 for idx in d1_full["_global_idx"].values], dtype=bool)
            keep2 = np.array([(months_mask[_find(idx)] & bit1) == 0 for idx in d2_full["_global_idx"].values], dtype=bool)
            ms = match_pair_months(d1_full.loc[keep1], d2_full.loc[keep2], month_gap=gap)
            added = 0
            for p, c in zip(ms["_global_idx_p"].values, ms["_global_idx_c"].values):
                if _union_safe(int(p), int(c)):
                    added += 1
            skip_edges[f"{m1}->{m2}"] = int(added)

    roots = np.array([_find(i) for i in range(n_tr)], dtype=np.int64)
    _, client_group = np.unique(roots, return_inverse=True)
    client_group = client_group.astype(np.int64)

    # Multi-hop consecutive chains (lag2, lag3) for later feature construction
    lag2_idx = np.where(prev_idx != -1, prev_idx[np.maximum(prev_idx, 0)], -1)
    lag2_idx[prev_idx == -1] = -1
    lag3_idx = np.where(lag2_idx != -1, prev_idx[np.maximum(lag2_idx, 0)], -1)
    lag3_idx[lag2_idx == -1] = -1
    has_lag1 = (prev_idx != -1).astype(np.int8)

    # Verify zero same-month collisions inside Train Union-Find groups
    grp_month_pairs = pd.DataFrame({"g": client_group, "m": tr_df["MONTH_IDX"].values})
    max_same_month = int(grp_month_pairs.value_counts().max())
    assert max_same_month == 1, f"Same-month Union-Find collision detected: max={max_same_month}"

    comp_sizes = pd.Series(client_group).value_counts().value_counts().sort_index()
    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_train": int(n_tr),
        "n_test": int(n_te),
        "n_train_groups": int(client_group.max() + 1),
        "max_rows_per_group_same_month": max_same_month,
        "group_size_distribution": {int(k): int(v) for k, v in comp_sizes.items()},
        "transitions": transition_stats,
        "skip_month_union_edges_added": skip_edges,
    }
    arrays = {
        "prev_idx": prev_idx,
        "lag2_idx": lag2_idx,
        "lag3_idx": lag3_idx,
        "has_lag1": has_lag1,
        "link_score": link_score,
        "client_group": client_group,
    }
    np.savez_compressed(ENTITY_CACHE_PATH, **arrays)
    ENTITY_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return arrays, report


if __name__ == "__main__":
    tr_raw, te_raw, _ = load_raw_data()
    tr_clean, te_clean = clean_base_features(tr_raw, te_raw, cat_mode="str")
    _, rep = resolve_entities(tr_clean, te_clean, force_recompute=True)
    print(json.dumps(rep, indent=2))
