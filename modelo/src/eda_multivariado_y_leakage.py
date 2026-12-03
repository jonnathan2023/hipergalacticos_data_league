"""Diagnostico de outliers multivariados (Isolation Forest sin supuesto de normalidad)
y auditoria profunda de inconsistencias / data leakage.

REGLA ESTRICTA:
Toda estadistica (medianas de imputacion, cortes de arboles de aislamiento,
umbrales de percentiles) se calcula EXCLUSIVAMENTE sobre Train_Base (May-Jul).
Val_OOT (Ago) y Test (Sep) solo se transforman/puntuan usando lo ajustado en Train_Base.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "modelo" / "reports"

TRAIN_MONTHS = ["2025-05-31", "2025-06-30", "2025-07-31"]
VAL_MONTH = "2025-08-31"


def _c_factor(n: int) -> float:
    """Factor de normalizacion c(n) del path length en Isolation Forest (Liu et al., 2008)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649) - 2.0 * (n - 1.0) / n


class NumpyIsolationForest:
    """Isolation Forest vectorizado en NumPy puro (no asume normalidad ni escala)."""

    def __init__(self, n_estimators: int = 150, max_samples: int = 256, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.max_depth = int(np.ceil(np.log2(max(max_samples, 2))))
        self.trees: list[dict] = []

    def _build_tree(self, X: np.ndarray, depth: int, rng: np.random.Generator) -> dict:
        n, d = X.shape
        if depth >= self.max_depth or n <= 1:
            return {"leaf": True, "size": n}

        # Elegir columna con varianza > 0
        cols = rng.permutation(d)
        split_col = None
        min_v = max_v = 0.0
        for c in cols:
            col_vals = X[:, c]
            mn = float(col_vals.min())
            mx = float(col_vals.max())
            if mx > mn:
                split_col = int(c)
                min_v, mx_v = mn, mx
                max_v = mx_v
                break
        if split_col is None:
            return {"leaf": True, "size": n}

        thr = float(rng.uniform(min_v, max_v))
        left_mask = X[:, split_col] < thr
        return {
            "leaf": False,
            "col": split_col,
            "thr": thr,
            "left": self._build_tree(X[left_mask], depth + 1, rng),
            "right": self._build_tree(X[~left_mask], depth + 1, rng),
        }

    def fit(self, X: np.ndarray) -> "NumpyIsolationForest":
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        psi = min(self.max_samples, n)
        self.psi_ = psi
        self.c_psi_ = _c_factor(psi)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=psi, replace=False)
            self.trees.append(self._build_tree(X[idx], 0, rng))
        return self

    def _path_lengths_tree(self, node: dict, X: np.ndarray, idx: np.ndarray, depth: int, out: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node["leaf"]:
            out[idx] = depth + _c_factor(node["size"])
            return
        col = node["col"]
        thr = node["thr"]
        go_left = X[idx, col] < thr
        self._path_lengths_tree(node["left"], X, idx[go_left], depth + 1, out)
        self._path_lengths_tree(node["right"], X, idx[~go_left], depth + 1, out)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Retorna score en (0, 1): valores cercanos a 1 indican anomalias multivariadas."""
        n = X.shape[0]
        total_depth = np.zeros(n, dtype=np.float64)
        all_idx = np.arange(n)
        for tree in self.trees:
            depths = np.empty(n, dtype=np.float64)
            self._path_lengths_tree(tree, X, all_idx, 0, depths)
            total_depth += depths
        avg_depth = total_depth / len(self.trees)
        return np.power(2.0, -avg_depth / self.c_psi_)


def prepare_numeric_matrix(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Imputa nulos usando EXCLUSIVAMENTE la mediana de Train_Base."""
    medians = train_df[cols].median()
    X_tr = train_df[cols].fillna(medians).to_numpy(dtype=np.float64)
    X_va = val_df[cols].fillna(medians).to_numpy(dtype=np.float64)
    X_te = test_df[cols].fillna(medians).to_numpy(dtype=np.float64)
    return X_tr, X_va, X_te


def run_isolation_forest_audit(
    train_base: pd.DataFrame, val_oot: pd.DataFrame, test: pd.DataFrame
) -> dict[str, object]:
    """Ejecuta Isolation Forest en espacio completo y subespacio financiero."""
    # Excluir ANTIGÜEDAD_SF sin capear para no detectar meses por el techo SBS
    tr = train_base.copy()
    va = val_oot.copy()
    te = test.copy()
    for d in (tr, va, te):
        d["ANTIGUEDAD_SF_CAPPED"] = np.minimum(d["ANTIGÜEDAD_SF"], 225.0)
        d["PLAZO_MIN_ORI_MESES"] = d["PLAZO_MESES_MIN_ORI"] / 30.4375

    all_num_cols = [
        c for c in te.columns
        if te[c].dtype != "object" and c not in ["ANTIGÜEDAD_SF", "PLAZO_MESES_MIN_ORI"]
    ]
    fin_cols = [
        "INGRESO",
        "SALCAP_TOT_RCC",
        "SALDO_VIGENTE",
        "MONTO_DESEMBOLSADO_ENT",
        "MTOUSO_TARJETA_RCC",
        "SALDO_CONSUMO_PROM_RCC_ULT3M",
        "SALDO_CONVENIO_PROM_RCC_ULT12M",
        "TASA_MAXIMA_ACTUAL_ENT",
        "PLAZO_MIN_ORI_MESES",
        "EDAD",
    ]

    results = {}
    for name, cols in [("iforest_global", all_num_cols), ("iforest_capacidad_fin", fin_cols)]:
        X_tr, X_va, X_te = prepare_numeric_matrix(tr, va, te, cols)
        iso = NumpyIsolationForest(n_estimators=150, max_samples=256, random_state=42).fit(X_tr)
        s_tr = iso.anomaly_score(X_tr)
        s_va = iso.anomaly_score(X_va)
        s_te = iso.anomaly_score(X_te)

        # Umbrales calculados SOLO en Train_Base
        thr_99 = float(np.quantile(s_tr, 0.99))
        thr_995 = float(np.quantile(s_tr, 0.995))

        tr_out = s_tr >= thr_99
        va_out = s_va >= thr_99
        te_out = s_te >= thr_99

        # Perfil comparativo en Train_Base de outliers vs normales
        prof_cols = ["INGRESO", "SALCAP_TOT_RCC", "SALDO_VIGENTE", "MTOUSO_TARJETA_RCC", "MONTO_DESEMBOLSADO_ENT", "PEOR_ATRASO_RCC", "EDAD"]
        med_out = tr.loc[tr_out, prof_cols].median().round(2).to_dict()
        med_norm = tr.loc[~tr_out, prof_cols].median().round(2).to_dict()

        results[name] = {
            "n_features": len(cols),
            "thr_p99_train": round(thr_99, 5),
            "thr_p995_train": round(thr_995, 5),
            "pct_ge_p99_train": round(float(np.mean(tr_out) * 100), 3),
            "pct_ge_p99_val": round(float(np.mean(va_out) * 100), 3),
            "pct_ge_p99_test": round(float(np.mean(te_out) * 100), 3),
            "pct_ge_p995_val": round(float(np.mean(s_va >= thr_995) * 100), 3),
            "pct_ge_p995_test": round(float(np.mean(s_te >= thr_995) * 100), 3),
            "train_target_outlier_p99": round(float(tr.loc[tr_out, "TARGET"].mean()), 4),
            "train_target_normal": round(float(tr.loc[~tr_out, "TARGET"].mean()), 4),
            "val_target_outlier_p99": round(float(va.loc[va_out, "TARGET"].mean()), 4),
            "val_target_normal": round(float(va.loc[~va_out, "TARGET"].mean()), 4),
            "median_profile_outlier_train": med_out,
            "median_profile_normal_train": med_norm,
        }
    return results


def run_deep_consistency_and_leakage_checks(
    train_base: pd.DataFrame, val_oot: pd.DataFrame, test: pd.DataFrame
) -> dict[str, object]:
    """Chequea inconsistencias estructurales, sentinelas y posibles fugas."""
    checks_summary = {}

    for name, df in [("Train_Base", train_base), ("Val_OOT", val_oot), ("Test", test)]:
        c: dict[str, object] = {}
        # 1. Consistencia de antiguedad y meses activos
        c["meses_vig_gt_antig_primer_desem"] = int(
            (df["MESES_VIG_CREORI_MIN"] > df["ANTIGUEDAD_PRIMER_DESEM_ENT"] + 0.1).fillna(False).sum()
        )
        c["meses_activo_60m_gt_antig_primer_desem_plus_2"] = int(
            (df["NRO_MESES_ACTIVO_ENT_ULT60M"] > df["ANTIGUEDAD_PRIMER_DESEM_ENT"] + 2.0).fillna(False).sum()
        )
        # 2. Tarjetas: uso == 0 vs monto == 0
        tarj_n = df["NROENT_USO_TARJ_RCC"]
        tarj_m = df["MTOUSO_TARJETA_RCC"]
        c["tarj_cnt0_but_mto_gt0"] = int(((tarj_n == 0) & (tarj_m > 0)).fillna(False).sum())
        c["tarj_cnt_gt0_but_mto0"] = int(((tarj_n > 0) & (tarj_m == 0)).fillna(False).sum())

        # 3. STDDEV == 0 vs COEF_VAR == 0 en 6M, 12M, 24M, 60M
        for w in ["6M", "12M", "24M"]:
            s_col = f"SALDO_STDDEV_ENT_ULT{w}"
            cv_col = f"SALDO_COEF_VAR_ENT_ULT{w}"
            c[f"mismatch_zero_{w}"] = int(((df[s_col] == 0) != (df[cv_col] == 0)).sum())

        # 4. SOW_ENT vs SALDO_VIGENTE / SALCAP_TOT_RCC * 100
        ratio_sow = (df["SALDO_VIGENTE"] / df["SALCAP_TOT_RCC"]) * 100.0
        diff_sow = (df["SOW_ENT"] - ratio_sow).abs()
        c["sow_diff_gt_5pct_pts"] = int((diff_sow > 5.0).fillna(False).sum())
        c["sow_diff_median_pts"] = round(float(diff_sow.median()), 4)

        # 5. SOW_ENT vs SALDO_CMAC_ENTRE_SALDOTOT (si la entidad es CMAC, CMAC >= SOW)
        c["sow_gt_cmac_pct"] = int((df["SOW_ENT"] > df["SALDO_CMAC_ENTRE_SALDOTOT"] + 1.0).fillna(False).sum())

        # 6. TICKET_PROMEDIO * NRO_DESEMBOLSOS_ENT_ULT60M vs MONTO_DESEMBOLSADO_ENT
        est_monto = df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] * df["NRO_DESEMBOLSOS_ENT_ULT60M"]
        c["monto_gt_ticket_x_desem60m_pct"] = round(
            float(((df["MONTO_DESEMBOLSADO_ENT"] - est_monto).abs() > 1.0).fillna(False).mean() * 100), 2
        )

        # 7. Valores centinela sospechosos (ej. 999, 9999, -999, TASA == 0)
        c["tasa_actual_eq_0"] = int((df["TASA_MAXIMA_ACTUAL_ENT"] == 0).sum())
        c["plazo_ori_eq_0"] = int((df["PLAZO_MESES_MIN_ORI"] == 0).sum())
        c["ingreso_exact_round_1000_pct"] = round(float((df["INGRESO"] % 1000 == 0).mean() * 100), 2)

        checks_summary[name] = c

    # 8. Verificar si ID_REGISTRO guarda orden oculto o fuga por deciles en Train_Base y Val_OOT
    id_leak = {}
    for name, df in [("Train_Base", train_base), ("Val_OOT", val_oot)]:
        id_num = df["ID_REGISTRO"].str.replace("DL", "", regex=False).astype(int)
        dec = pd.qcut(id_num, 10, labels=False)
        rates = df.groupby(dec)["TARGET"].mean().round(4).to_dict()
        id_leak[name] = {
            "target_rate_min_decile": min(rates.values()),
            "target_rate_max_decile": max(rates.values()),
            "corr": round(float(id_num.corr(df["TARGET"])), 5),
        }

    # 9. Verificar calidad fisica del enlace CLIENT_KEY entre meses consecutivos (Train_Base -> Val_OOT)
    fecha_idx = {"2025-05-31": 0, "2025-06-30": 1, "2025-07-31": 2, "2025-08-31": 3}
    tr_va = pd.concat([train_base, val_oot], ignore_index=True)
    tr_va["m_idx"] = tr_va["FECHA"].map(fecha_idx)
    tr_va["sf_orig"] = tr_va["ANTIGÜEDAD_SF"] - tr_va["m_idx"]
    tr_va["desem_orig"] = (tr_va["ANTIGUEDAD_PRIMER_DESEM_ENT"] - tr_va["m_idx"]).round(0)
    key1 = ["GENERO", "INGRESO", "sf_orig", "desem_orig"]
    jul = tr_va[tr_va["FECHA"] == "2025-07-31"].dropna(subset=key1).drop_duplicates(subset=key1, keep=False)
    ago = tr_va[tr_va["FECHA"] == "2025-08-31"].dropna(subset=key1).drop_duplicates(subset=key1, keep=False)
    m = ago.merge(jul, on=key1, suffixes=("_ago", "_jul"))
    d_edad = m["EDAD_ago"] - m["EDAD_jul"]
    d_act = m["NRO_MESES_ACTIVO_ENT_ULT60M_ago"] - m["NRO_MESES_ACTIVO_ENT_ULT60M_jul"]
    d_desem = m["ANTIGUEDAD_PRIMER_DESEM_ENT_ago"] - m["ANTIGUEDAD_PRIMER_DESEM_ENT_jul"]
    panel_sanity = {
        "matched_jul_ago": int(len(m)),
        "edad_delta_in_0_or_1_pct": round(float(d_edad.isin([0, 1]).mean() * 100), 3),
        "edad_delta_negative_or_gt1_cnt": int((~d_edad.isin([0, 1])).sum()),
        "meses_activo_delta_in_0_or_1_pct": round(float(d_act.isin([0, 1]).mean() * 100), 3),
        "antig_desem_delta_0_to_2_pct": round(float(((d_desem >= 0.0) & (d_desem <= 2.0)).mean() * 100), 3),
        "same_estado_civil_pct": round(float((m["ESTADO_CIVIL_ago"] == m["ESTADO_CIVIL_jul"]).mean() * 100), 3),
    }

    return {
        "structural_checks": checks_summary,
        "id_registro_leak_check": id_leak,
        "panel_key1_physical_sanity_jul_to_ago": panel_sanity,
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_full = pd.read_csv(DATA_DIR / "entrenamiento.csv", low_memory=False)
    test = pd.read_csv(DATA_DIR / "prueba.csv", low_memory=False)

    train_base = train_full[train_full["FECHA"].isin(TRAIN_MONTHS)].copy()
    val_oot = train_full[train_full["FECHA"] == VAL_MONTH].copy()

    iforest_res = run_isolation_forest_audit(train_base, val_oot, test)
    consistency_res = run_deep_consistency_and_leakage_checks(train_base, val_oot, test)

    report = {
        "isolation_forest_fitted_on_train_base_only": iforest_res,
        "consistency_and_leakage_audit": consistency_res,
    }
    out_path = REPORTS_DIR / "eda_multivariado_y_leakage.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
