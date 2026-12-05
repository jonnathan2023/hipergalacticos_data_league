"""Prepara los datos del MVP "Radar de Crédito" (se corre UNA vez, ~5 min).

Genera en resultados_mvp/:
  scores_septiembre.csv  los 68,248 clientes de septiembre con: probabilidad del submission ganador,
                         probabilidad calibrada, prioridad, momento de contacto, cliente nuevo,
                         oportunidad de captura y sus 3 razones principales.
  backtest_agosto.csv    predicciones de agosto hechas SIN ver a esos clientes (validación disjoint)
                         + lo que pasó de verdad + la regla simple (línea base).
  resumen_mvp.json       números clave para la app y la presentación.

Necesita (ya están en replica_ranking/):
  submissions/sub_ranking_lagy_SUBIDO.csv   (el ganador)
  outputs/oof_ensemble_disjoint.npy         (predicciones de agosto del ensemble)
  data/*.csv

Uso: botón ▶ en VS Code, o  python src/preparar_mvp.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, ID_COL, OOT_VAL_MONTH, OUTPUTS_DIR, SUB_PROB_COL, TARGET_COL  # noqa: E402
from src.replicar_sub_ranking import FEATS, LGB_BIG, MAY_AUG, lag_merge, load_frames, relabel_july  # noqa: E402

OUT = PROJECT_ROOT / "resultados_mvp"
WINNER = PROJECT_ROOT / "submissions" / "sub_ranking_lagy_SUBIDO.csv"
BASELINE_VAR = "NROENT_DIR_CONSUMO_RCC_3M"   # mejor variable sola (AUC ~0.66): la "regla simple"

# Nombres entendibles para un asesor (las variables que más pesan)
LABELS = {
    "NROENT_DIR_CONSUMO_RCC_3M": "Entidades con crédito de consumo (3 meses)",
    "NROENT_TOT_RCC": "Entidades con deuda en el sistema",
    "NROENT_USO_TARJ_RCC": "Entidades donde usa tarjeta",
    "MTOUSO_TARJETA_RCC": "Uso de tarjetas en el sistema (S/)",
    "CARD_TO_INCOME": "Uso de tarjeta respecto a su ingreso",
    "CARD_TO_PROM_INC_RCC": "Uso de tarjeta respecto a su promedio histórico",
    "AVG_CARD_PER_ENTITY": "Uso de tarjeta por entidad",
    "CARD_SHARE_OF_CONSUMO": "Peso de la tarjeta en su deuda de consumo",
    "SOW_ENT": "Participación del banco en su deuda (%)",
    "RATIO_SALDO_VIG_TO_RCC": "Deuda con el banco / deuda total",
    "IMPLIED_EXT_SALDO_SOW": "Deuda en otros bancos (S/)",
    "EXT_SALDO_RCC": "Deuda fuera del banco (S/)",
    "DTI_EXT": "Deuda en otros bancos / ingreso",
    "DTI_RCC": "Deuda total / ingreso",
    "PROM_INC_TO_RCC": "Deuda histórica promedio / deuda actual",
    "PROM_INC_TO_INCOME": "Deuda histórica promedio / ingreso",
    "PROM_INC_RCC_ULT60M": "Deuda promedio últimos 5 años (S/)",
    "SALDO_VIGENTE": "Saldo vigente con el banco (S/)",
    "INGRESO": "Ingreso (S/)",
    "EDAD": "Edad",
    "MESES_PENDIENTES_MAX": "Meses que le faltan por pagar",
    "AVANCE_MONTO_MAX": "Avance de pago de su crédito (%)",
    "MESES_VIG_CREORI_MIN": "Antigüedad de su crédito más reciente (meses)",
    "TASA_MAXIMA_ACTUAL_ENT": "Tasa de su crédito actual (%)",
    "DESEM_PER_ACTIVE_MONTH": "Frecuencia de desembolsos con el banco",
    "DESEM_FREQ_60M": "Desembolsos por mes de relación (5 años)",
    "NRO_DESEMBOLSOS_ENT_ULT60M": "Desembolsos con el banco (5 años)",
    "PEOR_ATRASO_RCC": "Peor atraso en el sistema (días)",
    "RATIOSALDO_RCC_3M": "Crecimiento de su deuda (3 meses)",
    "RCC_GROWTH_AMOUNT": "Aumento de su deuda total (S/)",
    "SALDO_CONVENIO_PROM_RCC_ULT12M": "Deuda por convenio (12 meses)",
    "ANTIGUEDAD_SF_CAPPED": "Antigüedad en el sistema financiero (meses)",
    "AGE_AT_SF_START": "Edad al entrar al sistema financiero",
}


def label(f: str) -> str:
    return LABELS.get(f, f.replace("_", " ").capitalize())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("1. Cargando datos...", flush=True)
    tr, te = load_frames()
    y_rel, w_rel = relabel_july(tr)
    win = pd.read_csv(WINNER)
    assert (win[ID_COL].values == te[ID_COL].values).all(), "El ganador no está en el mismo orden que prueba.csv"
    prob = win[SUB_PROB_COL].values

    # ---------------- historial: ¿pidió crédito en septiembre (y_Aug) o en agosto (y_Jul corregido)?
    cols = [DATE_COL, "MONTH_IDX", "PSEUDO_CLIENT_ID"]
    allc = pd.concat([tr[cols].assign(Y=y_rel.astype(float), W=w_rel), te[cols].assign(Y=np.nan, W=np.nan)], ignore_index=True)
    m2 = lag_merge(allc, ["Y", "W"], 2, "L2_")
    pidio_ago = np.where(m2["L2_W"].values[len(tr):] > 0, m2["L2_Y"].values[len(tr):], np.nan)

    # ---------------- backtest de agosto (predicciones hechas sin ver a esos clientes)
    print("2. Backtest de agosto...", flush=True)
    va = tr[DATE_COL].values == OOT_VAL_MONTH
    aug = tr[va]
    oof = np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy")
    bt = pd.DataFrame({
        ID_COL: aug[ID_COL].values,
        "y": aug[TARGET_COL].values,
        "score_modelo": oof,
        "score_regla": aug[BASELINE_VAR].fillna(-1).values + 1e-6 * aug["MTOUSO_TARJETA_RCC"].fillna(0).rank(pct=True).values,
    })
    bt.to_csv(OUT / "backtest_agosto.csv", index=False)
    auc_m, auc_r = roc_auc_score(bt["y"], bt["score_modelo"]), roc_auc_score(bt["y"], bt["score_regla"])
    print(f"   AUC agosto: modelo={auc_m:.4f} | regla simple={auc_r:.4f} | azar=0.5000", flush=True)

    # ---------------- calibración: percentil del score -> tasa real observada en agosto
    pct_aug = pd.Series(oof).rank(pct=True).values
    iso = IsotonicRegression(out_of_bounds="clip").fit(pct_aug, bt["y"].values)
    pct_sep = pd.Series(prob).rank(pct=True).values
    prob_cal = iso.predict(pct_sep)

    # ---------------- razones: contribuciones de un LightGBM "explicador" (julio corregido, mayo-agosto)
    print("3. Calculando razones por cliente (~2-3 min)...", flush=True)
    idx = np.flatnonzero(np.isin(tr[DATE_COL].values, list(MAY_AUG)) & (w_rel > 0))
    expl = lgb.train({**LGB_BIG, "random_state": 42}, lgb.Dataset(tr.iloc[idx][FEATS], y_rel[idx]), num_boost_round=1280)
    contrib = expl.predict(te[FEATS], pred_contrib=True)[:, :-1]   # última columna = sesgo
    top = np.argsort(-contrib, axis=1)[:, :3]
    razones = []
    for i in range(3):
        f_idx = top[:, i]
        vals = te[FEATS].to_numpy()[np.arange(len(te)), f_idx]
        razones.append([f"{label(FEATS[j])}: {v:,.1f}" if isinstance(v, (int, float, np.floating)) and pd.notna(v)
                        else f"{label(FEATS[j])}: {v}" for j, v in zip(f_idx, vals)])

    # ---------------- tabla final de septiembre
    sow = te["SOW_ENT"].values
    pct = pd.Series(prob).rank(pct=True, ascending=False).values      # 0 = el más probable
    prioridad = np.select([pct <= 0.10, pct <= 0.30], ["1. Llamar hoy", "2. Esta semana"], "3. No priorizar")
    oportunidad = prob_cal * (1 - np.clip(np.nan_to_num(sow, nan=100.0), 0, 100) / 100.0)
    sc = pd.DataFrame({
        ID_COL: te[ID_COL].values,
        "PROB": prob,
        "PROB_CAL": prob_cal,
        "TOP_PCT": pct,
        "PRIORIDAD": prioridad,
        "OPORTUNIDAD_CAPTURA": oportunidad,
        "PIDIO_CREDITO_SEP": te["LAG1_TARGET"].values,
        "PIDIO_CREDITO_AGO": pidio_ago,
        "CLIENTE_NUEVO": (te["HAS_LAG1"].values == 0).astype(int),
        "SOW_ENT": sow,
        "NROENT_TOT_RCC": te["NROENT_TOT_RCC"].values,
        BASELINE_VAR: te[BASELINE_VAR].values,
        "MTOUSO_TARJETA_RCC": te["MTOUSO_TARJETA_RCC"].values,
        "SALDO_VIGENTE": te["SALDO_VIGENTE"].values,
        "INGRESO": te["INGRESO"].values,
        "EDAD": te["EDAD"].values,
        "RAZON_1": razones[0],
        "RAZON_2": razones[1],
        "RAZON_3": razones[2],
    })
    sc.to_csv(OUT / "scores_septiembre.csv", index=False)

    resumen = {
        "n_clientes_sep": int(len(sc)),
        "creditos_esperados_sep": float(prob_cal.sum()),
        "tasa_real_agosto": float(bt["y"].mean()),
        "auc_agosto_modelo": float(auc_m),
        "auc_agosto_regla": float(auc_r),
        "public_kaggle": 0.725772,
        "nota_calibracion": "probabilidad calibrada con lo observado en agosto (supone que septiembre se comporta como agosto)",
    }
    (OUT / "resumen_mvp.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nListo. Créditos esperados en octubre: {prob_cal.sum():,.0f} de {len(sc):,} clientes", flush=True)
    print(f"Archivos en {OUT}", flush=True)


if __name__ == "__main__":
    main()
