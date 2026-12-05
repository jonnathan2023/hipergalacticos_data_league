"""Calcula el "Score breakdown" (SHAP) de cada cliente de septiembre para el tablero. Se corre UNA vez (~3 min).

Genera resultados_mvp/shap_septiembre.csv con los 6 factores que más pesan en cada cliente:
  F1..F6 = nombre entendible de la variable, V1..V6 = valor del cliente, C1..C6 = impacto
  (positivo = sube la probabilidad, negativo = la baja; en escala del modelo, log-odds).

Usa un LightGBM "explicador" entrenado con las mismas variables y la misma etiqueta (julio corregido,
mayo-agosto) que el modelo ganador. Su contribución por variable es SHAP exacto (TreeSHAP, pred_contrib).

Uso: botón ▶ en VS Code (después de preparar_mvp.py). Luego vuelve a correr crear_dashboard.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, ID_COL  # noqa: E402
from src.replicar_sub_ranking import FEATS, LGB_BIG, MAY_AUG, load_frames, relabel_july  # noqa: E402

OUT = PROJECT_ROOT / "resultados_mvp"
N_TOP = 6

# Nombres entendibles (para el asesor y el jurado)
LABELS = {
    "NROENT_DIR_CONSUMO_RCC_3M": "Entidades con crédito de consumo (3 m)",
    "PROM_INC_TO_INCOME": "Deuda histórica / ingreso",
    "PROM_INC_TO_RCC": "Deuda histórica / deuda actual",
    "CARD_TO_PROM_INC_RCC": "Uso de tarjeta / deuda histórica",
    "DESEM_PER_ACTIVE_MONTH": "Desembolsos por mes activo",
    "AGE_AT_SF_START": "Edad al entrar al sistema financiero",
    "SALDO_CONVENIO_PROM_RCC_ULT12M": "Deuda por convenio (12 m, S/)",
    "RATIOSALDO_RCC_3M": "Crecimiento de su deuda (3 m)",
    "ENT_RECENT_DELTA_PROXY": "Cambio reciente de su deuda (S/)",
    "TICKET_TO_PROM_INC_RCC": "Monto de crédito / deuda histórica",
    "MTOUSO_TARJETA_RCC": "Uso de tarjetas en el sistema (S/)",
    "DESEM_FREQ_60M": "Frecuencia de desembolsos (5 años)",
    "INGRESO": "Ingreso mensual (S/)",
    "TASA_MIN_ENT": "Tasa más baja que tuvo en el banco (%)",
    "SALDO_TO_MONTO_DESEM": "Saldo / monto desembolsado",
    "CONVENIO_SHARE_RCC": "Peso de deuda por convenio",
    "TASA_MAXIMA_ACTUAL_ENT": "Tasa de su crédito actual (%)",
    "DTI_ENT": "Deuda con el banco / ingreso",
    "ANTIGUEDAD_SF_CAPPED": "Antigüedad en el sistema financiero (m)",
    "ANTIGÜEDAD_SF": "Antigüedad en el sistema financiero (m)",
    "PEOR_ATRASO_RCC": "Peor atraso en el sistema (días)",
    "ESTADO_CIVIL": "Estado civil",
    "SOW_ENT": "% de su deuda que está en el banco",
    "MORTGAGE_OTHER_DEBT_EST": "Otras deudas estimadas (S/)",
    "IMPLIED_EXT_SALDO_SOW": "Deuda en otros bancos (S/)",
    "MESES_PENDIENTES_MAX": "Meses que le faltan por pagar",
    "SALDO_VIG_TO_MEAN_6M": "Saldo actual / promedio 6 m",
    "AVG_CARD_PER_ENTITY": "Uso de tarjeta por entidad (S/)",
    "CMAC_TREND": "Tendencia de deuda en cajas municipales",
    "CONSUMO3M_ENTITY_RATIO": "Entidades de consumo / entidades totales",
    "CONSUMO_SHARE_RCC": "Peso del consumo en su deuda",
    "TASA_MAX_ENT": "Tasa más alta que tuvo en el banco (%)",
    "NROENT_TOT_RCC": "Entidades con deuda en el sistema",
    "RCC_GROWTH_AMOUNT": "Aumento de su deuda total (S/)",
    "AVANCE_MONTO_MAX": "Avance de pago de su crédito (%)",
    "AVG_DEBT_PER_ENTITY": "Deuda promedio por entidad (S/)",
    "EDAD": "Edad",
    "SOW_DISCREPANCY": "Diferencia en % de deuda en el banco",
    "CONSUMO_3M_TO_INCOME": "Deuda de consumo / ingreso",
    "SALDO_VIG_TO_MEAN_12M": "Saldo actual / promedio 12 m",
    "MONTO_DESEMBOLSADO_ENT": "Monto que le desembolsó el banco (S/)",
    "ELAPSED_TERM_FRAC": "Parte del plazo ya pagada",
    "PLAZO_MESES_MIN_ORI": "Plazo original más corto (meses)",
    "NROENT_USO_TARJ_RCC": "Entidades donde usa tarjeta",
    "MEAN_6M_TO_12M": "Saldo promedio 6 m / 12 m",
    "IMPLIED_DISB_COUNT_TOTAL": "Desembolsos estimados en total",
    "TICKET_TO_INCOME": "Monto de crédito / ingreso",
    "PAID_DOWN_AMOUNT_EST": "Monto ya pagado estimado (S/)",
    "SALDO_COEF_VAR_ENT_ULT24M": "Variación de su saldo (24 m)",
    "RATIO_SALDO_VIG_TO_RCC": "Deuda con el banco / deuda total",
    "SALDO_STDDEV_ENT_ULT6M": "Variación de su saldo (6 m, S/)",
    "EXT_SALDO_RCC_POS": "Tiene deuda fuera del banco",
    "SALDO_COEF_VAR_ENT_ULT6M": "Variación de su saldo (6 m)",
    "CV_DIFF_6M_12M": "Cambio en la variación del saldo",
    "SALDO_CMAC_ENTRE_SALDOTOT_3M": "Peso de cajas municipales (3 m)",
    "PLAZO_PROM_MESES_ENT": "Plazo promedio de sus créditos (m)",
    "TASA_SPREAD_ENT": "Diferencia entre su tasa máx. y mín.",
    "SALDO_STDDEV_ENT_ULT12M": "Variación de su saldo (12 m, S/)",
    "CARD_SHARE_OF_CONSUMO": "Peso de la tarjeta en su consumo",
    "TOTAL_TERM_EST": "Plazo total estimado (meses)",
    "NRO_MESES_ACTIVO_ENT_ULT60M": "Meses activo con el banco (5 años)",
    "CARD_TO_INCOME": "Uso de tarjeta / ingreso",
    "PAYMENT_TO_INCOME": "Cuota estimada / ingreso",
    "MESES_VIG_CREORI_MIN": "Antigüedad de su crédito más reciente (m)",
    "NRO_DESEMBOLSOS_ENT_ULT60M": "Desembolsos con el banco (5 años)",
    "SALDO_TO_TICKET": "Saldo / monto promedio de crédito",
    "SALDO_VIGENTE": "Saldo vigente con el banco (S/)",
    "REMAINING_TERM_RATIO": "Parte del plazo que le falta",
    "PROM_INC_RCC_ULT60M": "Deuda promedio últimos 5 años (S/)",
    "SALDO_ACCEL_6M": "Aceleración de su saldo (6 m)",
    "GENERO": "Género",
    "CV_RATIO_6M_24M": "Variación del saldo 6 m / 24 m",
    "IMPLIED_MEAN_SALDO_6M": "Saldo promedio estimado (6 m, S/)",
    "TIPO_VIVIENDA": "Tipo de vivienda",
    "NIVEL_EDUCATIVO": "Nivel educativo",
    "SALDO_CMAC_ENTRE_SALDOTOT": "Peso de cajas municipales en su deuda",
    "SALDO_COEF_VAR_ENT_ULTTOTAL": "Variación de su saldo (histórica)",
    "AVANCE_DIFF": "Diferencia de avance de pago",
    "IMPLIED_ENT_SALDO_SOW": "Deuda con el banco estimada (S/)",
    "EXT_DEBT_PER_OTHER_ENT": "Deuda por cada otra entidad (S/)",
    "PEOR_CALIF_ORD": "Peor calificación SBS (12 m)",
    "PEOR_CALIFICACION_RCC_ULT12M": "Peor calificación SBS (12 m)",
    "SALDO_VIG_TO_MEAN_24M": "Saldo actual / promedio 24 m",
    "SALDO_CONSUMO_PROM_RCC_ULT3M": "Deuda de consumo promedio (3 m, S/)",
    "DTI_EXT": "Deuda en otros bancos / ingreso",
    "PLAZO_MIN_ORI_MESES": "Plazo original mínimo (meses)",
    "EXT_SALDO_RCC": "Deuda fuera del banco (S/)",
    "ANTIGUEDAD_PRIMER_DESEM_ENT": "Antigüedad de su primer crédito en el banco",
    "SALDO_PER_CREDIT_ENT": "Saldo por crédito con el banco (S/)",
    "STDDEV_RATIO_6M_24M": "Variación del saldo 6 m / 24 m (S/)",
    "NON_CARD_CONSUMO_3M": "Deuda de consumo sin tarjeta (3 m)",
    "DTI_RCC": "Deuda total / ingreso",
    "NRO_CREDITOS_ACTUAL_ENT": "Créditos vigentes con el banco",
    "TENURE_SPAN_ENT": "Tiempo de relación con el banco",
    "IMPLIED_MEAN_SALDO_24M": "Saldo promedio estimado (24 m, S/)",
    "ACTIVE_DENSITY_60M": "Meses activos con el banco / 60",
    "NRO_PRODUCTOS_ENT_ULTTOTAL": "Productos con el banco (histórico)",
    "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL": "Monto promedio de sus créditos (S/)",
    "NRO_CUO_PAG_MIN": "Cuotas pagadas (mínimo)",
    "AVANCE_CUO_TOT": "Avance en cuotas (%)",
    "MONTH_IDX": "Mes",
    "LAG1_TARGET": "Tomó crédito el mes anterior",
    "HAS_LAG1": "Tiene historial del mes anterior",
}


def label(f: str) -> str:
    if f in LABELS:
        return LABELS[f]
    for pre, txt in (("LAG1_", "Mes anterior: "), ("LAG2_", "Hace 2 meses: "), ("DELTA_", "Cambio en: "), ("SEEN", "Visto antes")):
        if f.startswith(pre):
            base = f[len(pre):]
            return txt + LABELS.get(base, base.replace("_", " ").lower())
    return f.replace("_", " ").capitalize()


def valor(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "sin dato"
    if isinstance(v, (int, float, np.integer, np.floating)):
        v = float(v)
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        if v.is_integer():
            return f"{v:.0f}"
        return f"{v:,.2f}"
    return str(v)


def main() -> None:
    print("1. Cargando datos...", flush=True)
    tr, te = load_frames()
    y_rel, w_rel = relabel_july(tr)

    print("2. Entrenando el explicador (mismas variables, julio corregido, mayo-agosto) ~2-3 min...", flush=True)
    idx = np.flatnonzero(np.isin(tr[DATE_COL].values, list(MAY_AUG)) & (w_rel > 0))
    expl = lgb.train({**LGB_BIG, "random_state": 42}, lgb.Dataset(tr.iloc[idx][FEATS], y_rel[idx]), num_boost_round=1280)

    print("3. SHAP por cliente...", flush=True)
    X = te[FEATS]
    contrib = expl.predict(X, pred_contrib=True)[:, :-1]          # última columna = sesgo
    top = np.argsort(-np.abs(contrib), axis=1)[:, :N_TOP]
    Xv = X.to_numpy(dtype=object)
    filas = np.arange(len(te))
    out = {ID_COL: te[ID_COL].values}
    for k in range(N_TOP):
        j = top[:, k]
        out[f"F{k + 1}"] = [label(FEATS[t]) for t in j]
        out[f"V{k + 1}"] = [valor(v) for v in Xv[filas, j]]
        out[f"C{k + 1}"] = np.round(contrib[filas, j], 4)
    pd.DataFrame(out).to_csv(OUT / "shap_septiembre.csv", index=False)
    print(f"Listo: {OUT / 'shap_septiembre.csv'}  ({len(te):,} clientes × {N_TOP} factores)")
    sin = sorted({FEATS[t] for t in np.unique(top) if FEATS[t] not in LABELS})
    if sin:
        print("Variables sin nombre bonito (se muestran con nombre automático):", ", ".join(sin[:30]))


if __name__ == "__main__":
    main()
