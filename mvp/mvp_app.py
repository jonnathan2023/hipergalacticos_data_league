"""Reporte Gerencial con Scoring en Vivo - Data League 2026 (Reto 1).

Ejecutar:
    streamlit run mvp/mvp_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Reporte Gerencial | CreditPropensity AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parents[1]
MVP_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import CAT_COLS, DATE_COL, ID_COL, NA_VALUES, clean_base_features
from src.model_lgbm import SELECTED_FEATURES, build_lgbm_features

DATA_PATH = ROOT_DIR / "data" / "prueba.csv"
PRED_PATH = MVP_DIR / "sub_ranking_lagy.csv"
FALLBACK_PRED_PATH = ROOT_DIR / "submissions" / "submission.csv"
MODEL_PATH = MVP_DIR / "lgbm_prod.txt"
DEMO_CSV_PATH = MVP_DIR / "ejemplo_corte_mensual.csv"


@st.cache_resource(show_spinner=False)
def load_prod_booster() -> lgb.Booster:
    return lgb.Booster(model_file=str(MODEL_PATH))


def enrich_portfolio(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    num_cols = [
        "NROENT_DIR_CONSUMO_RCC_3M", "MTOUSO_TARJETA_RCC", "SOW_ENT",
        "SALCAP_TOT_RCC", "TASA_MAXIMA_ACTUAL_ENT", "INGRESO", "PEOR_ATRASO_RCC",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["PEOR_CALIFICACION_RCC_ULT12M"] = (
        df["PEOR_CALIFICACION_RCC_ULT12M"].fillna("0.NORMAL").astype(str).str.strip()
    )
    df["RIESGO_APTO"] = (
        (df["PEOR_ATRASO_RCC"].fillna(0) == 0)
        & (df["PEOR_CALIFICACION_RCC_ULT12M"].isin(["0.NORMAL", "8.SIN CALIFICACION"]))
    )

    apto = df["RIESGO_APTO"].values
    sow = df["SOW_ENT"].fillna(100.0).values
    salcap = df["SALCAP_TOT_RCC"].fillna(0.0).values
    tarj = df["MTOUSO_TARJETA_RCC"].fillna(0.0).values
    df["SEGMENTO_OFERTA"] = np.where(
        ~apto,
        "Bloqueado por Riesgo",
        np.where(
            (sow < 60.0) & (salcap > 5000.0),
            "Compra de Deuda",
            np.where(
                tarj >= 2000.0,
                "Consolidación de Tarjeta",
                "Consumo Pre-aprobado",
            ),
        ),
    )

    df["PRIORIDAD"] = pd.cut(
        df["PROBABILIDAD"],
        bins=[-0.01, 0.18, 0.35, 1.01],
        labels=["Baja", "Media", "Alta"],
    ).astype(str)

    df = df.sort_values("PROBABILIDAD", ascending=False).reset_index(drop=True)
    df["RANK"] = np.arange(1, len(df) + 1)

    medians = {
        "NROENT_DIR_CONSUMO_RCC_3M": float(df["NROENT_DIR_CONSUMO_RCC_3M"].median()),
        "TASA_MAXIMA_ACTUAL_ENT": float(df["TASA_MAXIMA_ACTUAL_ENT"].median()),
    }
    return df, medians


@st.cache_data(show_spinner="Cargando cartera de septiembre...")
def load_default_portfolio() -> tuple[pd.DataFrame, dict[str, float]]:
    df = pd.read_csv(DATA_PATH, na_values=NA_VALUES, keep_default_na=True)
    pred_file = PRED_PATH if PRED_PATH.exists() else FALLBACK_PRED_PATH
    preds = pd.read_csv(pred_file)
    df = df.merge(preds, on="ID_REGISTRO", how="left")
    return enrich_portfolio(df)


def score_new_csv(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Preprocess and score a brand-new monthly CSV live using lgbm_prod.txt."""
    df_clean_in = raw_df.drop(columns=["TARGET"], errors="ignore").copy()
    num_cols = [c for c in df_clean_in.columns if c not in CAT_COLS and c not in (ID_COL, DATE_COL)]
    for c in [ID_COL, DATE_COL] + CAT_COLS:
        if c in df_clean_in.columns:
            mask = df_clean_in[c].notna()
            if mask.any():
                df_clean_in.loc[mask, c] = df_clean_in.loc[mask, c].astype(str).str.strip()
    for c in num_cols:
        df_clean_in[c] = pd.to_numeric(df_clean_in[c], errors="coerce").astype(np.float64)

    # Use clean_base_features with a tiny 2-row dummy train frame (all rules are stateless/fixed)
    dummy_tr = df_clean_in.head(2).copy()
    dummy_tr["TARGET"] = np.int8(0)
    _, te_clean = clean_base_features(dummy_tr, df_clean_in, cat_mode="category")
    _, te_fe = build_lgbm_features(dummy_tr.assign(TARGET=np.int8(0)), te_clean)

    # Align categorical dtypes to exact training categories stored in booster
    booster = load_prod_booster()
    X_pred = te_fe[SELECTED_FEATURES].copy()
    for c, cats in zip(["ESTADO_CIVIL", "GENERO", "TIPO_VIVIENDA"], booster.pandas_categorical):
        X_pred[c] = pd.Categorical(X_pred[c].astype(str), categories=cats)
    preds = booster.predict(X_pred)

    scored_df = raw_df.copy()
    scored_df["PROBABILIDAD"] = np.clip(preds, 1e-6, 1.0 - 1e-6)
    return enrich_portfolio(scored_df)


def explain_client(row: pd.Series, medians: dict[str, float]) -> list[str]:
    reasons = []
    nro_c = row["NROENT_DIR_CONSUMO_RCC_3M"]
    if pd.notna(nro_c) and nro_c >= 2:
        reasons.append(f"Busca crédito activamente: registra consumo en **{int(nro_c)} entidades** recientes.")
    sow = row["SOW_ENT"]
    if pd.notna(sow) and sow < 65:
        reasons.append(f"Oportunidad de crecimiento: solo **{sow:.0f}%** de su deuda está con nosotros.")
    tarj = row["MTOUSO_TARJETA_RCC"]
    if pd.notna(tarj) and tarj >= 1500:
        reasons.append(f"Alto uso de tarjetas (**S/ {tarj:,.0f}**), necesita liquidez o cuotas fijas.")
    tasa = row["TASA_MAXIMA_ACTUAL_ENT"]
    if pd.notna(tasa) and tasa > medians["TASA_MAXIMA_ACTUAL_ENT"]:
        reasons.append(f"Tasa actual alta (**{tasa:.1f}%**), receptivo a una mejor oferta.")
    if not row["RIESGO_APTO"]:
        reasons.append(f"⛔ **Bloqueado:** presenta atraso de {int(row['PEOR_ATRASO_RCC'] or 0)} días o calificación `{row['PEOR_CALIFICACION_RCC_ULT12M']}`.")
    return reasons[:3] or ["Perfil crediticio estable dentro del promedio de cartera."]


# --- Sidebar: Alimentar con Data Nueva + Parámetros ---
st.sidebar.header("📤 Alimentar con Data Nueva")
uploaded_file = st.sidebar.file_uploader("Sube un nuevo corte mensual (.csv)", type=["csv"])
use_demo_live = st.sidebar.checkbox("Probar scoring en vivo (corte demo 1,000 clientes)", value=False)

if uploaded_file is not None:
    raw_new = pd.read_csv(uploaded_file, na_values=NA_VALUES, keep_default_na=True)
    with st.spinner("Ejecutando limpieza y modelo LightGBM en vivo..."):
        df, medians = score_new_csv(raw_new)
    source_badge = f"🟢 **Scoring en vivo ejecutado** sobre `{uploaded_file.name}` (**{len(df):,}** clientes procesados)"
elif use_demo_live and DEMO_CSV_PATH.exists():
    raw_new = pd.read_csv(DEMO_CSV_PATH, na_values=NA_VALUES, keep_default_na=True)
    with st.spinner("Ejecutando limpieza y modelo LightGBM en vivo..."):
        df, medians = score_new_csv(raw_new)
    source_badge = f"🟢 **Scoring en vivo ejecutado** sobre `ejemplo_corte_mensual.csv` (**{len(df):,}** clientes procesados)"
else:
    df, medians = load_default_portfolio()
    source_badge = "🔵 **Corte base cargado:** Septiembre 2025 (**68,248** clientes · Private ROC-AUC **0.730990**)"

st.sidebar.divider()
st.sidebar.header("⚙️ Simulador de Campaña")
pct_contact = st.sidebar.slider("Capacidad de llamadas (% del padrón)", 5, 50, 20, 5)
apply_risk = st.sidebar.checkbox("Excluir clientes con atraso SBS", value=True)
call_cost = st.sidebar.number_input("Costo por llamada (S/)", 1.0, 25.0, 4.5, 0.5)
margin_loan = st.sidebar.number_input("Margen neto por crédito (S/)", 100.0, 2000.0, 420.0, 20.0)

# --- Cálculo ejecutivo ---
pool = df[df["RIESGO_APTO"]] if apply_risk else df
n_target = max(1, int(len(df) * (pct_contact / 100.0)))
selected = pool.head(n_target)

base_rate = 0.1936
raw_sum = df["PROBABILIDAD"].sum()
scale_factor = (len(df) * base_rate) / raw_sum if raw_sum > 0 else 1.0
contact_rate = 0.55

exp_model = float(selected["PROBABILIDAD"].sum() * scale_factor * contact_rate)
exp_rand = float(len(selected) * base_rate * contact_rate)
lift = exp_model / max(exp_rand, 1e-6)
profit_model = exp_model * margin_loan - len(selected) * call_cost
saved_calls = max(0, len(df) - len(selected)) * call_cost

# --- Portada Gerencial ---
st.title("🏦 Reporte Gerencial: Campaña de Créditos de Consumo")
st.markdown(source_badge)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clientes a Contactar", f"{len(selected):,}", f"Top {pct_contact}% prioritario")
k2.metric("Créditos Esperados", f"{exp_model:,.0f}", f"{lift:.2f}x más efectivo que al azar")
k3.metric("Ahorro en Llamadas", f"S/ {saved_calls:,.0f}", f"{max(0, len(df)-len(selected)):,} llamadas evitadas")
k4.metric("Utilidad Neta Estimada", f"S/ {profit_model:,.0f}", f"+S/ {(exp_model - exp_rand)*margin_loan:,.0f} extra vs azar")

st.divider()

tab1, tab2 = st.tabs(["📊 Resumen Gerencial & Lista", "🧑‍💼 Copiloto del Asesor"])

# === PESTAÑA 1: REPORTE GERENCIAL ===
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fracs = np.linspace(0.05, 1.0, 20)
        p_sorted = np.sort(df["PROBABILIDAD"].values)[::-1] * scale_factor
        tot_p = p_sorted.sum()
        gains_model = [float(p_sorted[: max(1, int(len(p_sorted) * f))].sum() / tot_p * 100.0) for f in fracs]
        cur_gain = float(p_sorted[:n_target].sum() / tot_p * 100.0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fracs * 100, y=gains_model, mode="lines", name="Modelo IA", line=dict(color="#1d4ed8", width=3)))
        fig.add_trace(go.Scatter(x=fracs * 100, y=fracs * 100, mode="lines", name="Al azar", line=dict(color="#94a3b8", dash="dash")))
        fig.add_vline(x=pct_contact, line_dash="dot", line_color="#16a34a", annotation_text=f"Top {pct_contact}% → {cur_gain:.0f}% créditos")
        fig.update_layout(
            title="¿Cuánta demanda capturamos según las llamadas?",
            xaxis_title="% de Clientes Contactados",
            yaxis_title="% de Créditos Capturados",
            height=340,
            margin=dict(t=45, b=20, l=20, r=20),
            legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
        )
        st.plotly_chart(fig, width="stretch")

    with c2:
        seg_df = selected["SEGMENTO_OFERTA"].value_counts().reset_index()
        seg_df.columns = ["Oferta Recomendada", "Clientes"]
        fig_seg = px.bar(
            seg_df,
            x="Clientes",
            y="Oferta Recomendada",
            orientation="h",
            text="Clientes",
            color="Oferta Recomendada",
            title=f"¿Qué ofrecer al Top {pct_contact}% seleccionado?",
        )
        fig_seg.update_layout(height=340, showlegend=False, margin=dict(t=45, b=20, l=20, r=20), yaxis_title="")
        st.plotly_chart(fig_seg, width="stretch")

    col_d1, col_d2 = st.columns([2, 1])
    with col_d1:
        st.success(
            f"**Conclusión ejecutiva:** Contactando solo al **Top {pct_contact}%** ({len(selected):,} clientes), "
            f"capturamos **{cur_gain:.1f}%** de la demanda esperada y ahorramos **S/ {saved_calls:,.0f}** en costos de contacto."
        )
    with col_d2:
        export_df = selected[["ID_REGISTRO", "PROBABILIDAD", "PRIORIDAD", "SEGMENTO_OFERTA"]].copy()
        st.download_button(
            label=f"⬇️ Descargar Lista Call Center ({len(export_df):,} clientes)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"lista_callcenter_top{pct_contact}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )

# === PESTAÑA 2: COPILOTO DEL ASESOR ===
with tab2:
    c_left, c_right = st.columns([1, 2])
    with c_left:
        manual_id = st.text_input("Buscar cliente por ID_REGISTRO:", placeholder="Ej. DL1000226")
        if manual_id.strip() and manual_id.strip() in set(df["ID_REGISTRO"]):
            chosen_id = manual_id.strip()
        else:
            chosen_id = st.selectbox("O elige un cliente prioritario:", df["ID_REGISTRO"].head(30).tolist())

    row = df.loc[df["ID_REGISTRO"] == chosen_id].iloc[0]
    with c_right:
        a1, a2, a3 = st.columns(3)
        a1.metric("Probabilidad", f"{row['PROBABILIDAD']*100:.1f}%", f"Prioridad {row['PRIORIDAD']}")
        a2.metric("Producto Sugerido", row["SEGMENTO_OFERTA"])
        a3.metric("Filtro Riesgo", "✅ Apto" if row["RIESGO_APTO"] else "⛔ No contactar")

        st.markdown("**Motivos principales:**")
        for r in explain_client(row, medians):
            st.markdown(f"- {r}")

        if row["SEGMENTO_OFERTA"] == "Compra de Deuda":
            st.info("**Guion sugerido:** *\"Tenemos una oferta de compra de deuda con tasa preferencial y cuota única más baja.\"*")
        elif row["SEGMENTO_OFERTA"] == "Consolidación de Tarjeta":
            st.info("**Guion sugerido:** *\"Podemos pasar el saldo de sus tarjetas a un préstamo en cuotas fijas con menor tasa.\"*")
        elif row["SEGMENTO_OFERTA"] == "Bloqueado por Riesgo":
            st.error("**Regla automática:** No contactar hasta regularizar calificación o atraso SBS.")
        else:
            st.info("**Guion sugerido:** *\"Cuenta con un crédito de consumo pre-aprobado con desembolso en 24 horas.\"*")

with st.expander("🔬 Ver respaldo técnico y escalabilidad (para preguntas del jurado)"):
    st.markdown("""
    - **Scoring en vivo:** Al subir un nuevo CSV mensual en la barra lateral, la app ejecuta en tiempo real la limpieza anti-fugas (`src/data_prep.py` + `src/model_lgbm.py`) e infiere con el modelo `LightGBM` entrenado (`mvp/lgbm_prod.txt`).
    - **Modelo validado:** Ensamble sin fuga de datos (`LightGBM + XGBoost + CatBoost + RankXENDCG`), validado temporalmente **Out-of-Time** logrando **`0.730990` ROC-AUC** en el Private Leaderboard de Kaggle.
    """)
