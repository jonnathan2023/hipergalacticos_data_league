"""Radar de Crédito — MVP · Los hipergaláticos · Data League 2026, Reto 1

"Le decimos al banco a quién llamar este mes y cuántos créditos va a ganar."

Requiere haber corrido antes:  python src/preparar_mvp.py
Correr la app (desde la carpeta replica_ranking):
    streamlit run src/app.py
Guion con IA (opcional): definir la variable de entorno ANTHROPIC_API_KEY antes de correr.
Sin clave, usa una plantilla automática (la demo nunca se cae).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# Si lo corren con el botón ▶ (python app.py), se relanza solo con "streamlit run" y tema oscuro
TEMA = ["--theme.base", "dark", "--theme.primaryColor", "#7C5CFF", "--theme.backgroundColor", "#0E1117",
        "--theme.secondaryBackgroundColor", "#161B26", "--theme.textColor", "#E8ECF3"]
if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *TEMA],
                       cwd=str(Path(__file__).resolve().parents[1]))
        sys.exit(0)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "resultados_mvp"

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel_leads import banda_kpis, panel_asignacion  # noqa: E402
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")

st.set_page_config(page_title="Radar de Crédito", page_icon="📡", layout="wide")


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
@st.cache_data
def load():
    sc = pd.read_csv(DATA / "scores_septiembre.csv")
    bt = pd.read_csv(DATA / "backtest_agosto.csv")
    res = json.loads((DATA / "resumen_mvp.json").read_text(encoding="utf-8"))
    return sc, bt, res


@st.cache_data
def ticket_mediano() -> float:
    """Monto típico desembolsado por la entidad a los clientes de la cartera (columna de los datos originales)."""
    col = "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"
    try:
        x = pd.to_numeric(pd.read_csv(ROOT / "data" / "prueba.csv", usecols=[col])[col], errors="coerce")
        x = x[x > 0]
        return float(x.median()) if len(x) else 3000.0
    except Exception:
        return 3000.0  # respaldo si no encuentra el archivo


@st.cache_data
def capture_curves(bt: pd.DataFrame) -> pd.DataFrame:
    """% de créditos capturados en agosto al llamar al k % de la cartera (modelo, regla simple, azar)."""
    n, pos = len(bt), bt["y"].sum()
    k = np.arange(1, n + 1) / n
    cap_m = np.cumsum(bt.sort_values("score_modelo", ascending=False)["y"].values) / pos
    cap_r = np.cumsum(bt.sort_values("score_regla", ascending=False)["y"].values) / pos
    step = max(1, n // 500)
    return pd.DataFrame({"pct_llamado": k, "modelo": cap_m, "regla": cap_r, "azar": k}).iloc[::step]


def capture_at(curves: pd.DataFrame, frac: float) -> dict:
    row = curves.iloc[(curves["pct_llamado"] - frac).abs().argmin()]
    return {"modelo": row["modelo"], "regla": row["regla"], "azar": frac}


def guion_plantilla(r: pd.Series) -> str:
    momento = ("Acaba de tomar un crédito: es buen momento para ofrecerle uno complementario o una mejor tasa."
               if r["PIDIO_CREDITO_SEP"] == 1 or r["PIDIO_CREDITO_AGO"] == 1
               else "No ha tomado créditos recientemente: ofrecerle una línea preaprobada.")
    fuga = ("El banco tiene poca parte de su deuda: priorizar antes de que tome el crédito en otra entidad."
            if pd.notna(r["SOW_ENT"]) and r["SOW_ENT"] < 50 else "Es un cliente con buena parte de su deuda en el banco.")
    return (f"**Objetivo de la llamada:** ofrecer un crédito de consumo.\n\n"
            f"**Contexto:** probabilidad estimada {r['PROB_CAL']:.0%} ({r['PRIORIDAD']}).\n\n"
            f"- {momento}\n- {fuga}\n\n"
            f"**Por qué lo llamamos:** {r['RAZON_1']}; {r['RAZON_2']}; {r['RAZON_3']}.")


def guion_ia(r: pd.Series) -> str:
    """Guion con IA generativa; si no hay clave o falla, usa la plantilla."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return guion_plantilla(r) + "\n\n_(plantilla automática: sin clave de IA configurada)_"
    try:
        import anthropic
        prompt = (
            "Eres un asistente para asesores comerciales de un banco peruano. Escribe un guion breve (máx. 120 palabras), "
            "cordial y en español, para ofrecer un crédito de consumo. No inventes datos ni prometas tasas.\n"
            f"Probabilidad estimada: {r['PROB_CAL']:.0%}. Prioridad: {r['PRIORIDAD']}.\n"
            f"Tomó crédito recientemente: {'sí' if (r['PIDIO_CREDITO_SEP'] == 1 or r['PIDIO_CREDITO_AGO'] == 1) else 'no'}.\n"
            f"Participación del banco en su deuda: {r['SOW_ENT']}%.\n"
            f"Razones del modelo: {r['RAZON_1']}; {r['RAZON_2']}; {r['RAZON_3']}."
        )
        msg = anthropic.Anthropic(api_key=key).messages.create(
            model=LLM_MODEL, max_tokens=400, messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text + "\n\n_(generado con IA; revisar antes de usar)_"
    except Exception as e:  # la demo nunca se cae
        return guion_plantilla(r) + f"\n\n_(plantilla automática: la IA no respondió — {type(e).__name__})_"


# ---------------------------------------------------------------------------
# Estilo (tarjetas oscuras tipo panel)
# ---------------------------------------------------------------------------
PALETA = ["#E4572E", "#3D8C95", "#F0A202", "#76B041", "#8E7DBE", "#E07BA1", "#4C9BE8", "#C9A227"]
st.markdown("""
<style>
.card {background:#1E232B; border:1px solid #2C333D; border-radius:14px; padding:14px 16px; margin-bottom:12px;}
.card h4 {margin:0 0 10px 0; font-size:1.05rem;}
.asesor {display:flex; align-items:center; justify-content:space-between; background:#262C35;
         border-radius:10px; padding:8px 10px; margin-bottom:7px;}
.asesor .left {display:flex; align-items:center; gap:10px;}
.avatar {width:34px; height:34px; border-radius:50%; display:flex; align-items:center; justify-content:center;
         font-weight:700; color:white; font-size:0.85rem;}
.badge {background:#39414D; border-radius:6px; padding:2px 8px; font-weight:700; font-size:0.85rem;}
.sub {color:#9AA4B2; font-size:0.78rem;}
.flow {display:flex; flex-direction:column; align-items:center; gap:4px;}
.step {border-radius:10px; padding:9px 14px; font-weight:700; text-align:center; width:90%; color:white; font-size:0.9rem;}
.arrow {color:#9AA4B2; font-size:1.1rem; line-height:1;}
</style>
""", unsafe_allow_html=True)


def card(title: str, html: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4>{html}</div>', unsafe_allow_html=True)


def dark(fig: go.Figure, h: int = 300) -> go.Figure:
    fig.update_layout(height=h, margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E6E6E6"))
    return fig


@st.cache_data
def zonas_ejemplo(ids: tuple, nombres: tuple) -> np.ndarray:
    """Zonas FICTICIAS para la demo (los datos no traen ubicación). Asignación fija por ID."""
    rng = np.random.default_rng(7)
    pesos = rng.dirichlet(np.ones(len(nombres)) * 4)
    return rng.choice(np.array(nombres), size=len(ids), p=pesos)


def repartir_serpiente(n_filas: int, asesores: list[str]) -> list[str]:
    """1..N, N..1, 1..N…: a cada asesor le toca una mezcla parecida de clientes buenos y regulares."""
    n = len(asesores)
    i = np.arange(n_filas)
    b, p = i // n, i % n
    return [asesores[q if bb % 2 == 0 else n - 1 - q] for bb, q in zip(b, p)]


def excel_bytes(asig: pd.DataFrame, resumen: pd.DataFrame) -> bytes | None:
    try:
        import io
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            resumen.to_excel(xw, sheet_name="Resumen", index=False)
            asig.to_excel(xw, sheet_name="Todos", index=False)
            usados = set()
            for a, g in asig.groupby("ASESOR"):
                nombre = "".join(ch for ch in str(a) if ch not in '[]:*?/\\')[:31] or "Hoja"
                while nombre in usados or nombre in ("Resumen", "Todos"):
                    nombre = (nombre[:28] + "_" + str(len(usados)))[:31]
                usados.add(nombre)
                g.to_excel(xw, sheet_name=nombre, index=False)
        return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
if not (DATA / "scores_septiembre.csv").exists():
    st.error("Falta correr primero:  python src/preparar_mvp.py")
    st.stop()

sc, bt, res = load()
curves = capture_curves(bt)
total_esperado = sc["PROB_CAL"].sum()

st.title("📡 Radar de Crédito")
st.caption("A quién llamar este mes, cuántos créditos esperar y cómo repartir la campaña · cartera de septiembre → campaña de octubre")

# ----- Controles
with st.sidebar:
    st.header("Plan de campaña")
    n_calls = st.slider("¿Cuántas llamadas puede hacer el equipo?", 500, 30000, 6000, step=500)
    orden = st.radio("Ordenar por", ["Probabilidad de tomar crédito", "Oportunidad de captura (poca deuda en el banco)"])
    st.divider()
    st.subheader("Equipo")
    n_asesores = int(st.number_input("Colocadores", 1, 200, 8, step=1))
    llam_dia = st.number_input("Llamadas por colocador al día", 10, 300, 60, step=5)
    minutos = st.number_input("Minutos por llamada", 1.0, 60.0, 6.0, step=1.0)
    st.divider()
    st.subheader("Supuestos económicos")
    costo = st.number_input("Costo por llamada (S/)", 0.0, 100.0, 1.5, step=0.5,
                            help="Asesor outbound ~S/ 1,200/mes + cargas ≈ S/ 1,800/mes, ~1,700 llamadas/mes → ~S/ 1 a 2 por llamada.")
    margen = st.slider("Margen neto sobre el monto desembolsado", 0.01, 0.30, 0.08, step=0.01, format="%.2f",
                       help="Qué parte del monto prestado queda como ganancia para el banco (después de fondeo, riesgo y costos).")
    ticket = ticket_mediano()
    ganancia = ticket * margen
    st.caption(f"Ticket mediano de la cartera (datos): **S/ {ticket:,.0f}**  \n"
               f"Ganancia por crédito = S/ {ticket:,.0f} × {margen:.0%} = **S/ {ganancia:,.0f}**")
    st.caption("Supuestos editables: el banco los reemplaza por los suyos.")

frac = n_calls / len(sc)
cap = capture_at(curves, frac)
cred = {k: v * total_esperado for k, v in cap.items()}
hit = {k: v / n_calls for k, v in cred.items()}

col_orden = "PROB_CAL" if orden.startswith("Probabilidad") else "OPORTUNIDAD_CAPTURA"
lista = sc.sort_values(col_orden, ascending=False).head(n_calls).reset_index(drop=True)
SEMAFORO = {"1. Llamar hoy": "🟢 Llamar hoy", "2. Esta semana": "🟡 Esta semana", "3. No priorizar": "⚪ No priorizar"}
lista["SEMAFORO"] = lista["PRIORIDAD"].map(SEMAFORO).fillna(lista["PRIORIDAD"])

tab1, tab2, tab3 = st.tabs(["📊 Plan de campaña", "🧭 Asignación de leads", "👤 Ficha del cliente"])

# =========================================================================== TAB 1
with tab1:
    st.subheader(f"Con {n_calls:,} llamadas ({frac:.0%} de la cartera)")
    roi = cred["modelo"] * ganancia - n_calls * costo
    extra = (cred["modelo"] - cred["azar"]) * ganancia
    llamadas_azar = cred["modelo"] / hit["azar"]
    ahorro_llam = max(llamadas_azar - n_calls, 0)
    capacidad_dia = n_asesores * llam_dia
    dias_modelo, dias_azar = n_calls / capacidad_dia, llamadas_azar / capacidad_dia
    html_k, alto_k = banda_kpis([
        ("Créditos esperados (modelo)", cred["modelo"], 0, "", "", f"con {n_calls:,} llamadas"),
        ("Regla simple", cred["regla"], 0, "", "", f"{cred['modelo'] - cred['regla']:+,.0f} créditos con el modelo"),
        ("Llamando al azar", cred["azar"], 0, "", "", f"{cred['modelo'] - cred['azar']:+,.0f} créditos con el modelo"),
        ("Ganancia neta estimada", roi, 0, "S/ ", "", f"S/ {extra:+,.0f} vs. llamar al azar"),
        ("Acierto por llamada", 100 * hit["modelo"], 0, "", " %", f"1 de cada {1 / hit['modelo']:.1f} llamadas"),
        ("Acierto al azar", 100 * hit["azar"], 0, "", " %", f"1 de cada {1 / hit['azar']:.1f} llamadas"),
        ("Veces mejor que el azar", hit["modelo"] / hit["azar"], 1, "", "×", "mismo equipo, mejor lista"),
        ("Días de campaña", dias_modelo, 1, "", " d", f"al azar: {dias_azar:,.1f} días"),
        ("Llamadas que se evitan", ahorro_llam, 0, "", "", f"al azar harían falta {llamadas_azar:,.0f}"),
        ("Horas de asesor ahorradas", ahorro_llam * minutos / 60, 0, "", " h", f"≈ {ahorro_llam * minutos / 60 / 8:,.0f} jornadas de 8 h"),
        ("Costo de llamadas ahorrado", ahorro_llam * costo, 0, "S/ ", "", f"a S/ {costo:.2f} por llamada"),
        ("Capacidad diaria", capacidad_dia, 0, "", "", f"{n_asesores} colocadores × {llam_dia} llamadas"),
    ])
    components.html(html_k, height=alto_k)

    st.subheader("¿Funciona? Prueba con agosto (datos reales, clientes no vistos)")
    fig = go.Figure()
    fig.add_scatter(x=curves["pct_llamado"], y=curves["modelo"], name=f"Modelo (AUC {res['auc_agosto_modelo']:.3f})",
                    line=dict(color="#2ECC71", width=3))
    fig.add_scatter(x=curves["pct_llamado"], y=curves["regla"], name=f"Regla simple (AUC {res['auc_agosto_regla']:.3f})",
                    line=dict(color="#F39C12", width=2))
    fig.add_scatter(x=curves["pct_llamado"], y=curves["azar"], name="Azar", line=dict(color="#95A5A6", dash="dash"))
    fig.add_vline(x=frac, line_dash="dot", line_color="#BBBBBB", annotation_text=f"{n_calls:,} llamadas",
                  annotation_position="top right")
    fig.update_layout(xaxis_title="% de clientes llamados", yaxis_title="% de créditos capturados",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    st.plotly_chart(dark(fig, 400), width="stretch", config={"displayModeBar": False})
    st.caption(f"En agosto, llamando al {frac:.0%} de la cartera, el modelo habría capturado el {cap['modelo']:.0%} "
               f"de los créditos; la regla simple, el {cap['regla']:.0%}; al azar, el {cap['azar']:.0%}.")

# =========================================================================== TAB 2
with tab2:
    st.subheader("Asignación de leads · vista del administrador")
    cfg1, cfg2, cfg3 = st.columns([1.2, 1.2, 1])
    with cfg1:
        nombres_txt = st.text_area("Colocadores (uno por línea)",
                                   "\n".join(f"Colocador {i + 1:02d}" for i in range(n_asesores)), height=150)
        asesores = [x.strip() for x in nombres_txt.splitlines() if x.strip()] or ["Colocador 01"]
    with cfg2:
        zonas_txt = st.text_input("Zonas / agencias (separadas por coma)", "Zona Norte, Zona Centro, Zona Sur")
        zonas = [z.strip() for z in zonas_txt.split(",") if z.strip()] or ["Única"]
        archivo = st.file_uploader("Archivo de zonas del CRM (CSV con ID_REGISTRO, ZONA)", type="csv")
        metodo = st.radio("Método de reparto", ["Equilibrado por prioridad", "Por zona → colocadores de esa zona"])
    with cfg3:
        dias_plan = st.number_input("Días de la campaña", 1, 60, 5)
        cupo = int(llam_dia * dias_plan)
        st.metric("Cupo por colocador", f"{cupo:,} llamadas")
        generar = st.button("🚀 Generar campaña comercial", type="primary", width="stretch")

    # zonas: archivo real del CRM o ejemplo ficticio
    asig = lista.copy()
    if archivo is not None:
        zmap = pd.read_csv(archivo)
        asig = asig.merge(zmap[["ID_REGISTRO", "ZONA"]], on="ID_REGISTRO", how="left")
        asig["ZONA"] = asig["ZONA"].fillna("Sin zona")
        fuente_zona = "archivo del CRM"
    else:
        asig["ZONA"] = zonas_ejemplo(tuple(asig["ID_REGISTRO"]), tuple(zonas))
        fuente_zona = "zonas de EJEMPLO (ficticias): los datos no traen ubicación; en producción vienen del CRM"

    # reparto respetando el cupo de cada colocador
    capacidad_total = cupo * len(asesores)
    asig["ASESOR"] = "Sin asignar"
    if metodo.startswith("Equilibrado"):
        k = min(len(asig), capacidad_total)
        asig.loc[: k - 1, "ASESOR"] = repartir_serpiente(k, asesores)
    else:
        zonas_presentes = list(dict.fromkeys(asig["ZONA"]))
        por_zona = {z: [a for j, a in enumerate(asesores) if zonas_presentes[j % len(zonas_presentes)] == z] for z in zonas_presentes}
        for z, idx in asig.groupby("ZONA").groups.items():
            eq = por_zona.get(z) or asesores
            idx = list(idx)[: cupo * len(eq)]
            asig.loc[idx, "ASESOR"] = repartir_serpiente(len(idx), eq)
    asignados = asig[asig["ASESOR"] != "Sin asignar"]
    sin_asignar = len(asig) - len(asignados)

    if generar:
        st.success(f"Campaña generada: {len(asignados):,} leads asignados a {len(asesores)} colocadores "
                   f"({sin_asignar:,} quedan sin asignar por cupo).")
    st.caption(f"Ubicación: {fuente_zona}.")

    resumen = (asignados.groupby("ASESOR").agg(leads=("ID_REGISTRO", "size"),
                                                creditos_esperados=("PROB_CAL", "sum"),
                                                llamar_hoy=("SEMAFORO", lambda s: int((s == "🟢 Llamar hoy").sum())),
                                                zona=("ZONA", lambda s: s.mode().iat[0] if len(s) else ""))
               .reindex(asesores).fillna({"leads": 0, "creditos_esperados": 0, "llamar_hoy": 0, "zona": ""})
               .reset_index().rename(columns={"index": "ASESOR"}))
    resumen["creditos_esperados"] = resumen["creditos_esperados"].round(1)

    # ---------- panel visual (estilo "Smart Lead Assignment")
    TIPOS = [("Recompra (crédito reciente)", "#40C057"), ("Cliente nuevo", "#4DABF7"), ("Primera oferta", "#F5B700")]
    tipo = np.where((asignados["PIDIO_CREDITO_SEP"] == 1) | (asignados["PIDIO_CREDITO_AGO"] == 1), TIPOS[0][0],
                    np.where(asignados["CLIENTE_NUEVO"] == 1, TIPOS[1][0], TIPOS[2][0]))
    cnt = (asignados.assign(TIPO=tipo).groupby(["ASESOR", "TIPO"]).size().unstack(fill_value=0)
           .reindex(index=asesores, columns=[t for t, _ in TIPOS], fill_value=0))
    equipo = [dict(nombre=a, zona=str(resumen.loc[resumen["ASESOR"] == a, "zona"].iat[0]) or "—",
                   seg=[int(cnt.loc[a, t]) for t, _ in TIPOS],
                   creditos=float(resumen.loc[resumen["ASESOR"] == a, "creditos_esperados"].iat[0]))
              for a in asesores]
    tz = asignados.groupby("ZONA").agg(leads=("ID_REGISTRO", "size"), creditos=("PROB_CAL", "sum")).reset_index()
    zonas_p = [dict(zona=z, leads=int(l), creditos=float(c)) for z, l, c in tz.itertuples(index=False)] \
        or [dict(zona="Sin zona", leads=0, creditos=0.0)]
    html_p, alto_p = panel_asignacion(
        equipo=equipo, zonas=zonas_p, cats=TIPOS, titulo_dona="Tipo de oportunidad",
        kpi=dict(cartera=len(sc), lista=len(asig), asignados=len(asignados), sin_asignar=sin_asignar,
                 creditos=float(asignados["PROB_CAL"].sum()), cupo=cupo, mes="Campaña de octubre",
                 ejemplo_zonas=archivo is None),
        ruteo=dict(criterio="probabilidad" if col_orden == "PROB_CAL" else "captura",
                   regla="equilibrado por prioridad" if metodo.startswith("Equilibrado") else "por zona",
                   n_asesores=len(asesores)))
    components.html(html_p, height=alto_p, scrolling=False)

    st.markdown("#### Detalle de la asignación")
    cols = ["ID_REGISTRO", "ASESOR", "ZONA", "SEMAFORO", "PROB_CAL", "PIDIO_CREDITO_SEP", "PIDIO_CREDITO_AGO", "RAZON_1"]
    st.dataframe(asignados[cols], width="stretch", height=280, hide_index=True,
                 column_config={"PROB_CAL": st.column_config.ProgressColumn("Probabilidad", format="percent", min_value=0, max_value=1)})
    d1, d2 = st.columns(2)
    xls = excel_bytes(asignados[cols], resumen)
    if xls:
        d1.download_button("⬇️ Descargar Excel (resumen + una hoja por colocador)", xls,
                           file_name="campana_octubre.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    else:
        d1.info("Para exportar a Excel instala openpyxl:  pip install openpyxl")
    d2.download_button("⬇️ Descargar CSV (todo)", asignados[cols].to_csv(index=False).encode("utf-8"),
                       file_name="campana_octubre.csv", mime="text/csv", width="stretch")

# =========================================================================== TAB 3
with tab3:
    st.subheader("Ficha del cliente · copiloto del colocador")
    cid = st.selectbox("Elegir cliente de la lista", lista["ID_REGISTRO"].head(500))
    r = lista.set_index("ID_REGISTRO").loc[cid]
    f1, f2, f3 = st.columns(3)
    f1.metric("Probabilidad", f"{r['PROB_CAL']:.0%}", r["SEMAFORO"], delta_color="off")
    f2.metric("Participación del banco en su deuda", f"{r['SOW_ENT']:.0f}%" if pd.notna(r["SOW_ENT"]) else "s/d")
    f3.metric("Confianza del modelo", "Menor (cliente nuevo)" if r["CLIENTE_NUEVO"] == 1 else "Normal")
    if r["PIDIO_CREDITO_SEP"] == 1 or r["PIDIO_CREDITO_AGO"] == 1:
        st.info("🕒 Tomó un crédito en los últimos 2 meses: quienes lo hacen tienen el doble de probabilidad de tomar otro.")
    st.markdown("**Por qué está en la lista:**")
    for k in ("RAZON_1", "RAZON_2", "RAZON_3"):
        st.markdown(f"- {r[k]}")
    if st.button("✍️ Generar guion de llamada"):
        st.markdown(guion_ia(r))

st.divider()
st.caption("Modelo: ensemble de boosting + julio corregido + ranking + historial de crédito. Validación con clientes no "
           f"vistos (AUC agosto {res['auc_agosto_modelo']:.3f}; Kaggle público {res['public_kaggle']}). "
           "Probabilidades calibradas con lo observado en agosto. Uso de IA declarado: guion de llamada.")
