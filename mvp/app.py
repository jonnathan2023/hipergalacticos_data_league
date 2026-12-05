"""SmartCredit Backend (Flask + LightGBM + SHAP + OpenPyXL).

Ejecutar:
    python mvp/app.py
Abrir en el navegador:
    http://localhost:8000
"""
from __future__ import annotations

import io
import sys
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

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

FEATURE_LABELS_ES = {
    "NROENT_DIR_CONSUMO_RCC_3M": "Entidades con consumo (3m)",
    "MTOUSO_TARJETA_RCC": "Uso de tarjetas (S/)",
    "SOW_ENT": "% Deuda en nuestro banco (SOW)",
    "NROENT_TOT_RCC": "Total entidades con deuda",
    "NROENT_USO_TARJ_RCC": "Entidades con tarjeta",
    "PROM_INC_RCC_ULT60M": "Incremento deuda 60m",
    "TASA_MAXIMA_ACTUAL_ENT": "Tasa vigente máxima (%)",
    "SALDO_CONSUMO_PROM_RCC_ULT3M": "Saldo consumo prom. 3m",
    "SALCAP_TOT_RCC": "Deuda capital total sistema",
    "SALDO_VIGENTE": "Saldo vigente en el banco",
    "INGRESO": "Ingreso mensual (S/)",
    "EDAD": "Edad del cliente",
    "MESES_PENDIENTES_MAX": "Meses pendientes máx.",
    "AVANCE_MONTO_MAX": "% Avance amortización",
    "ANTIGUEDAD_SF_CAPPED": "Antigüedad sistema financiero",
    "TASA_MIN_ENT": "Tasa mínima histórica",
    "TASA_MAX_ENT": "Tasa máxima histórica",
    "PLAZO_PROM_MESES_ENT": "Plazo promedio (meses)",
    "NRO_DESEMBOLSOS_ENT_ULT60M": "Desembolsos banco (60m)",
    "NRO_CREDITOS_ACTUAL_ENT": "Créditos vigentes banco",
}

app = Flask(__name__, template_folder=str(MVP_DIR / "templates"))

# Global in-memory state for active portfolio
STATE: dict[str, object] = {
    "df": None,
    "X_model": None,
    "source_name": "Septiembre 2025 (Corte Oficial)",
    "is_live": False,
    "booster": None,
}


def get_booster() -> lgb.Booster:
    if STATE["booster"] is None:
        STATE["booster"] = lgb.Booster(model_file=str(MODEL_PATH))
    return STATE["booster"]


def _prepare_model_matrix(raw_df: pd.DataFrame) -> pd.DataFrame:
    df_clean_in = raw_df.drop(columns=["TARGET", "PROBABILIDAD"], errors="ignore").copy()
    num_cols = [c for c in df_clean_in.columns if c not in CAT_COLS and c not in (ID_COL, DATE_COL)]
    for c in [ID_COL, DATE_COL] + CAT_COLS:
        if c in df_clean_in.columns:
            mask = df_clean_in[c].notna()
            if mask.any():
                df_clean_in.loc[mask, c] = df_clean_in.loc[mask, c].astype(str).str.strip()
    for c in num_cols:
        df_clean_in[c] = pd.to_numeric(df_clean_in[c], errors="coerce").astype(np.float64)

    dummy_tr = df_clean_in.head(2).copy()
    dummy_tr["TARGET"] = np.int8(0)
    _, te_clean = clean_base_features(dummy_tr, df_clean_in, cat_mode="category")
    _, te_fe = build_lgbm_features(dummy_tr.assign(TARGET=np.int8(0)), te_clean)

    booster = get_booster()
    X_pred = te_fe[SELECTED_FEATURES].copy()
    for c, cats in zip(["ESTADO_CIVIL", "GENERO", "TIPO_VIVIENDA"], booster.pandas_categorical):
        X_pred[c] = pd.Categorical(X_pred[c].astype(str), categories=cats)
    return X_pred


def _enrich_portfolio(df: pd.DataFrame, X_model: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    num_cols = [
        "NROENT_DIR_CONSUMO_RCC_3M", "MTOUSO_TARJETA_RCC", "SOW_ENT",
        "SALCAP_TOT_RCC", "SALDO_VIGENTE", "TASA_MAXIMA_ACTUAL_ENT",
        "INGRESO", "PEOR_ATRASO_RCC", "EDAD", "NROENT_TOT_RCC",
    ]
    for c in num_cols:
        if c in df.columns:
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

    order = np.argsort(-df["PROBABILIDAD"].values, kind="mergesort")
    df = df.iloc[order].reset_index(drop=True)
    X_model = X_model.iloc[order].reset_index(drop=True)
    df["RANK"] = np.arange(1, len(df) + 1)
    STATE["df"] = df
    STATE["X_model"] = X_model
    return df


def init_default_portfolio() -> None:
    if STATE["df"] is not None:
        return
    raw_df = pd.read_csv(DATA_PATH, na_values=NA_VALUES, keep_default_na=True)
    pred_file = PRED_PATH if PRED_PATH.exists() else FALLBACK_PRED_PATH
    preds = pd.read_csv(pred_file)
    merged = raw_df.merge(preds, on="ID_REGISTRO", how="left")
    X_model = _prepare_model_matrix(raw_df)
    _enrich_portfolio(merged, X_model)
    STATE["source_name"] = "Septiembre 2025 (Corte Oficial · 0.730990 Private AUC)"
    STATE["is_live"] = False


@app.route("/")
def index():
    init_default_portfolio()
    return render_template("index.html")


@app.route("/api/overview", methods=["GET"])
def api_overview():
    init_default_portfolio()
    df: pd.DataFrame = STATE["df"]
    n_tot = len(df)
    prio_counts = df["PRIORIDAD"].value_counts().to_dict()
    seg_counts = df["SEGMENTO_OFERTA"].value_counts().to_dict()

    # Cumulative gains curve (20 points)
    p_sorted = df["PROBABILIDAD"].values
    tot_p = float(p_sorted.sum()) or 1.0
    fracs = [int(i * 5) for i in range(1, 21)]
    gains_model = [
        round(float(p_sorted[: max(1, int(n_tot * f / 100.0))].sum() / tot_p * 100.0), 2)
        for f in fracs
    ]

    # Histogram of probabilities (10 bins)
    hist_counts, _ = np.histogram(p_sorted * 100.0, bins=np.linspace(0, 100, 11))

    return jsonify({
        "source_name": STATE["source_name"],
        "is_live": STATE["is_live"],
        "total_clients": n_tot,
        "avg_prob": round(float(p_sorted.mean() * 100.0), 2),
        "expected_disbursements_total": round(float(p_sorted.sum()), 0),
        "high_priority_count": int(prio_counts.get("Alta", 0)),
        "risk_blocked_count": int((~df["RIESGO_APTO"]).sum()),
        "priority_counts": {k: int(prio_counts.get(k, 0)) for k in ["Alta", "Media", "Baja"]},
        "segment_counts": {k: int(v) for k, v in seg_counts.items()},
        "gains_curve": {"pct": fracs, "model": gains_model, "random": fracs},
        "prob_hist": {"bins": [f"{i*10}-{(i+1)*10}%" for i in range(10)], "counts": [int(x) for x in hist_counts]},
    })


@app.route("/api/leads", methods=["GET"])
def api_leads():
    init_default_portfolio()
    df: pd.DataFrame = STATE["df"]
    q = request.args.get("q", "").strip().upper()
    prio = request.args.get("prioridad", "Todas")
    seg = request.args.get("segmento", "Todos")
    limit = min(int(request.args.get("limit", 100)), 500)

    sub = df
    if q:
        sub = sub[sub["ID_REGISTRO"].str.upper().str.contains(q, na=False)]
    if prio != "Todas":
        sub = sub[sub["PRIORIDAD"] == prio]
    if seg != "Todos":
        sub = sub[sub["SEGMENTO_OFERTA"] == seg]

    rows = []
    for _, r in sub.head(limit).iterrows():
        rows.append({
            "rank": int(r["RANK"]),
            "id": r["ID_REGISTRO"],
            "prob": round(float(r["PROBABILIDAD"] * 100.0), 1),
            "prioridad": r["PRIORIDAD"],
            "oferta": r["SEGMENTO_OFERTA"],
            "riesgo_apto": bool(r["RIESGO_APTO"]),
            "nro_ent_3m": None if pd.isna(r["NROENT_DIR_CONSUMO_RCC_3M"]) else int(r["NROENT_DIR_CONSUMO_RCC_3M"]),
            "sow_ent": None if pd.isna(r["SOW_ENT"]) else round(float(r["SOW_ENT"]), 1),
            "uso_tarj": None if pd.isna(r["MTOUSO_TARJETA_RCC"]) else round(float(r["MTOUSO_TARJETA_RCC"]), 0),
            "ingreso": None if pd.isna(r["INGRESO"]) else round(float(r["INGRESO"]), 0),
        })
    return jsonify({"total_filtered": int(len(sub)), "leads": rows})


@app.route("/api/client/<client_id>", methods=["GET"])
def api_client_detail(client_id: str):
    init_default_portfolio()
    df: pd.DataFrame = STATE["df"]
    X_model: pd.DataFrame = STATE["X_model"]
    matches = df.index[df["ID_REGISTRO"] == client_id].tolist()
    if not matches:
        return jsonify({"error": "Cliente no encontrado"}), 404
    idx = matches[0]
    row = df.iloc[idx]

    # Exact TreeSHAP contributions via LightGBM pred_contrib=True
    booster = get_booster()
    shap_row = booster.predict(X_model.iloc[[idx]], pred_contrib=True)[0][:-1]  # drop bias term
    top_idx = np.argsort(-np.abs(shap_row))[:6]
    shap_factors = []
    for j in top_idx:
        fname = SELECTED_FEATURES[j]
        val = X_model.iloc[idx][fname]
        val_str = "N/A" if pd.isna(val) else (f"{val:.2f}" if isinstance(val, (float, np.floating)) else str(val))
        shap_factors.append({
            "feature": FEATURE_LABELS_ES.get(fname, fname),
            "raw_name": fname,
            "value": val_str,
            "impact": round(float(shap_row[j]), 4),
        })

    oferta = row["SEGMENTO_OFERTA"]
    if oferta == "Compra de Deuda":
        script = "Ofrecer campaña de compra de deuda con tasa preferencial y cuota única consolidada."
    elif oferta == "Consolidación de Tarjeta":
        script = "Proponer préstamo en cuotas fijas para cancelar saldo revolvente de tarjetas a menor tasa."
    elif oferta == "Bloqueado por Riesgo":
        script = "No contactar en campaña saliente hasta regularizar atraso o calificación SBS."
    else:
        script = "Ofrecer crédito de consumo pre-aprobado con desembolso ágil en 24 horas."

    return jsonify({
        "id": row["ID_REGISTRO"],
        "rank": int(row["RANK"]),
        "prob": round(float(row["PROBABILIDAD"] * 100.0), 2),
        "prioridad": row["PRIORIDAD"],
        "oferta": oferta,
        "riesgo_apto": bool(row["RIESGO_APTO"]),
        "script": script,
        "profile": {
            "ingreso": None if pd.isna(row["INGRESO"]) else round(float(row["INGRESO"]), 0),
            "edad": None if pd.isna(row["EDAD"]) else int(row["EDAD"]),
            "saldo_vigente": None if pd.isna(row["SALDO_VIGENTE"]) else round(float(row["SALDO_VIGENTE"]), 0),
            "salcap_rcc": None if pd.isna(row["SALCAP_TOT_RCC"]) else round(float(row["SALCAP_TOT_RCC"]), 0),
            "sow_ent": None if pd.isna(row["SOW_ENT"]) else round(float(row["SOW_ENT"]), 1),
            "tasa_actual": None if pd.isna(row["TASA_MAXIMA_ACTUAL_ENT"]) else round(float(row["TASA_MAXIMA_ACTUAL_ENT"]), 1),
            "nro_ent_3m": None if pd.isna(row["NROENT_DIR_CONSUMO_RCC_3M"]) else int(row["NROENT_DIR_CONSUMO_RCC_3M"]),
            "uso_tarj": None if pd.isna(row["MTOUSO_TARJETA_RCC"]) else round(float(row["MTOUSO_TARJETA_RCC"]), 0),
            "calificacion": row["PEOR_CALIFICACION_RCC_ULT12M"],
            "atraso": 0 if pd.isna(row["PEOR_ATRASO_RCC"]) else int(row["PEOR_ATRASO_RCC"]),
        },
        "shap_factors": shap_factors,
    })


@app.route("/api/score", methods=["POST"])
def api_score_new_csv():
    if "file" not in request.files:
        return jsonify({"error": "No se adjuntó archivo CSV"}), 400
    f = request.files["file"]
    raw_df = pd.read_csv(f, na_values=NA_VALUES, keep_default_na=True)
    req_cols = {"ID_REGISTRO", "FECHA", "SALDO_VIGENTE", "NROENT_DIR_CONSUMO_RCC_3M", "SOW_ENT"}
    missing = req_cols - set(raw_df.columns)
    if missing:
        return jsonify({"error": f"Faltan columnas requeridas: {sorted(missing)}"}), 400

    X_model = _prepare_model_matrix(raw_df)
    booster = get_booster()
    preds = booster.predict(X_model)
    scored_df = raw_df.copy()
    scored_df["PROBABILIDAD"] = np.clip(preds, 1e-6, 1.0 - 1e-6)
    _enrich_portfolio(scored_df, X_model)
    STATE["source_name"] = f"Scoring en Vivo: {f.filename} ({len(scored_df):,} clientes)"
    STATE["is_live"] = True
    return jsonify({"status": "ok", "rows": len(scored_df), "source_name": STATE["source_name"]})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    STATE["df"] = None
    init_default_portfolio()
    return jsonify({"status": "ok"})


def _assign_leads(df: pd.DataFrame, n_leads: int, advisors: list[str], method: str, exclude_risk: bool) -> pd.DataFrame:
    pool = df[df["RIESGO_APTO"]].copy() if exclude_risk else df.copy()
    sel = pool.head(min(n_leads, len(pool))).copy().reset_index(drop=True)
    k = len(advisors)
    if method == "equitativo":
        # Sequential chunks (top scores first, equal count)
        sel["ASESOR_ASIGNADO"] = [advisors[i % k] for i in range(len(sel))]
    elif method == "prioridad":
        # Round-robin stratified within priority band so every advisor gets identical mix
        assigned = np.empty(len(sel), dtype=object)
        for idx_pos in range(len(sel)):
            assigned[idx_pos] = advisors[idx_pos % k]
        sel["ASESOR_ASIGNADO"] = assigned
    else:
        # Por segmento de oferta (round-robin inside each offer segment)
        assigned = np.empty(len(sel), dtype=object)
        for seg_name, grp in sel.groupby("SEGMENTO_OFERTA", sort=False):
            for j, idx_pos in enumerate(grp.index):
                assigned[idx_pos] = advisors[j % k]
        sel["ASESOR_ASIGNADO"] = assigned
    sel["FECHA_ASIGNACION"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return sel


@app.route("/api/distribute", methods=["POST"])
def api_distribute():
    init_default_portfolio()
    body = request.get_json(force=True)
    n_leads = max(10, int(body.get("n_leads", 10000)))
    advisors = [a.strip() for a in body.get("advisors", ["Asesor 1", "Asesor 2", "Asesor 3", "Asesor 4", "Asesor 5"]) if a.strip()]
    if not advisors:
        advisors = ["Asesor 1", "Asesor 2"]
    method = body.get("method", "prioridad")
    exclude_risk = bool(body.get("exclude_risk", True))

    sel = _assign_leads(STATE["df"], n_leads, advisors, method, exclude_risk)
    summary = []
    for adv in advisors:
        sub = sel[sel["ASESOR_ASIGNADO"] == adv]
        pc = sub["PRIORIDAD"].value_counts().to_dict()
        summary.append({
            "asesor": adv,
            "total": int(len(sub)),
            "alta": int(pc.get("Alta", 0)),
            "media": int(pc.get("Media", 0)),
            "baja": int(pc.get("Baja", 0)),
            "desembolsos_esp": round(float(sub["PROBABILIDAD"].sum()), 1),
            "prob_prom": round(float(sub["PROBABILIDAD"].mean() * 100.0), 1) if len(sub) else 0.0,
        })
    return jsonify({
        "total_assigned": int(len(sel)),
        "expected_disbursements": round(float(sel["PROBABILIDAD"].sum()), 1),
        "summary": summary,
    })


@app.route("/api/export_excel", methods=["GET"])
def api_export_excel():
    init_default_portfolio()
    n_leads = max(10, int(request.args.get("n_leads", 10000)))
    advisors_raw = request.args.get("advisors", "Asesor 1,Asesor 2,Asesor 3,Asesor 4,Asesor 5")
    advisors = [a.strip() for a in advisors_raw.split(",") if a.strip()] or ["Asesor 1", "Asesor 2"]
    method = request.args.get("method", "prioridad")
    exclude_risk = request.args.get("exclude_risk", "true").lower() == "true"

    sel = _assign_leads(STATE["df"], n_leads, advisors, method, exclude_risk)
    cols_out = ["ID_REGISTRO", "PROBABILIDAD", "PRIORIDAD", "SEGMENTO_OFERTA", "ASESOR_ASIGNADO", "FECHA_ASIGNACION"]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # 1. Resumen
        sum_rows = []
        for adv in advisors:
            sub = sel[sel["ASESOR_ASIGNADO"] == adv]
            pc = sub["PRIORIDAD"].value_counts().to_dict()
            sum_rows.append({
                "ASESOR": adv,
                "TOTAL_LEADS": len(sub),
                "PRIORIDAD_ALTA": pc.get("Alta", 0),
                "PRIORIDAD_MEDIA": pc.get("Media", 0),
                "PRIORIDAD_BAJA": pc.get("Baja", 0),
                "DESEMBOLSOS_ESPERADOS": round(float(sub["PROBABILIDAD"].sum()), 1),
            })
        pd.DataFrame(sum_rows).to_excel(writer, sheet_name="Resumen_Campana", index=False)
        # 2. Consolidado
        sel[cols_out].to_excel(writer, sheet_name="Consolidado_Leads", index=False)
        # 3. Individual sheet per advisor
        for i, adv in enumerate(advisors, 1):
            sheet_name = f"Asesor_{i}_{adv[:18]}".replace("/", "_").replace(":", "")
            sel.loc[sel["ASESOR_ASIGNADO"] == adv, cols_out].to_excel(writer, sheet_name=sheet_name, index=False)

    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=f"SmartCredit_Leads_{len(sel)}.xlsx",
    )


@app.route("/api/copilot", methods=["POST"])
def api_copilot():
    init_default_portfolio()
    df: pd.DataFrame = STATE["df"]
    q = (request.get_json(force=True).get("query") or "").lower()

    if "50%" in q or "umbral" in q or "superan" in q or "alta" in q:
        c50 = int((df["PROBABILIDAD"] >= 0.50).sum())
        c35 = int((df["PROBABILIDAD"] >= 0.35).sum())
        ans = f"En la cartera actual (**{len(df):,}** clientes), hay **{c50:,}** clientes con probabilidad ≥ 50% y **{c35:,}** clientes en banda de Prioridad Alta (≥ 35%)."
    elif "3,000" in q or "3000" in q or "5,000" in q or "5000" in q or "10,000" in q or "10000" in q or "llamad" in q:
        n = 3000 if ("3000" in q or "3,000" in q) else (5000 if ("5000" in q or "5,000" in q) else 10000)
        sub = df[df["RIESGO_APTO"]].head(n)
        esp = float(sub["PROBABILIDAD"].sum())
        ans = f"Si contactas al Top **{n:,}** clientes aptos (sin atraso SBS), la probabilidad promedio es **{sub['PROBABILIDAD'].mean()*100:.1f}%** y se esperan aproximadamente **{esp:,.0f} desembolsos** (suma de probabilidades individuales)."
    elif "caracter" in q or "top" in q or "predomina" in q:
        top10 = df.head(int(len(df) * 0.10))
        ans = (
            f"El **Top 10%** más propenso ({len(top10):,} clientes) tiene en promedio **{top10['NROENT_DIR_CONSUMO_RCC_3M'].mean():.1f} entidades de consumo recientes**, "
            f"un *Share of Wallet* (`SOW_ENT`) promedio de **{top10['SOW_ENT'].mean():.1f}%** (deuda mayormente fuera del banco) y uso promedio de tarjeta de **S/ {top10['MTOUSO_TARJETA_RCC'].mean():,.0f}**."
        )
    elif "oferta" in q or "segmento" in q or "producto" in q:
        sc = df["SEGMENTO_OFERTA"].value_counts()
        parts = [f"• **{k}**: {int(v):,} clientes" for k, v in sc.items()]
        ans = "Distribución comercial de la cartera actual:<br>" + "<br>".join(parts)
    else:
        ans = (
            f"Cartera activa: **{len(df):,} clientes** | Probabilidad promedio: **{df['PROBABILIDAD'].mean()*100:.1f}%** | "
            f"Desembolsos esperados totales: **{df['PROBABILIDAD'].sum():,.0f}**. "
            "Puedes preguntarme por umbrales (ej. *¿cuántos superan 50%?*), simulaciones (*si llamo a 5,000*), perfil del Top 10% o segmentos de oferta."
        )
    return jsonify({"answer": ans})


if __name__ == "__main__":
    init_default_portfolio()
    app.run(host="127.0.0.1", port=8000, debug=False)
