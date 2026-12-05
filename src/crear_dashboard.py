"""Crea el tablero HTML "Radar de Crédito · Smart Lead Assignment" y lo abre en el navegador.

Requiere haber corrido antes:  python src/preparar_mvp.py   (genera resultados_mvp/)
Uso: dale ▶ a este archivo.

- Todo es dinámico en el navegador: mueves llamadas, colocadores o método y se recalcula.
- Clic en un punto del mapa (o en la lista) → ficha editable: reasignar colocador, estado y nota.
  Las ediciones se guardan en el navegador y salen en el Excel.
- Exporta Excel (resumen + una hoja por colocador, con estados y notas).
- La primera vez descarga las librerías del mapa y del Excel a src/libs/ y las mete dentro del HTML:
  después funciona aunque no haya internet (solo el fondo de calles del mapa necesita internet).
- Zonas: si existe data/zonas_crm.csv (columnas ID_REGISTRO, ZONA) usa esas; si no, usa zonas de EJEMPLO
  (los datos no traen ubicación) y el tablero lo dice.
- El HTML lleva datos de la base: es para tu laptop, NO lo subas a internet (las bases lo prohíben).
"""

from __future__ import annotations

import json
import urllib.request
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "resultados_mvp"
PLANTILLA = Path(__file__).resolve().parent / "dashboard_plantilla.html"
SALIDA = DATA / "radar_credito.html"
MAX_FILAS = 30000  # tope del deslizador de llamadas
MES = "Campaña de octubre"

# zonas de ejemplo en Lima (centro aproximado de cada zona) y su peso
# Sedes/distritos de EJEMPLO (los datos no traen ubicación). Peso ≈ población del distrito.
# Solo se reparte a los clientes entre distritos; sus datos y probabilidades NO cambian.
ZONAS_EJEMPLO = [
    ("San Juan de Lurigancho", -11.985, -77.005, 1.20), ("San Martín de Porres", -12.005, -77.075, .75),
    ("Ate", -12.030, -76.925, .70), ("Comas", -11.935, -77.050, .55), ("Callao", -12.050, -77.115, .45),
    ("Villa El Salvador", -12.215, -76.940, .45), ("Los Olivos", -11.970, -77.070, .40),
    ("San Juan de Miraflores", -12.160, -76.970, .40), ("Santiago de Surco", -12.140, -76.995, .36),
    ("Cercado de Lima", -12.050, -77.040, .27), ("La Molina", -12.085, -76.935, .14), ("Miraflores", -12.120, -77.030, .10)]
OFERTAS = ["Bloqueado por riesgo", "Compra de deuda", "Consolidación de tarjeta", "Consumo pre-aprobado"]
GUIONES = ["No contactar hasta que regularice su atraso o calificación SBS.",
           "Ofrecer compra de deuda: traer sus deudas de otros bancos a una sola cuota con mejor tasa.",
           "Ofrecer pasar el saldo de sus tarjetas a un préstamo en cuotas fijas con menor tasa.",
           "Ofrecer crédito de consumo pre-aprobado con desembolso rápido."]
LIBS = {"leaflet.min.css": "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css",
        "leaflet.min.js": "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js",
        "xlsx.full.min.js": "https://cdnjs.cloudflare.com/ajax/libs/xlsx/0.18.5/xlsx.full.min.js"}
# borde aproximado del mar en Lima (lat, lon mínima en tierra) para que ningún punto caiga en el agua
COSTA = [(-12.32, -76.86), (-12.26, -76.93), (-12.21, -77.01), (-12.15, -77.025), (-12.11, -77.05),
         (-12.08, -77.10), (-12.065, -77.16), (-12.03, -77.13), (-11.95, -77.14), (-11.85, -77.16)]
COLORES = ["#7C5CFF", "#22B8CF", "#F59F00", "#40C057", "#F06595", "#4DABF7", "#FF8787", "#94D82D",
           "#B197FC", "#63E6BE", "#FFD43B", "#FFA94D"]


def curvas(bt: pd.DataFrame, puntos: int = 201) -> dict:
    """% de créditos de agosto capturados al llamar al k % de la cartera (modelo y regla simple)."""
    pos = bt["y"].sum()
    out = {}
    for nombre, col in (("m", "score_modelo"), ("r", "score_regla")):
        cap = np.concatenate([[0.0], np.cumsum(bt.sort_values(col, ascending=False)["y"].values) / pos])
        idx = np.round(np.linspace(0, len(bt), puntos)).astype(int)
        out[nombre] = [round(float(v), 5) for v in cap[idx]]
    return out


def libs_en_linea(solo: tuple[str, ...] | None = None) -> str | None:
    """Descarga (una vez) Leaflet y SheetJS a src/libs/ y los devuelve como <style>/<script> para incrustar."""
    carpeta = Path(__file__).resolve().parent / "libs"
    carpeta.mkdir(exist_ok=True)
    partes = []
    for nombre, url in LIBS.items():
        if solo and nombre not in solo:
            continue
        f = carpeta / nombre
        if not f.exists():
            try:
                f.write_bytes(urllib.request.urlopen(url, timeout=20).read())
            except Exception as e:  # sin internet: el HTML usará los enlaces de internet
                print(f"  (no se pudo descargar {nombre}: {type(e).__name__}; se usará el enlace de internet)")
                return None
        txt = f.read_text(encoding="utf-8").replace("</script", "<\\/script")
        partes.append(f"<style>{txt}</style>" if nombre.endswith(".css") else f"<script>{txt}</script>")
    return "\n".join(partes)


def ubicar(top: pd.DataFrame, zonas: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Punto de EJEMPLO para cada cliente alrededor del centro de su zona (fijo por cliente), siempre en tierra."""
    rng = np.random.default_rng(11)
    zi = top["_Z"].to_numpy()
    lat = np.array([zonas[z]["lat"] for z in zi]) + rng.normal(0, .013, len(zi))
    lon = np.array([zonas[z]["lon"] for z in zi]) + rng.normal(0, .013, len(zi))
    c_lat, c_lon = zip(*COSTA)
    lon_min = np.interp(lat, c_lat, c_lon) + .012
    lon = np.maximum(lon, lon_min)
    return np.round(lat, 5), np.round(lon, 5)


def pct_centro(x) -> np.ndarray:
    """Percentil centrado (rango - 0.5) / n: nunca es 0 ni 1, así el cliente top no queda empatado."""
    x = pd.Series(np.asarray(x, dtype=float))
    return (x.rank(method="first").values - 0.5) / len(x)


def calibrador(bt: pd.DataFrame):
    """Calibración con agosto: percentil del puntaje -> probabilidad real, con una curva logística suave.

    Se ajusta  P(tomar crédito) = 1 / (1 + exp(-(a + b·logit(percentil))))  con los clientes de agosto
    (resultados reales, clientes no vistos). Es una curva continua y siempre creciente: cada cliente tiene su
    propio %, nunca llega a 0 % ni a 100 %, y el promedio coincide con la tasa real de agosto.
    """
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression
    lg = lambda q: logit(np.clip(q, 1e-9, 1 - 1e-9)).reshape(-1, 1)
    pct = pct_centro(bt["score_modelo"])
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lg(pct), bt["y"].values)
    return lambda q: m.predict_proba(lg(np.asarray(q, dtype=float)))[:, 1]


def cortes_roc(bt: pd.DataFrame) -> dict:
    """Cortes de Alta / Media / Baja sacados de la curva ROC de agosto (resultados reales, clientes no vistos).

    Se calibra el puntaje de agosto igual que en septiembre (percentil -> tasa real) y sobre esa escala:
      - Media/Baja: punto óptimo de la curva ROC (índice de Youden: máximo de aciertos - falsas alarmas).
      - Alta: el punto de la curva con 90 % de especificidad (solo 10 % de falsas alarmas).
    """
    from sklearn.metrics import roc_curve
    cal = calibrador(bt)(pct_centro(bt["score_modelo"]))
    fpr, tpr, thr = roc_curve(bt["y"].values, cal)
    k_y = int(np.argmax(tpr - fpr))
    k_a = int(np.flatnonzero(fpr <= 0.10)[-1])
    t_media, t_alta = float(thr[k_y]), float(thr[k_a])
    if not np.isfinite(t_alta) or t_alta <= t_media:          # protección por empates
        t_alta = float(np.quantile(cal[cal >= t_media], .5))
    return dict(alta=t_alta, media=t_media, tpr_alta=float(tpr[k_a]), fpr_alta=float(fpr[k_a]),
                tpr_media=float(tpr[k_y]), fpr_media=float(fpr[k_y]))


def oferta(df: pd.DataFrame) -> np.ndarray:
    """Regla comercial (la misma de la app de Flask). No es del modelo: es una regla de negocio."""
    atraso = pd.to_numeric(df["PEOR_ATRASO_RCC"], errors="coerce").fillna(0)
    calif = df["PEOR_CALIFICACION_RCC_ULT12M"].fillna("0.NORMAL").astype(str).str.strip()
    apto = (atraso == 0) & calif.isin(["0.NORMAL", "8.SIN CALIFICACION"])
    sow = pd.to_numeric(df["SOW_ENT"], errors="coerce").fillna(100.0)
    salcap = pd.to_numeric(df["SALCAP_TOT_RCC"], errors="coerce").fillna(0.0)
    tarj = pd.to_numeric(df["MTOUSO_TARJETA_RCC"], errors="coerce").fillna(0.0)
    return np.where(~apto, 0, np.where((sow < 60) & (salcap > 5000), 1, np.where(tarj >= 2000, 2, 3)))


def construir_datos() -> dict:
    if not (DATA / "scores_septiembre.csv").exists():
        raise SystemExit("Falta correr primero:  python src/preparar_mvp.py")
    sc = pd.read_csv(DATA / "scores_septiembre.csv")
    bt = pd.read_csv(DATA / "backtest_agosto.csv")
    res = json.loads((DATA / "resumen_mvp.json").read_text(encoding="utf-8"))

    from sklearn.metrics import roc_auc_score
    auc_m = res.get("auc_agosto_modelo") or roc_auc_score(bt["y"], bt["score_modelo"])
    auc_r = res.get("auc_agosto_regla") or roc_auc_score(bt["y"], bt["score_regla"])

    # probabilidad exacta por cliente: calibración suavizada sobre el puntaje original del modelo (PROB)
    if "PROB" in sc:
        sc["PROB_CAL"] = calibrador(bt)(pct_centro(sc["PROB"]))
    # si aún hay empates, se desempata con el puntaje original del modelo
    orden = ["PROB_CAL", "PROB"] if "PROB" in sc else ["PROB_CAL"]
    sc = sc.sort_values(orden, ascending=False).reset_index(drop=True)

    # ----- oferta comercial (necesita columnas de la base original)
    cols_of = ["ID_REGISTRO", "PEOR_ATRASO_RCC", "PEOR_CALIFICACION_RCC_ULT12M", "SALCAP_TOT_RCC", "SOW_ENT", "MTOUSO_TARJETA_RCC"]
    try:
        base = pd.read_csv(ROOT / "data" / "prueba.csv", usecols=cols_of, low_memory=False)
        base["ID_REGISTRO"] = base["ID_REGISTRO"].astype(str).str.strip()
        sc["_K"] = sc["ID_REGISTRO"].astype(str).str.strip()
        m = sc[["_K"]].merge(base.drop(columns=["SOW_ENT", "MTOUSO_TARJETA_RCC"]).rename(columns={"ID_REGISTRO": "_K"}),
                             on="_K", how="left")
        m["SOW_ENT"] = sc["SOW_ENT"].values if "SOW_ENT" in sc else np.nan
        m["MTOUSO_TARJETA_RCC"] = sc["MTOUSO_TARJETA_RCC"].values if "MTOUSO_TARJETA_RCC" in sc else np.nan
        sc["_OF"] = oferta(m)
        sc["SALCAP_TOT_RCC"] = pd.to_numeric(m["SALCAP_TOT_RCC"], errors="coerce").values
        print(f"  oferta comercial: {int((sc['_OF'] == 0).sum()):,} clientes bloqueados por riesgo (no entran a la campaña)")
    except Exception as e:
        print(f"  (no se pudo leer data/prueba.csv para la oferta: {type(e).__name__}; todos quedan como consumo pre-aprobado)")
        sc["_OF"] = 3

    # ----- distritos: archivo del CRM si existe; si no, reparto SIMULADO por población
    crm = ROOT / "data" / "zonas_crm.csv"
    coords = {n: (lat, lon) for n, lat, lon, _ in ZONAS_EJEMPLO}
    if crm.exists():
        z = pd.read_csv(crm)[["ID_REGISTRO", "ZONA"]]
        sc = sc.merge(z, on="ID_REGISTRO", how="left")
        sc["ZONA"] = sc["ZONA"].fillna("Sin zona").astype(str)
        nombres = list(sc["ZONA"].value_counts().index)
        ejemplo = False
    else:
        nombres = [n for n, *_ in ZONAS_EJEMPLO]
        p = np.array([w for *_, w in ZONAS_EJEMPLO])
        sc["ZONA"] = np.random.default_rng(7).choice(nombres, size=len(sc), p=p / p.sum())
        ejemplo = True
    zonas = []
    for k, n in enumerate(nombres):
        ang = 2 * np.pi * k / max(len(nombres), 1)
        la, lo = coords.get(n, (-12.06 + .08 * np.sin(ang), -77.0 + .08 * np.cos(ang)))
        zonas.append(dict(name=n, lat=la, lon=lo, color=COLORES[k % len(COLORES)]))
    zidx = {n: i for i, n in enumerate(nombres)}
    sc["_Z"] = sc["ZONA"].map(zidx)

    # oferta por distrito en TODA la cartera (para el gráfico "cartera total")
    cartera_of = (sc.groupby(["_Z", "_OF"]).size().unstack(fill_value=0)
                  .reindex(index=range(len(nombres)), columns=range(len(OFERTAS)), fill_value=0))
    n_bloq = int((sc["_OF"] == 0).sum())
    cortes = cortes_roc(bt)
    print(f"  cortes por curva ROC (agosto): Alta ≥ {cortes['alta']:.1%} · Media ≥ {cortes['media']:.1%} · Baja < {cortes['media']:.1%}")
    banda = np.select([sc["PROB_CAL"] >= cortes["alta"], sc["PROB_CAL"] >= cortes["media"]], [0, 1], 2)   # 0 alta, 1 media, 2 baja
    cartera_band = (sc.assign(_B=banda).groupby(["_Z", "_B"]).size().unstack(fill_value=0)
                    .reindex(index=range(len(nombres)), columns=range(3), fill_value=0))

    # la campaña solo toma clientes aptos (los bloqueados por riesgo no se llaman)
    top = (pd.concat([sc[sc["_OF"] != 0].head(MAX_FILAS), sc[sc["_OF"] == 0].head(MAX_FILAS // 6)])
           .sort_values(orden, ascending=False).copy())
    lat, lon = ubicar(top, zonas)

    # ----- columnas compactas
    prio = top["PRIORIDAD"].astype(str).str[0].map({"1": 0, "2": 1}).fillna(2).astype(int)
    reciente = (top.get("PIDIO_CREDITO_SEP", 0) == 1) | (top.get("PIDIO_CREDITO_AGO", 0) == 1)
    tipo = np.where(reciente, 0, np.where(top.get("CLIENTE_NUEVO", 0) == 1, 1, 2))
    razon = top[["RAZON_1", "RAZON_2"]].fillna("").astype(str).agg(lambda r: "; ".join(x for x in r if x), axis=1)
    razones = list(dict.fromkeys(razon))
    ridx = {t: i for i, t in enumerate(razones)}

    def _id(v):
        try:
            f = float(v)
            return int(f) if f.is_integer() else str(v)
        except (TypeError, ValueError):
            return str(v)

    # ----- SHAP (score breakdown) si ya se corrió preparar_shap.py
    shap_f = DATA / "shap_septiembre.csv"
    etiquetas, shap_rows = [], [0] * len(top)
    if shap_f.exists():
        sh = pd.read_csv(shap_f, dtype={"ID_REGISTRO": str}).set_index("ID_REGISTRO")
        ks = [c[1:] for c in sh.columns if c.startswith("F")]
        eidx = {}
        for pos, rid in enumerate(top["ID_REGISTRO"].astype(str)):
            if rid not in sh.index:
                continue
            r = sh.loc[rid]
            fila = []
            for k in ks:
                e = str(r[f"F{k}"])
                if e not in eidx:
                    eidx[e] = len(etiquetas)
                    etiquetas.append(e)
                fila.append([eidx[e], str(r[f"V{k}"]), round(float(r[f"C{k}"]), 3)])
            shap_rows[pos] = fila
        print(f"  SHAP: score breakdown para {sum(1 for x in shap_rows if x):,} clientes")
    else:
        print("  (sin shap_septiembre.csv: corre src/preparar_shap.py para ver el score breakdown)")

    def _num(col):
        return [None if pd.isna(v) else round(float(v), 1) for v in top[col]] if col in top else [None] * len(top)
    met = list(zip(_num("INGRESO"), _num("SOW_ENT"), _num("NROENT_DIR_CONSUMO_RCC_3M"), _num("MTOUSO_TARJETA_RCC"),
                   _num("SALCAP_TOT_RCC"), _num("NROENT_TOT_RCC")))

    rows = [[_id(i), round(float(p), 6), int(pr), int(t), int(z), ridx[r], float(la), float(lo), int(o)]
            + [shap_rows[n], list(met[n])]
            for n, (i, p, pr, t, z, r, la, lo, o) in enumerate(zip(top["ID_REGISTRO"], top["PROB_CAL"], prio, tipo, top["_Z"],
                                                                     razon, lat, lon, top["_OF"]))]

    datos = dict(n_cartera=int(len(sc)), mean_p=float(sc["PROB_CAL"].mean()), curve=curvas(bt), zonas=zonas,
                 ejemplo=ejemplo, razones=razones, rows=rows, mes=MES, auc_m=float(auc_m), auc_r=float(auc_r),
                 kaggle=str(res.get("public_kaggle", "0.7258")), ofertas=OFERTAS, guiones=GUIONES,
                 cartera_of=cartera_of.values.tolist(), n_bloq=n_bloq,
                 cartera_band=cartera_band.values.tolist(), etiquetas=etiquetas, cortes=cortes, n_baja=int(((sc["_OF"] != 0) & (banda == 2)).sum()),
                 tasa_ago=float(bt["y"].mean()), mean_p_aptos=float(top["PROB_CAL"].mean()),
                 hist=np.histogram(sc["PROB_CAL"].clip(0, .9999), bins=10, range=(0, 1))[0].tolist())

    datos["n_aug"], datos["pos_aug"] = int(len(bt)), int(bt["y"].sum())
    datos["cartera_esperados"] = float(sc["PROB_CAL"].sum())
    datos["calib"] = [round(float(v), 5) for v in np.quantile(sc["PROB_CAL"].values, np.linspace(0, 1, 201))]
    datos["_ejemplo"] = ejemplo
    return datos


def main() -> None:
    datos = construir_datos()
    ejemplo, rows = datos.pop("_ejemplo"), datos["rows"]
    html = PLANTILLA.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(datos, ensure_ascii=False))
    libs = libs_en_linea()
    if libs:
        a, b = html.index("<!--__LIBS__-->"), html.index("<!--__FIN_LIBS__-->") + len("<!--__FIN_LIBS__-->")
        html = html[:a] + libs + html[b:]
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Listo: {SALIDA}")
    print(f"  {len(rows):,} clientes en el tablero · zonas: {'distritos SIMULADOS por población' if ejemplo else 'archivo del CRM'}"
          f" · librerías {'incrustadas (funciona sin internet)' if libs else 'desde internet'}")
    print("  Recuerda: este HTML lleva datos de la base. Úsalo en tu laptop, no lo subas a internet.")
    webbrowser.open(SALIDA.as_uri())


if __name__ == "__main__":
    main()
