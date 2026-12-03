"""
utils_reto1.py — Funciones comunes del Reto 1 (Data League 2026)
Carpeta: modelo_mandujano/   ·   Datos en: ../data/

Contiene:
  1. Configuración (rutas, semilla, variables protegidas / de riesgo / sensibles)
  2. Limpieza básica (igual para todos los modelos, no aprende nada de los datos)
  3. Historial del cliente (enlace entre meses)
  4. WoE / IV (se ajusta SOLO con meses de entrenamiento)
  5. Modelos, validación temporal, tabla de ganancia y envíos
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# =====================================================================
# 1. CONFIGURACIÓN
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent          # .../modelo_mandujano
DATA_DIR = BASE_DIR.parent / "data"                  # .../data
OUT_DIR = BASE_DIR / "resultados"                    # tablas y listas de variables
ENVIOS_DIR = BASE_DIR / "envios"                     # CSVs para Kaggle
OUT_DIR.mkdir(exist_ok=True)
ENVIOS_DIR.mkdir(exist_ok=True)

RUTA_TRAIN = DATA_DIR / "entrenamiento.csv"
RUTA_TEST = DATA_DIR / "prueba.csv"
RUTA_PLANTILLA = DATA_DIR / "plantilla_envio.csv"
SEED = 42

# Índice de mes: 0=may, 1=jun, 2=jul, 3=ago (train) · 4=sep (prueba)
MESES = {0: "may", 1: "jun", 2: "jul", 3: "ago", 4: "sep"}
# Validaciones temporales: (mes de entrenamiento, mes de validación)
VALIDACIONES = [(1, 2), (2, 3)]   # jun->jul y jul->ago

CAT = ["PEOR_CALIFICACION_RCC_ULT12M", "GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO"]

# --- Criterio de negocio (editar aquí) -------------------------------
# Protegidas: entran siempre al modelo aunque la estadística diga que sobran
PROTEGIDAS = ["INGRESO", "DEUDA_INGRESO", "AVANCE_CUO_TOT", "MESES_PENDIENTES_MAX",
              "SOW_ENT", "NROENT_TOT_RCC", "TARGET_L1", "ANTIGUEDAD_PRIMER_DESEM_ENT"]
# Riesgo: si el modelo no las usa, se aplican como FILTRO DE NEGOCIO después del modelo
RIESGO = ["PEOR_CALIFICACION_RCC_ULT12M", "CALIF_NUM", "PEOR_ATRASO_RCC"]
# Sensibles: se prueba el modelo con y sin ellas (posible discriminación)
SENSIBLES = ["GENERO", "EDAD", "ESTADO_CIVIL"]
# Se quitan si cuestan menos de este AUC promedio. Pon 0 para conservarlas siempre, 1 para quitarlas siempre.
UMBRAL_SENSIBLES = 0.003
# En pares redundantes, se prefiere quitar estas (la otra se entiende mejor)
PREFERIR_QUITAR = ["NROENT_USO_TARJ_RCC", "MESES_VIG_CREORI_MIN", "AVANCE_MONTO_MAX",
                   "SALDO_STDDEV_ENT_ULT60M", "SALDO_CMAC_ENTRE_SALDOTOT"]

# Variables para enlazar al mismo cliente entre meses (no cambian mes a mes)
STATIC = ["GENERO", "ESTADO_CIVIL", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO", "INGRESO"]
DELTA = ["SALDO_VIGENTE", "SALCAP_TOT_RCC", "MTOUSO_TARJETA_RCC", "NROENT_TOT_RCC", "AVANCE_CUO_TOT",
         "MESES_PENDIENTES_MAX", "NRO_CREDITOS_ACTUAL_ENT", "SOW_ENT", "PEOR_ATRASO_RCC",
         "NRO_DESEMBOLSOS_ENT_ULT60M", "MONTO_DESEMBOLSADO_ENT", "SALDO_CONSUMO_PROM_RCC_ULT3M",
         "NROENT_DIR_CONSUMO_RCC_3M"]
RATIOS = ["DEUDA_INGRESO", "SALDO_ENT_INGRESO", "CUOTAS_RESTANTES_RATIO", "SALDO_FUERA_ENT",
          "TARJ_INGRESO", "SALDO_VS_DESEM"]


# =====================================================================
# 2. CARGA + LIMPIEZA BÁSICA (reglas fijas, no aprende de los datos)
# =====================================================================
def cargar():
    tr = pd.read_csv(RUTA_TRAIN, low_memory=False)
    te = pd.read_csv(RUTA_TEST, low_memory=False)
    d = pd.concat([tr, te], ignore_index=True)
    fechas = sorted(d["FECHA"].unique())
    d["MES_IDX"] = d["FECHA"].map({f: i for i, f in enumerate(fechas)})
    return d


AGRUPAR = {
    "TIPO_VIVIENDA": {"En Anticresis": "Otra", "Propia no cancelada": "Otra"},
    "NIVEL_EDUCATIVO": {"Inicial": "Primaria", "Iletrado": "Primaria",
                        "Bachiller": "Superior", "Egresado": "Superior", "Estudiante": "Superior"},
    "ESTADO_CIVIL": {"DIVORCIADO": "SEP_DIV_VIU", "VIUDO": "SEP_DIV_VIU", "SEPARADO": "SEP_DIV_VIU"},
    "PEOR_CALIFICACION_RCC_ULT12M": {"8.SIN CALIFICACION": "0.NORMAL"},
}


def limpiar_basico(d):
    """Devuelve el DataFrame de variables del mes (originales limpias + nuevas)."""
    X = d.drop(columns=["ID_REGISTRO", "FECHA", "TARGET", "MES_IDX"], errors="ignore").copy()
    for c in X.columns:
        if c not in CAT:
            X[c] = pd.to_numeric(X[c], errors="coerce")          # "NA" de texto -> NaN
    for c in CAT:
        X[c] = X[c].replace(AGRUPAR.get(c, {})).fillna("SIN_DATO")
    # calificación SBS como número ordinal (0=Normal ... 4=Pérdida)
    X["CALIF_NUM"] = X["PEOR_CALIFICACION_RCC_ULT12M"].str[0].astype(float)
    # avance negativo: indicador + recorte a 0
    X["AVANCE_NEG"] = (X["AVANCE_MONTO_MAX"] < 0).astype(int)
    X["AVANCE_MONTO_MAX"] = X["AVANCE_MONTO_MAX"].clip(lower=0)
    # ratios de negocio
    nz = lambda s: s.replace(0, np.nan)
    X["DEUDA_INGRESO"] = X["SALCAP_TOT_RCC"] / nz(X["INGRESO"])
    X["SALDO_ENT_INGRESO"] = X["SALDO_VIGENTE"] / nz(X["INGRESO"])
    X["CUOTAS_RESTANTES_RATIO"] = X["MESES_PENDIENTES_MAX"] / nz(X["PLAZO_MESES_MIN_ORI"])
    X["SALDO_FUERA_ENT"] = X["SALCAP_TOT_RCC"] - X["SALDO_VIGENTE"]
    X["TARJ_INGRESO"] = X["MTOUSO_TARJETA_RCC"] / nz(X["INGRESO"])
    X["SALDO_VS_DESEM"] = X["SALDO_VIGENTE"] / nz(X["MONTO_DESEMBOLSADO_ENT"])
    for c in CAT:
        X[c] = X[c].astype("category")
    return X


# =====================================================================
# 3. HISTORIAL DEL CLIENTE (enlace entre meses)
# =====================================================================
def historial(d):
    """Enlaza cada registro con el mismo cliente en meses anteriores.
    TARGET_L1 = TARGET del mes anterior = ¿tomó crédito ESTE mes?
    Solo usa información disponible al corte de cada mes (sin fuga)."""
    asf = pd.to_numeric(d["ANTIGÜEDAD_SF"], errors="coerce")
    clave = d[STATIC].astype(str).fillna("NA").assign(ASF0=(asf - d["MES_IDX"]).astype(str))
    key = pd.Series(pd.util.hash_pandas_object(clave, index=False).values, index=d.index)
    key_ok = ~pd.concat([d["MES_IDX"], key.rename("K")], axis=1).duplicated(keep=False)

    num = d[DELTA].apply(pd.to_numeric, errors="coerce")
    base = pd.concat([key.rename("KEY"), d[["MES_IDX", "TARGET"]], num], axis=1)[key_ok]
    izq = pd.DataFrame({"KEY": key, "MES_IDX": d["MES_IDX"], "OK": key_ok})

    out = pd.DataFrame(index=d.index)
    for L in [1, 2, 3]:
        prev = base.copy()
        prev["MES_IDX"] += L
        prev = prev.rename(columns={c: f"{c}_L{L}" for c in ["TARGET"] + DELTA})
        j = izq.reset_index().merge(prev, on=["KEY", "MES_IDX"], how="left").set_index("index").loc[d.index]
        j.loc[~j["OK"], [c for c in j.columns if c.endswith(f"_L{L}")]] = np.nan
        out[f"TARGET_L{L}"] = j[f"TARGET_L{L}"]
        out[f"MATCH_L{L}"] = j[f"SALDO_VIGENTE_L{L}"].notna().astype(int)
        if L == 1:
            for c in DELTA:
                out[f"D1_{c}"] = num[c] - j[f"{c}_L1"]
        if L == 2:
            for c in ["SALDO_VIGENTE", "SALCAP_TOT_RCC", "MTOUSO_TARJETA_RCC", "NROENT_TOT_RCC"]:
                out[f"D2_{c}"] = num[c] - j[f"{c}_L2"]
    out["SUM_TARGET_L12"] = out[["TARGET_L1", "TARGET_L2"]].sum(axis=1, min_count=1)
    return out


def construir_dataset():
    """Devuelve d (datos crudos), X (todas las variables), y, m (índice de mes)."""
    d = cargar()
    X = pd.concat([limpiar_basico(d), historial(d)], axis=1)
    return d, X, d["TARGET"].values, d["MES_IDX"].values


def bloques(cols):
    """Grupos de variables para la prueba por bloques."""
    return {
        "ratios": [c for c in cols if c in RATIOS],
        "historial_target": [c for c in cols if c.startswith(("TARGET_L", "MATCH_L", "SUM_TARGET"))],
        "deltas_1m (D1_)": [c for c in cols if c.startswith("D1_")],
        "deltas_2m (D2_)": [c for c in cols if c.startswith("D2_")],
        "sensibles": [c for c in cols if c in SENSIBLES],
    }


# =====================================================================
# 4. WoE / IV  (fit SOLO con train; transform en validación y prueba)
# =====================================================================
class WoE:
    """Discretiza numéricas en cuantiles (vacíos = tramo propio) y calcula WoE e IV."""
    def __init__(self, n_bins=10, suav=0.5):
        self.n_bins, self.suav = n_bins, suav
        self.cortes, self.tablas, self.iv = {}, {}, {}

    def _tramo(self, s, c):
        if c in self.cortes:
            t = np.searchsorted(self.cortes[c], s.values.astype(float), side="left").astype(float)
            t[s.isna().values] = -1
            return pd.Series(t, index=s.index)
        return s.astype(str)

    def fit(self, X, y):
        y = np.asarray(y)
        for c in X.columns:
            s = X[c]
            if str(s.dtype) not in ("category", "object", "str", "string"):
                v = s.astype(float).dropna().unique()
                if len(v) <= 2 * self.n_bins:          # pocas categorías: cada valor es un tramo
                    q = np.sort(v)[:-1]
                else:                                   # cuantiles (un tramo por cuantil distinto)
                    q = np.unique(np.nanquantile(s.astype(float), np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                self.cortes[c] = q
            t = self._tramo(s, c)
            g = pd.DataFrame({"t": t.values, "y": y}).groupby("t")["y"].agg(["sum", "count"])
            bad = g["sum"] + self.suav
            good = g["count"] - g["sum"] + self.suav
            pb, pg = bad / bad.sum(), good / good.sum()
            woe = np.log(pb / pg)
            self.tablas[c] = woe
            self.iv[c] = float(((pb - pg) * woe).sum())
        return self

    def transform(self, X):
        return pd.DataFrame({c: self._tramo(X[c], c).map(self.tablas[c]).astype(float).fillna(0.0).values
                             for c in self.tablas}, index=X.index)


def tabla_iv(X, y, n_bins=10):
    return pd.Series(WoE(n_bins).fit(X, y).iv).sort_values(ascending=False)


class RecetaLogit:
    """Receta A (regresión logística): WoE + estandarización.
    Con WoE los vacíos son un tramo propio y los extremos caen en el último tramo,
    por eso no hace falta imputar, winsorizar ni aplicar log.
    fit() SOLO con meses de entrenamiento; transform() en validación y prueba."""
    def __init__(self, cols, n_bins=10):
        self.cols, self.woe = cols, WoE(n_bins)

    def fit(self, X, y):
        W = self.woe.fit(X[self.cols], y).transform(X[self.cols])
        self.mu, self.sd = W.mean(), W.std().replace(0, 1)
        return self

    def transform(self, X):
        return (self.woe.transform(X[self.cols]) - self.mu) / self.sd


def modelo_logit(C=0.1):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=2000)


# =====================================================================
# 5. MODELOS, VALIDACIÓN, GANANCIA Y ENVÍOS
# =====================================================================
try:
    import lightgbm as lgb
    HAY_LGB = True
except ImportError:
    HAY_LGB = False
try:
    import catboost  # noqa
    HAY_CATBOOST = True
except ImportError:
    HAY_CATBOOST = False


def modelo_gbm(**kw):
    """LightGBM si está instalado; si no, HistGradientBoosting de sklearn (similar)."""
    if HAY_LGB:
        p = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                 reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                 random_state=SEED, verbose=-1)
        p.update(kw)
        return lgb.LGBMClassifier(**p)
    from sklearn.ensemble import HistGradientBoostingClassifier
    traduc = {"n_estimators": "max_iter", "num_leaves": "max_leaf_nodes",
              "min_child_samples": "min_samples_leaf", "reg_lambda": "l2_regularization"}
    p = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100,
             l2_regularization=1.0)
    p.update({traduc.get(k, k): v for k, v in kw.items() if traduc.get(k, k) in p})
    return HistGradientBoostingClassifier(categorical_features="from_dtype", early_stopping=False,
                                          random_state=SEED, **p)


def modelo_catboost(**kw):
    from catboost import CatBoostClassifier
    p = dict(iterations=800, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0)
    p.update(kw)
    return CatBoostClassifier(**p)


def columnas_utiles(X, mask, cols):
    """Quita columnas 100% vacías en las filas de entrenamiento."""
    return [c for c in cols if X.loc[mask, c].notna().any()]


def entrenar(X, y, mask, cols, peso=None, **kw):
    cols = columnas_utiles(X, mask, cols)
    clf = modelo_gbm(**kw).fit(X.loc[mask, cols], y[mask], sample_weight=peso)
    return clf, cols


def predecir(clf, cols, X, mask):
    return clf.predict_proba(X.loc[mask, cols])[:, 1]


def validar(X, y, m, cols, validaciones=VALIDACIONES, **kw):
    """AUC en cada validación temporal (entrena mes t, valida mes t+1)."""
    res = {}
    for t, v in validaciones:
        clf, cc = entrenar(X, y, m == t, cols, **kw)
        res[f"{MESES[t]}->{MESES[v]}"] = roc_auc_score(y[m == v], predecir(clf, cc, X, m == v))
    return res


def tabla_ganancia(y, p, n=10):
    """Por decil de puntaje: tasa de respuesta y % acumulado de clientes que sí tomaron crédito."""
    df = pd.DataFrame({"y": y, "p": p})
    df["decil"] = pd.qcut(df["p"].rank(method="first", ascending=False), n, labels=range(1, n + 1))
    g = df.groupby("decil", observed=True)["y"].agg(clientes="count", positivos="sum")
    g["tasa"] = g["positivos"] / g["clientes"]
    g["captura_acum_%"] = 100 * g["positivos"].cumsum() / g["positivos"].sum()
    g["lift"] = g["tasa"] / df["y"].mean()
    return g.round(3)


def guardar_envio(d, p, nombre):
    """Guarda el CSV en el orden de la plantilla, con 6 decimales."""
    test = d["MES_IDX"].values == 4
    plantilla = pd.read_csv(RUTA_PLANTILLA)
    s = (pd.DataFrame({"ID_REGISTRO": d.loc[test, "ID_REGISTRO"].values, "PROBABILIDAD": p})
         .set_index("ID_REGISTRO").loc[plantilla["ID_REGISTRO"]].reset_index())
    assert len(s) == len(plantilla) and s["PROBABILIDAD"].notna().all()
    ruta = ENVIOS_DIR / f"envio_{nombre}.csv"
    s.to_csv(ruta, index=False, float_format="%.6f")
    return ruta
