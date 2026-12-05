# Data League 2026 · Reto 1 — Los Hipergalácticos

Solución integral y plataforma comercial (**Radar de Crédito**) para la competencia **Data League 2026 — Reto 1: Propensión a tomar crédito de consumo** (métrica oficial: **ROC-AUC**).

---

## Métrica oficial y reproducibilidad exacta

| Pipeline / Artefacto | Métrica reportada | Comando reproducible | Salida principal |
|---|---|---|---|
| **Envío oficial Kaggle (`sub_ranking_lagy_SUBIDO.csv`)** | **Public Kaggle ROC-AUC = `0.725772`** (OOT agosto cliente-disjoint ensemble base = `0.72668`) | `python src/correr_todo.py` (o `python src/correr_todo.py --rapido`) | `submissions/sub_ranking_lagy.csv` + comparación automática vs `sub_ranking_lagy_SUBIDO.csv` |
| **Pipeline tabular de referencia (`reto1_pipeline.py`)** | **Validación temporal GBM:** `jun->jul = 0.73288`, `jul->ago = 0.75818` | `python src/reto1_pipeline.py` | Modelos `.joblib` en `models/` y `submissions/envio_{A..D}.csv` |

> **Nota sobre la métrica de Kaggle (`0.725772`):** Al ejecutar `python src/replicar_sub_ranking.py` (o `src/correr_todo.py`), el código regenera `submissions/sub_ranking_lagy.csv` desde `data/` y lo compara fila por fila contra `submissions/sub_ranking_lagy_SUBIDO.csv` verificando coincidencia exacta (`Spearman > 0.99999` y diferencia máxima `< 1e-4`).

---

## Estructura del repositorio

```text
hipergalacticos_data_league/
├── data/               # Vacía en GitHub (.gitkeep). Colocar aquí train, test y plantilla antes de ejecutar
├── notebooks/          # Análisis exploratorio, selección de variables y pruebas de modelado
├── src/                # Preparación, modelos, ensamble, replicación exacta y MVP Radar de Crédito
├── models/             # Configuración, selección de variables y modelos entrenados (.joblib)
├── outputs/            # Predicciones OOF y test (.npy) para ejecución rápida (--rapido)
├── outputs_ENVIO/      # Respaldo de los .npy del envío final en Kaggle
├── submissions/        # Predicciones generadas y referencia oficial sub_ranking_lagy_SUBIDO.csv
├── resultados_mvp/     # Resumen calibrado del MVP (resumen_mvp.json) y salidas locales del tablero
├── requirements.txt    # Librerías y versiones exactas
└── README.md           # Documentación general e instrucciones paso a paso
```

### Detalle de cada carpeta

- **`data/`**: Intencionalmente vacía en GitHub (`.gitignore` excluye `data/*.csv` y `data/*.xlsx` por confidencialidad de las bases). Antes de correr cualquier script, colocar en esta carpeta:
  - `data/entrenamiento.csv`
  - `data/prueba.csv`
  - `data/plantilla_envio.csv`
- **`notebooks/`**:
  - `01_eda.ipynb`: Análisis exploratorio de calidad de datos, tasas mensuales, valores `'NA'` y distribuciones.
  - `02_seleccion_variables.ipynb`: Ingeniería y selección temporal de variables por bloques e importancia por permutación.
  - `03_modelos.ipynb`: Experimentación con LightGBM temporal y Regresión Logística con WoE (`receta` + ensamble por rangos).
  - `bitacora.md`: Registro de decisiones metodológicas y validación temporal.
- **`src/`**:
  - **Reproducción del envío Kaggle (`0.725772`):**
    - `data_prep.py`: Carga, limpieza unificada (`ENT`/`RCC` blocks), split OOT y validación contra plantilla.
    - `model_lgbm.py`: Variantes LightGBM (`Reg`, `ExtraTrees`, `Lag1_Panel`) y CatBoost con validación cliente-disjoint (`GroupKFold` en `PSEUDO_CLIENT_ID`).
    - `model_xgb.py`: `XGB_Main`, `XGB_Lag1` y `SplineLogistic`.
    - `ensemble.py`: Optimización de pesos en simplex con validación anidada cliente-disjoint.
    - `replicar_sub_ranking.py`: Agrega modelo con etiqueta corregida de julio (`1` mes), modelo `rank_xendcg` y ajuste por `LAG1_TARGET`.
    - `correr_todo.py`: Orquestador end-to-end del envío ganador.
  - **Pipeline tabular de referencia (notebooks):**
    - `utils_reto1.py`: Funciones compartidas de limpieza, historial, WoE, validación temporal y guardado de envíos.
    - `reto1_pipeline.py`: Entrena en segundos los modelos base de referencia, guarda los `.joblib` en `models/` y genera `submissions/envio_{A,B,C,D}.csv`.
  - **MVP "Radar de Crédito" y análisis de negocio:**
    - `verificar_fuga.py`: Análisis empírico de fuga a la competencia (`SOW_ENT` bajo).
    - `preparar_mvp.py` y `preparar_shap.py`: Calibración de probabilidades, backtest de captura en agosto y razones TreeSHAP por cliente.
    - `app.py` / `abrir_app.py`: Aplicación web interactiva en Streamlit.
    - `crear_app.py` / `crear_dashboard.py` (`app_plantilla.html`, `dashboard_plantilla.html`): Generadores del tablero HTML autónomo con calibración logística continua sobre percentiles de agosto, asignación de leads, importación local de nuevos cortes CSV en el navegador y exportación a Excel.
- **`models/`**:
  - Listas seleccionadas (`variables_gbm.txt`, `variables_logit.txt`, `variables_logit_final.txt`, `variables_riesgo_filtro.txt`), tabla `seleccion_variables.csv`, `hiperparametros.json` y modelos serializados (`modelo_gbm_agosto.joblib`, `modelo_gbm_jun_ago.joblib`, `modelo_logit_agosto.joblib`).
- **`requirements.txt`**: Versiones exactas (`==`) probadas en Python 3.12.

---

## Cómo correrlo paso a paso

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2. Colocar los datos en `data/`

Copiar en `data/` los archivos oficiales de la competencia:
- `data/entrenamiento.csv`
- `data/prueba.csv`
- `data/plantilla_envio.csv`

### 3. Reproducir el modelo y métricas exactamente

**Opción A — Reproducción completa del envío en Kaggle (`0.725772`):**

```bash
# Flujo completo desde cero (1/4 a 4/4):
python src/correr_todo.py

# Flujo rápido (~15-20 min usando los .npy del ensamble base en outputs/):
python src/correr_todo.py --rapido
```

Salida verificada: `submissions/sub_ranking_lagy.csv`, comparada automáticamente frente a `submissions/sub_ranking_lagy_SUBIDO.csv`.

**Opción B — Pipeline tabular rápido (`reto1_pipeline.py`, < 1 min):**

```bash
python src/reto1_pipeline.py
```

Imprime `Validación GBM: {'jun->jul': 0.73288, 'jul->ago': 0.75818}`, guarda los modelos entrenados en `models/` y genera `submissions/envio_{A,B,C,D}.csv`.

### 4. Ejecutar el MVP "Radar de Crédito"

```bash
# 1) Generar backtest, calibración y explicabilidad por cliente en resultados_mvp/
python src/preparar_mvp.py

# 2A) Abrir la plataforma HTML autónoma (con asignación de leads, exportación a Excel e importación de nuevos CSV)
python src/crear_app.py

# 2B) Alternativa: lanzar la aplicación interactiva en Streamlit
python src/abrir_app.py
# (o directo: streamlit run src/app.py)
```

---

## Equipo — Los Hipergalácticos

Data League 2026 · Semifinal y Gran Final (Reto 1).
