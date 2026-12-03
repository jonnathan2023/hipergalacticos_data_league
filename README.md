# Data League 2026 — Reto 1: Predicción de Propensión a Crédito de Consumo

> **Rama:** `modelo_daniel` · **Métrica oficial:** `ROC-AUC` · **Entregable final:** `submissions/submission.csv` (`68,248` predicciones validadas)

---

## Resumen Ejecutivo

El **Reto 1** consiste en estimar la probabilidad (`PROBABILIDAD`) de que cada cliente del corte de **septiembre 2025** reciba al menos un desembolso de crédito de consumo en **octubre 2025** en cualquier entidad del sistema financiero (`TARGET = 1`).

| Métrica de Validación (Agosto 2025, 68,514 filas) | Resultado Final (Ensemble) |
|---|---:|
| **ROC-AUC OOT Client-Disjoint** *(clientes no vistos en train, cero fuga)* | **0.72684** (Nested: **0.72682**) |
| **ROC-AUC OOT Estándar** *(corte completo de agosto)* | **0.73390** |
| **Estabilidad Test vs Validación (`KS` Sep vs Ago)** | **0.0287** |

---

## 1. Análisis Exploratorio de Datos (EDA)

Scripts y reportes relacionados: `src/data_prep.py` y `reports/eda_summary.md`.

### 1.1 Estructura Temporal de los Cortes
El dataset se compone de **340,978 registros** distribuidos en 5 cortes mensuales (`FECHA`):

| Corte (`FECHA`) | Conjunto | Filas | `TARGET = 1` | Tasa de Positivos | Qué predice |
|---|---|---:|---:|---:|---|
| `2025-05-31` | Entrenamiento | 67,069 | 12,177 | 18.16% | Desembolso en junio |
| `2025-06-30` | Entrenamiento | 68,622 | 12,497 | 18.21% | Desembolso en julio |
| `2025-07-31` | Entrenamiento (**Pico**) | 68,525 | 19,460 | **28.40%** | Ventana ampliada (ver abajo) |
| `2025-08-31` | **Validación OOT** | 68,514 | 13,267 | 19.36% | Desembolso en septiembre |
| `2025-09-30` | **Prueba (Test)** | 68,248 | — | — | **Desembolso en octubre** |

### 1.2 Hallazgos Críticos (Trampas Evitadas)
1. **El pico de Julio (`28.40%`) y la prohibición de `lag_TARGET`**:
   - Al reconstruir clientes recurrentes entre meses se detectó que `P(y_Ago=1 | y_Jul=1) = 62.58%` frente a `6.05%` si `y_Jul=0` (`AUC = 0.8240`), mientras que en meses normales (`May->Jun`, `Jun->Jul`) el AUC intermensual es apenas `0.558–0.561`.
   - Esto demuestra que el `TARGET` de julio abarca una ventana de desembolso ampliada que se solapa con septiembre.
   - **Decisión**: Se prohibió usar `lag_TARGET` (`y_{t-1}`), ya que habría inflado falsamente el AUC en agosto (`0.824`) y colapsado en septiembre. Sin embargo, el ordenamiento transversal de las variables en julio es limpio, por lo que mantener julio en entrenamiento (con regularización) aporta señal útil.

2. **Panel oculto de clientes recurrentes (~85%)**:
   - Aunque `ID_REGISTRO` se genera aleatorio cada mes (`340,978` valores únicos, `AUC = 0.498`, descartado), **~83.5% de las filas consecutivas y 85.1% del corte de septiembre pertenecen a los mismos clientes** vistos en meses anteriores.
   - **Decisión**: Se construyó `PSEUDO_CLIENT_ID` (hash determinista del perfil estático + cohorte de antigüedad ajustada) para usar `GroupKFold` y evitar que un mismo cliente aparezca simultáneamente en entrenamiento y validación.

3. **Trampa de Drift en `ANTIGÜEDAD_SF` (`KS = 0.1536`)**:
   - ~15.6% de los clientes se encuentran en el tope histórico del sistema financiero (SBS), el cual aumenta `+1` cada mes: `226` (May), `227` (Jun), **`228` (Jul)**, `229` (Ago), `230` (Sep).
   - Un árbol sin control usaría `ANTIGÜEDAD_SF == 228` como un detector del mes de julio (memorizando su tasa de `28.4%`).

4. **Anomalías y unidades**:
   - **26 columnas numéricas** contenían texto literal `"NA"`, y `NIVEL_EDUCATIVO` (`3,957`) / `TIPO_VIVIENDA` (`28`) tenían cadenas vacías `""`.
   - **`AVANCE_MONTO_MAX`**: única columna con valores negativos (`244` en train hasta `-155.22`, `56` en test hasta `-152.47`), asociados a menor propensión (`16.39%` vs `21.05%`).
   - **`PLAZO_MESES_MIN_ORI`**: aunque dice `MESES`, está medido en **días** (mediana `730`), mientras `PLAZO_PROM_MESES_ENT` está en **meses** (mediana `18.5`).

---

## 2. Preprocesamiento y Limpieza (`src/data_prep.py`)

En `clean_base_features()` se aplicó un preprocesamiento idéntico y libre de fugas para train y test:
- **Estandarización de nulos**: Conversión de `"NA"`, `""` y variantes a `NaN` numérico (`float64`) o `"__MISSING__"` en categóricas.
- **Indicadores de nulidad informativos**: Se crearon flags binarios para bloques con alta señal negativa al faltar, como `PROM_INC_RCC_ULT60M` nulo (tasa `3.91%` vs `21.06%`), el bloque de 7 columnas de historial en la entidad (`9.85%` vs `21.06%`), `NRO_DESEMBOLSOS_ENT_ULT60M` (`12.21%`) e `INGRESO` (`16.22%`).
- **Corrección de `ANTIGÜEDAD_SF`**: Se excluyó la columna cruda y se reemplazó por `ANTIGUEDAD_SF_CAPPED = min(x, 225)` (reduciendo el drift `KS(Ago, Sep)` de `0.1536` a `0.0069`) + indicador binario `ANTIGUEDAD_SF_AT_CAP`.
- **Codificación consistente**: Categorías unificadas entre train y test (`pd.Categorical`) y mapas ordinales para `PEOR_CALIFICACION_RCC_ULT12M` y `NIVEL_EDUCATIVO`.

---

## 3. Ingeniería y Selección de Variables

Las variables originales se dividen en historial dentro del banco (`_ENT`) y en todo el sistema financiero SBS (`_RCC`). Los predictores individuales más fuertes fueron `NROENT_DIR_CONSUMO_RCC_3M` (`AUC 0.658`), `NROENT_TOT_RCC` (`0.641`), `MTOUSO_TARJETA_RCC` (`0.635`), `NROENT_USO_TARJ_RCC` (`0.631`) y `SOW_ENT` (inversa, `0.617`).

### 3.1 Nuevas Variables Creadas
- **Saldos históricos implícitos y aceleración**: A partir de `SALDO_STDDEV_ENT_ULT{6,12,24}M / SALDO_COEF_VAR_ENT_ULT{6,12,24}M` se reconstruyó el saldo promedio histórico (`IMPLIED_MEAN_SALDO_6M/12M/24M`) y la razón del saldo vigente actual frente a su promedio (`SALDO_VIG_TO_MEAN_6M`, `SALDO_ACCEL_6M`).
- **Relación Entidad vs Sistema (`_ENT` vs `_RCC`)**: Deuda externa estimada (`SALCAP_TOT_RCC - SALDO_VIGENTE`), discrepancia de participación de deuda (`SOW_DISCREPANCY`), deuda promedio por entidad (`AVG_DEBT_PER_ENTITY`) y consumo no tarjetizado (`NON_CARD_CONSUMO_RCC`).
- **Carga financiera y plazos**: Ratios deuda/ingreso (`DTI_ENT`, `DTI_RCC`, `DTI_EXT`), monto amortizado estimado (`PAID_DOWN_AMOUNT_EST`), spread de tasas (`TASA_SPREAD_ENT`) y conversión de `PLAZO_MESES_MIN_ORI` a meses.
- **Lags de 1 mes sin `TARGET` (`LAG1`)**: Para clientes recurrentes (`PSEUDO_CLIENT_ID`), se calcularon variaciones de 1 mes (`DELTA_1M_*` y `RATIO_1M_*`) únicamente sobre variables predictoras (`SALDO_VIGENTE`, `SOW_ENT`, `SALCAP_TOT_RCC`, `MTOUSO_TARJETA_RCC`, etc.) en el régimen `Jun–Ago -> Sep`.

### 3.2 Selección de Variables y Poda
- Se descartaron variables con ranking discreto dentro de `FECHA` que podían filtrar la tasa del pico de julio.
- **En `src/model_lgbm.py`**: Poda por importancia por permutación en OOT Disjoint de 5 folds (`perm_drop > 5e-6`), reteniendo **`94` variables** en el set principal y **`106` variables** con lags (`+12` deltas/ratios).
- **En `src/model_xgb.py`**: Poda por permutación en 3 folds Disjoint-OOT (`> 0`) y eliminación de colinealidad extrema (`|corr| > 0.995`), reteniendo **`101` variables** en el set principal y **`122` variables** con lags (`+21` deltas/ratios).

---

## 4. Validación, Control de Overfitting y Modelos Entrenados

Para garantizar que los modelos generalicen a octubre y no memoricen clientes ni el pico de julio:
1. **Validación principal**: **5-fold Client-Disjoint OOT en Agosto 2025** (`GroupKFold` por `PSEUDO_CLIENT_ID`: se entrena antes de agosto en 4 folds y se evalúa agosto en el 5.º fold) + **OOT Estándar** (`May–Jul -> Ago`).
2. **Regularización estricta**:
   - **LightGBM (`lgb_reg` / `lgb_et` / `lgb_lag1`)**: `max_depth = 5–6`, `num_leaves = 23–24`, `min_child_samples = 300–500`, `colsample_bytree = 0.50–0.65`, `subsample = 0.75–0.80`, `reg_alpha = 5–10`, `reg_lambda = 40–60`, `learning_rate = 0.035`.
   - **CatBoost (`cb_mj` / `cb_lag1`)**: `depth = 5`, `l2_leaf_reg = 25.0`, `learning_rate = 0.055`, `subsample = 0.8`.
   - **XGBoost (`xgb_main` / `xgb_lag1`, promedio de 3 seeds `[42, 1024, 2025]`)**: `max_depth = 4–5`, `min_child_weight = 350–550`, `colsample_bytree = 0.45`, `subsample = 0.8`, `reg_alpha = 4–5`, `reg_lambda = 80–110`, `learning_rate = 0.03`.
   - **SplineLogistic**: Regresión logística regularizada con `QuantileTransformer` + `SplineTransformer` e interacciones clave para aportar diversidad lineal.

### 4.1 Tabla Comparativa de Resultados

| Modelo / Variante | Features | OOT Disjoint AUC | OOT Estándar AUC | Train AUC | Gap (Train - Disjoint) |
|---|---:|---:|---:|---:|---:|
| `lgb_reg` (LightGBM regularizado) | 94 | 0.72482 | 0.73371 | 0.75918 | +0.0344 |
| `lgb_et` (LightGBM ExtraTrees) | 94 | 0.72468 | 0.73259 | 0.75322 | +0.0285 |
| `lgb_lag1` (LightGBM + lags 1m) | 106 | 0.72603 | 0.73363 | 0.76177 | +0.0357 |
| **Blend LightGBM** (`0.30*reg + 0.20*et + 0.50*lag1`) | — | **0.72657** | **0.73458** | — | — |
| `cb_mj` (CatBoost May–Jul) | 94 | 0.72337 | 0.73051 | 0.75281 | +0.0294 |
| `cb_lag1` (CatBoost + lags 1m) | 106 | 0.72408 | 0.73125 | 0.75769 | +0.0336 |
| **Blend CatBoost** (`0.35*mj + 0.65*lag1`) | — | **0.72490** | **0.73187** | — | — |
| `xgb_main` (XGBoost 3 seeds) | 101 | 0.72357 | 0.73053 | — | — |
| `xgb_lag1` (XGBoost + lags 1m, 3 seeds) | 122 | 0.72444 | 0.73064 | — | — |
| `histgb` (HistGradientBoosting 3 seeds) | 103 | **0.72525** | 0.73104 | — | — |
| `spline_logistic` | — | 0.71985 | 0.72256 | — | — |
| **Ensemble Final (`src/ensemble.py`)** | — | **0.72684** | **0.73390** | — | — |

---

## 5. Ensamble Final y Verificación del Envío (`src/ensemble.py`)

- **Combinación óptima (Nested 5-fold GroupKFold en escala `logit`)**:
  $$\text{logit}(p_{\text{final}}) = 0.67 \cdot \text{logit}(p_{\text{LightGBM}}) + 0.24 \cdot \text{logit}(p_{\text{HistGB}}) + 0.09 \cdot \text{logit}(p_{\text{XGB\_Lag1}})$$
- **Validación de `submissions/submission.csv`**:
  - `68,248` filas de predicción (`68,249` líneas con cabecera `ID_REGISTRO,PROBABILIDAD`), coincidencia exacta fila por fila con `data/plantilla_envio.csv` y `data/prueba.csv`.
  - Cero `NaN` o infinitos; `68,248` probabilidades únicas en `[0.01084, 0.81380]` (`mediana = 0.18809`, `media = 0.21980`, `std = 0.14311`).

---

## 6. Estructura del Proyecto y Cómo Ejecutarlo

```text
hipergalacticos_data_league/
├── data/                    # Datos originales y diccionario.xlsx
├── src/
│   ├── data_prep.py         # Carga, limpieza, corrección de drift y splits OOT
│   ├── model_lgbm.py        # Entrenamiento de LightGBM y CatBoost
│   ├── model_xgb.py         # Entrenamiento de XGBoost y SplineLogistic
│   └── ensemble.py          # Ensamble final y exportación de submission.csv
├── outputs/                 # Predicciones OOF/Test (.npy) y métricas (.json)
├── reports/
│   ├── eda_summary.md       # Auditoría técnica detallada del EDA
│   └── RESUMEN_MODELO.md    # Resumen ejecutivo del modelo
└── submissions/
    └── submission.csv       # Archivo final listo para Kaggle
```

Para reproducir todo el pipeline desde cero (usando Python 3.13):
```powershell
python src/model_lgbm.py
python src/model_xgb.py
python src/ensemble.py
```
