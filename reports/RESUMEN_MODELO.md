# Data League 2026 — Reto 1: Resumen del Proceso EDA, Validación y Modelado

## 1. Objetivo y Métrica
- **Problema**: Predecir la probabilidad (`PROBABILIDAD`) de que cada cliente del corte de **septiembre 2025** (`68,248` filas en `data/prueba.csv`) reciba un desembolso de crédito de consumo en **octubre 2025** en cualquier entidad del sistema financiero (`TARGET = 1`).
- **Métrica oficial**: **ROC-AUC**.
- **Entregable generado y verificado**: `submissions/submission.csv` (`68,248` predicciones alineadas 100% con `data/plantilla_envio.csv`).

---

## 2. Análisis Exploratorio (EDA) y Limpieza (`src/data_prep.py` y `reports/eda_summary.md`)

### 2.1 Estructura Temporal y Hallazgo del Pico de Julio
| Corte (`FECHA`) | Conjunto | Filas | `TARGET = 1` | Tasa |
|---|---|---:|---:|---:|
| `2025-05-31` | Entrenamiento | 67,069 | 12,177 | 18.16% |
| `2025-06-30` | Entrenamiento | 68,622 | 12,497 | 18.21% |
| `2025-07-31` | Entrenamiento (**Pico**) | 68,525 | 19,460 | **28.40%** |
| `2025-08-31` | **Validación OOT** | 68,514 | 13,267 | 19.36% |
| `2025-09-30` | **Prueba (Test)** | 68,248 | — | — |

- **Diagnóstico del pico de julio (28.40%)**: Al reconstruir el panel de clientes recurrentes entre meses se comprobó que `P(y_Ago=1 | y_Jul=1) = 62.58%` vs `6.05%` (`AUC = 0.8240`), mientras que en transiciones normales (`May->Jun`, `Jun->Jul`) el AUC es `0.558–0.561`. Esto indica que el target de julio abarca una ventana ampliada que se solapa con septiembre.
- **Regla anti-fuga**: Se prohibió estrictamente crear `lag_TARGET` (`y_{t-1}`), ya que inflaría falsamente el AUC en agosto (`0.824`) y colapsaría en septiembre. Sin embargo, los rankings transversales de las variables en julio mantienen el mismo signo y buena capacidad predictiva, por lo que conservar julio (calibrando su peso) ayuda al aprendizaje.

### 2.2 Trampa de Drift en `ANTIGÜEDAD_SF` (`KS = 0.1536`)
- ~15.6% de los clientes se encuentran en el tope histórico de la SBS, que avanza `+1` cada mes: `226` (May), `227` (Jun), **`228` (Jul)**, `229` (Ago), `230` (Sep).
- Un árbol sin control usaría `ANTIGÜEDAD_SF == 228` como detector del mes de julio, memorizando el 28.4% de positivos.
- **Solución**: Se reemplazó por `ANTIGUEDAD_SF_CAPPED = min(x, 225)` (`KS = 0.0069`) + indicador binario `ANTIGUEDAD_SF_AT_CAP`.

### 2.3 Limpieza y Anomalías Tratadas
- **Tokens `"NA"` y vacíos**: `26` columnas numéricas tenían texto `"NA"` y `NIVEL_EDUCATIVO` / `TIPO_VIVIENDA` tenían cadenas vacías `""`. Se estandarizaron a `NaN` / `"__MISSING__"` añadiendo indicadores binarios de nulidad (muy informativos: por ejemplo, `PROM_INC_RCC_ULT60M` nulo tiene tasa `3.91%` vs `21.06%`).
- **Valores negativos**: `AVANCE_MONTO_MAX` presenta `244` casos negativos en train (mín. `-155.22`) y `56` en test (mín. `-152.47`), asociados a menor propensión (`16.39%` vs `21.05%`).
- **Unidades**: Se identificó que `PLAZO_MESES_MIN_ORI` está expresado en **días** (mediana `730`), mientras que `PLAZO_PROM_MESES_ENT` está en **meses** (mediana `18.5`).

---

## 3. Estrategia de Validación (Sin Overfitting ni Data Leakage)
Aunque `ID_REGISTRO` es único por fila, **~83.5%–85.1% de los clientes se repiten entre cortes consecutivos** (identificados vía `PSEUDO_CLIENT_ID`). Por ello se implementaron dos métricas complementarias en **Agosto 2025 (`68,514` filas)**:
1. **OOT Client-Disjoint (Agosto)**: Evalúa solo clientes de agosto que **no** están presentes en el entrenamiento previo (o mediante `GroupKFold` por `PSEUDO_CLIENT_ID`), garantizando cero memorización de clientes.
2. **OOT Estándar (Agosto)**: Evalúa los `68,514` registros completos de agosto entrenando con May–Jul.

---

## 4. Ingeniería, Selección de Variables y Modelos Entrenados

### 4.1 Variables más influyentes y Feature Engineering
- **Señales principales (RCC vs ENT)**: `NROENT_DIR_CONSUMO_RCC_3M`, `NROENT_TOT_RCC`, `MTOUSO_TARJETA_RCC`, `NROENT_USO_TARJ_RCC`, `SOW_ENT` (inversa), `PROM_INC_RCC_ULT60M`, `TASA_MAXIMA_ACTUAL_ENT` y `SALDO_CONSUMO_PROM_RCC_ULT3M`.
- **Features creadas**: Ratios y diferencias entre deuda en el sistema vs entidad (`SALCAP_TOT_RCC - SALDO_VIGENTE`), carga financiera (`SALCAP_TOT_RCC / INGRESO`), estructura temporal de volatilidad (`ULT6M / ULT12M / ULT24M / ULT60M`), percentiles dentro de `FECHA` (para neutralizar drift leve en tasas) y **lags de 1 mes solo sobre features (`lag_1`, sin `TARGET`)** para clientes recurrentes.
- **Selección y poda**: Se midió importancia por permutación y ablación sobre OOT Agosto, manteniendo `94`–`106` variables en LightGBM/CatBoost y `101`–`122` en XGBoost, descartando variables redundantes o con drift.

### 4.2 Resultados por Modelo (`outputs/lgbm_metrics.json`, `outputs/xgb_meta.json`, `outputs/ensemble_metrics.json`)

| Modelo / Variante | Features | OOT Disjoint AUC | OOT Estándar AUC | Train AUC | Gap (Train - Disjoint) |
|---|---:|---:|---:|---:|---:|
| `lgb_reg` (LightGBM regularizado) | 94 | 0.72482 | 0.73371 | 0.75918 | +0.0344 |
| `lgb_et` (LightGBM ExtraTrees) | 94 | 0.72468 | 0.73259 | 0.75322 | +0.0285 |
| `lgb_lag1` (LightGBM + lags de features) | 106 | 0.72603 | 0.73363 | 0.76177 | +0.0357 |
| **Blend LightGBM** (`0.30*reg + 0.20*et + 0.50*lag1`) | — | **0.72657** | **0.73458** | — | — |
| `cb_mj` (CatBoost May–Jul) | 94 | 0.72337 | 0.73051 | 0.75281 | +0.0294 |
| `cb_lag1` (CatBoost + lags de features) | 106 | 0.72408 | 0.73125 | 0.75769 | +0.0336 |
| **Blend CatBoost** (`0.35*mj + 0.65*lag1`) | — | **0.72490** | **0.73187** | — | — |
| `xgb_main` (XGBoost, 3 seeds) | 101 | 0.72357 | 0.73053 | — | — |
| `xgb_lag1` (XGBoost + lags de features, 3 seeds) | 122 | 0.72444 | 0.73064 | — | — |
| `spline_logistic` (Modelo lineal/spline) | — | 0.71985 | 0.72256 | — | — |

---

## 5. Ensemble Final y Verificación de Entrega (`src/ensemble.py`)
- **Combinación seleccionada (Nested 5-fold GroupKFold en escala `logit`)**:
  `0.81 * LightGBM + 0.04 * CatBoost + 0.15 * XGBoost_Lag1`
- **Métricas finales del Ensemble**:
  - **OOT Client-Disjoint (Agosto)**: **`0.72668`** (Nested CV: `0.72665`)
  - **OOT Estándar (Agosto)**: **`0.73427`**
  - **Estabilidad Sep vs Ago (`KS`)**: `0.0263`
- **Validación del archivo `submissions/submission.csv`**:
  - Formato válido (`valid=True`, `0` errores), `68,248` filas únicas de predicción (`ID_REGISTRO,PROBABILIDAD`).
  - Rango de probabilidades: `min = 0.01103`, `mediana = 0.18726`, `media = 0.21925`, `max = 0.81753`, `std = 0.14312`.

---

## 6. Estructura del Repositorio y Reproducción
- `src/data_prep.py`: Carga, limpieza base, corrección de `ANTIGÜEDAD_SF` y splits OOT / `PSEUDO_CLIENT_ID`.
- `src/model_lgbm.py`: Entrenamiento y validación de variantes LightGBM y CatBoost.
- `src/model_xgb.py`: Entrenamiento y validación de variantes XGBoost y SplineLogistic.
- `src/ensemble.py`: Ensamble final y generación de `submissions/submission.csv`.
- `reports/eda_summary.md`: Detalle completo del análisis exploratorio y auditoría forense.
- `outputs/`: Predicciones OOF/test (`.npy`) y métricas (`.json`).
- `submissions/submission.csv`: Archivo final listo para subir a Kaggle.

Para re-ejecutar el pipeline completo desde la raíz del repositorio:
```powershell
python src/model_lgbm.py
python src/model_xgb.py
python src/ensemble.py
```
