# Bitácora del Proyecto — Data League 2026 (Reto 1)

Resumen consolidado del caso, el objetivo y todo lo aprendido tras los primeros ciclos de modelado (`v1` y `v2`), como punto de partida limpio para diseñar un enfoque nuevo desde cero.

---

## 1. El Caso y el Objetivo Principal

- **Problema:** Propensión de Desembolso Crediticio (`data/diccionario.xlsx`).
- **Objetivo:** Predecir la probabilidad (`PROBABILIDAD`) de que cada cliente vigente al corte **`2025-09-30`** (`68,248` registros en `data/prueba.csv`) desembolse un crédito en el sistema financiero durante **octubre de 2025** (`TARGET = 1`), entregando un CSV alineado 1 a 1 con `ID_REGISTRO` de `data/plantilla_envio.csv`.
- **Métrica oficial:** **ROC-AUC** (importa exclusivamente el ordenamiento relativo de riesgo dentro del corte mensual de evaluación).

### Estructura Real de los Datos
- **`data/entrenamiento.csv` (`272,730` filas × `50` columnas):**
  - `2025-05-31`: `67,069` filas | `TARGET = 18.16%` (31 días)
  - `2025-06-30`: `68,622` filas | `TARGET = 18.21%` (30 días)
  - `2025-07-31`: `68,525` filas | **`TARGET = 28.40%`** (31 días — mes anómalo / campaña)
  - `2025-08-31`: `68,514` filas | `TARGET = 19.36%` (31 días)
- **`data/prueba.csv` (`68,248` filas × `49` columnas):** corte `2025-09-30` (30 días, sin `TARGET`).
- **Naturaleza de panel:** ~81%–86% de clientes reaparecen entre meses consecutivos (`81.11%` Jun en May, `85.26%` Ago en May–Jul, `85.55%` Sep en May–Ago), mientras ~14.5% son clientes nuevos sin registro previo en la ventana.
- **Particularidades físicas detectadas en las variables:**
  - `PLAZO_MESES_MIN_ORI` viene expresado en **días** (~`30.4375` veces los meses).
  - `ANTIGÜEDAD_SF` presenta un tope móvil regulatorio (`225` en mayo que avanza `+1` por mes hasta `229` en septiembre).
  - `AVANCE_MONTO_MAX` admite valores negativos y `PEOR_CALIFICACION_RCC_ULT12M` incluye la categoría `8.SIN CALIFICACION`.
  - A partir de `SALDO_STDDEV_ENT_ULT{6M,12M,24M}` y `SALDO_COEF_VAR_ENT_ULT{6M,12M,24M}` es posible recuperar algebraicamente los saldos promedio históricos (`STDDEV / COEF_VAR`, con correlación `0.9948` en `6M` frente a `SALDO_VIGENTE`).

---

## 2. Qué Hicimos y Qué Resultados Reales Obtuvimos

| Versión | Enfoque | CV Local (`May/Jun/Ago`) | `Ago` OOF | Kaggle Public LB (30%) |
|---|---|---:|---:|---:|
| **`v1` Fase 3** | 1 `LightGBM` tuneado (`99` cols, `w_jul=0.353`) | `0.72589` (`Jun=0.71940`) | `0.72550` | **`0.723969`** |
| **`v1` Fase 4** | Ensamble 6 modelos (`LGBM + LGB_ET + XGB + CatBoost + SplineLogit + MLP`) | `0.72649` (`Jun=0.72001`) | **`0.72647`** | **`0.724021`** |
| **`v2` Dual** | Reconstrucción sin decimales (`floor`) + `Gen (May-Ago)` y `Spec (Jun-Ago)` solo con GBDTs (`LGBM + XGB + CatBoost`) | `0.72662` (`Jun=0.71969`) | `0.72629` | **Bajó frente a `v1`** |

*(Nota: los códigos de `v1` y `v2` quedaron respaldados en el historial de Git hasta el commit `bcc5516` en la rama `yunna`, y se limpiaron del directorio de trabajo para reiniciar desde cero.)*

---

## 3. Qué Aprendimos (Lecciones Clave para el Nuevo Modelo)

1. **No destruir información intrames (`np.floor()` fue un error):**
   - Aunque los decimales (`k/31`) de `MESES_VIG_CREORI_MIN` y `ANTIGUEDAD_PRIMER_DESEM_ENT` diferenciaban meses de 30 vs 31 días en validación adversarial, recortarlos con `floor()` eliminó la señal del día del mes dentro de cada corte (quincena, cierre, fecha de pago).
   - Resultado objetivo: todos los modelos generalistas individuales de `v2` cayeron en `Ago` OOF frente a `v1` (`lgbm`: `0.72550 -> 0.72435`; `xgb`: `0.72595 -> 0.72477`; `catboost`: `0.72502 -> 0.72343`).
2. **No eliminar Mayo ni amplificar el peso relativo de Julio:**
   - Al entrenar los modelos `Spec` (`62%` del peso en recurrentes) solo con `Jun–Ago`, se perdió ~25% de filas limpias (`Mayo = 18.16%`) y el mes anómalo de **Julio (`28.40%`)** ganó demasiado peso relativo dentro de esos modelos.
3. **Evaluar con rigor los OOF de `Jun` y `Ago`, no solo promedios ni un único OOT:**
   - En `v2`, el promedio `clean_mean` subió artificialmente gracias a `Mayo` (`0.73389`), ocultando que **`Junio` (`0.71969` vs `0.72001`) y `Agosto` (`0.72629` vs `0.72647`) ya habían empeorado** respecto a `v1`.
   - **Regla para el siguiente ciclo:** ningún cambio pasa si no mejora simultáneamente los OOF limpios de **`Junio`** y **`Agosto`** (y el OOT temporal limpio).
4. **Menos redundancia y representaciones adaptadas por familia:**
   - Cargar ~100–115 variables altamente colineales (`saldos`, `std`, `cv`, `means`, `tasas`) diluye la selección de cortes en árboles y rompe supuestos en modelos estadísticos/lineales/probabilísticos.
   - Conviene separar vistas por familia (por ejemplo, variables crudas depuradas para árboles vs factores latentes / `PCA` / `Análisis Factorial` / `WoE` para modelos lineales, bayesianos y redes).
5. **La diversidad real de paradigmas sí aporta en Kaggle:**
   - En `v1`, sumar familias no-árbol con baja correlación (`SplineLogit` corr `0.9652`, `MLP` corr `0.9355`) subió el Public LB de `0.723969` a `0.724021`. Quedarse solo con GBDTs (`corr 0.977–0.994` en `v2`) redujo esa complementariedad.
6. **Prácticas anti-*data leakage* que SÍ debemos mantener siempre:**
   - Evaluar `ROC-AUC` **intra-mes** (nunca mezclando `Jul 28.40%` con otros meses).
   - Agrupar por `CLIENT_KEY` reconstruido vía **Union-Find** para los folds de `StratifiedGroupKFold` (`0.16%` de clientes partidos vs `2.65%`), manteniendo `Train` aislado de `Test` en todo ajuste (`fit` de imputers, escaladores, PCA/Factores, WoE o meta-modelos siempre dentro de cada `train_fold`).
