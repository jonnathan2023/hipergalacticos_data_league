# hipergalacticos_data_league — Data League 2026 (Reto 1)

Documentación completa del flujo de trabajo, auditorías anti-*data leakage*, decisiones metodológicas y resultados obtenidos para el **Reto 1 (Propensión de Desembolso Crediticio)** evaluado con **ROC-AUC**.

---

## 1. Definición del Problema y Estructura de Archivos

- **Objetivo ([data/diccionario.xlsx](data/diccionario.xlsx)):** Predecir la probabilidad (`PROBABILIDAD`) de que cada cliente vigente del corte **`2025-09-30`** (`68,248` registros en `data/prueba.csv`) desembolse un crédito en el sistema financiero durante el mes siguiente (`TARGET = 1`, octubre 2025).
- **Métrica oficial:** **ROC-AUC** (ordenamiento relativo de probabilidades dentro del corte de evaluación).
- **Entregable:** CSV con columnas `ID_REGISTRO,PROBABILIDAD` alineado 1 a 1 con `data/plantilla_envio.csv`.

### Organización del Repositorio

```text
├── README.md                              # Este reporte consolidado del procedimiento
├── data/
│   ├── diccionario.xlsx                   # Definición oficial de TARGET y 49 variables
│   ├── entrenamiento.csv                  # 272,730 filas × 50 cols (May-25 a Ago-25)
│   ├── prueba.csv                         # 68,248 filas × 49 cols (Sep-25, sin TARGET)
│   └── plantilla_envio.csv                # 68,248 filas × 2 cols (ID_REGISTRO, PROBABILIDAD)
└── modelo/
    ├── src/
    │   ├── eda_auditoria.py               # Fase 0: Coherencia con diccionario, nulos, colas y drift KS
    │   ├── eda_multivariado_y_leakage.py  # Fase 0: Isolation Forest (solo Train_Base) y auditoría de fugas
    │   ├── check_hipotesis_negocio.py     # Fase 0: Validación empírica de hipótesis bancarias
    │   ├── preprocess.py                  # Fase 1: Limpieza, CLIENT_KEY, features causales y auditoría
    │   ├── baseline_cv.py                 # Fase 2: Doble CV, ablación por bloques y experimento de pesos
    │   ├── phase3_tune_lgbm.py            # Fase 3: Selección de deltas, Optuna (May-Jul) y Juez Virgen Ago
    │   ├── predict_lgbm_phase3.py         # Envío 1: OOF 4M + Full Refit 5 semillas y validación de entrega
    │   ├── diagnose_lb_gap.py             # Diagnóstico post-envío (KS top 20 y B1 vs deltas)
    │   ├── carta1_features_eval.py        # Prueba controlada: panel 3M, TE OOF y recencia
    │   ├── phase4_train_diverse.py        # Fase 4: LightGBM ExtraTrees, XGBoost, SplineLogit y CatBoost
    │   ├── phase4_train_mlp.py            # Fase 4: Red Neuronal Tabular (MLPClassifier 128-64)
    │   ├── phase4_ensemble.py             # Fase 4: Evaluación Nested CV y ensamble v1
    │   ├── forensic_leakage_audit.py      # Auditoría forense: Adversarial Validation y splits partidos
    │   ├── preprocess_v2.py               # v2: Union-Find CLIENT_KEY + floor calendario + 12 algebraicas
    │   ├── eval_v2_clean.py               # v2: Verificación Adversarial, Split Audit y ablación OOT limpia
    │   ├── exp_v2_pruning_and_families.py # v2: Poda, 8 ratios domain2c y evaluación Dual en Ago virgen
    │   ├── tune_and_verify_v2_dual.py     # v2: Verificación Optuna y Ensamble Dual Tri-Familia en OOT Ago
    │   ├── train_v2_models.py             # v2: Entrenamiento 5-fold + Refit (Gen y Spec Tri-Familia)
    │   ├── eval_v2_gkf_summary.py         # v2: Resumen 4M/3M GroupKFold limpio
    │   └── ensemble_v2_dual.py            # v2: Nested CV con ruteo has_prev_1m y entrega v2 final
    ├── processed/                         # Tablas v1 (.pkl ignorado en Git) y feature_groups (.json)
    ├── processed_v2/                      # Tablas v2 limpias (.pkl ignorado en Git) y feature_groups (.json)
    ├── models/                            # Modelos, OOF y predicciones v1 (.npy / .json)
    ├── models_v2/                         # Modelos, OOF y predicciones v2 (Gen y Spec Tri-Familia)
    ├── reports/                           # Reportes cuantitativos de cada fase y auditoría (.csv / .json)
    └── submissions/
        ├── sub_lgbm_phase3.csv            # Envío 1: LightGBM v1 (Public LB: 0.723969)
        ├── sub_phase4_ensemble.csv        # Envío 2: Ensamble v1 6 arquitecturas (Public LB: 0.724021)
        └── sub_v2_dual_ensemble.csv       # Envío Final v2: Dual Tri-Familia sin fugas (Nested_Tri_Routed_Aligned)
```

---

## 2. Flujo Metodológico End-to-End

```mermaid
flowchart TD
    F0["Fase 0: EDA + Auditoría de Diccionario y Fugas<br/>(Train_Base May-Jul | Val_OOT Ago | Test Sep)"] --> F1["Fase 1: Preprocesamiento Causal<br/>(CLIENT_KEY sin colisiones + 55 features nuevas + Auditoría KS)"]
    F1 --> F2["Fase 2: Doble Validación + Ablación + Pesos<br/>(GroupKFold intra-mes + OOT Jun/Ago con LightGBM base)"]
    F2 --> F3["Fase 3: Tuning Acotado con Optuna sobre May-Jul<br/>(Early stopping May+Jun, Agosto guardado como Juez Virgen)"]
    F3 --> S1["Envío 1: LightGBM Full Refit 4M (5 semillas)<br/>sub_lgbm_phase3.csv (LB: 0.723969)"]
    S1 --> C1["Carta 1: Auditoría de trayectoria 3M, TE OOF y Recencia<br/>(Descartadas por fuga en d2_* o nula ganancia)"]
    C1 --> F4["Fase 4: 6 Arquitecturas Diversas + Ensamble Pesos Fijos<br/>(LGBM, LGB_ET, XGBoost, CatBoost, SplineLogit, MLP)"]
    F4 --> S2["Envío 2: sub_phase4_ensemble.csv<br/>(4M clean CV: 0.72649 | Public LB: 0.724021)"]
    S2 --> AF["Auditoría Forense Profunda<br/>(Detecta fuga 30/31d, NaNs de Mayo en d1_* y 2,514 splits partidos)"]
    AF --> V2["Reconstrucción v2 Sin Fugas<br/>(Union-Find CLIENT_KEY + floor fechas + 12 algebraicas + 8 domain2c)"]
    V2 --> S3["Envío Final v2: sub_v2_dual_ensemble.csv<br/>(Dual Tri-Familia Gen+Spec | clean CV: 0.72662 | OOT Ago: 0.73045)"]
```

### Principios Rectores Anti-*Data Leakage*
1. **Aislamiento de estadísticas:** Ningún cálculo agregado (medianas, árboles de aislamiento, umbrales de percentiles, escaladores o parámetros) usó datos de `Test (Sep)`. En `Test` no se calculan rankings ni z-scores sobre el propio lote de prueba.
2. **Separación estricta de cliente (`CLIENT_KEY` Union-Find):** El mismo cliente reaparece mes a mes (`81.11%` Jun en May, `85.26%` Ago en May–Jul, `85.55%` Sep en May–Ago). En v2, la agrupación se construye solo sobre `Train` con Union-Find (`0` colisiones intra-mes, reduciendo splits rotos a `0.1637%`) para garantizar separación real en `StratifiedGroupKFold`.
3. **Neutralidad temporal y simetría de nulos:** Se eliminaron codificaciones de mes de `30 vs 31` días mediante `np.floor()` (`Adv AUC Ago vs Sep`: `0.64173 -> 0.56529`) y se aislaron los deltas `d1_*` del mes de Mayo (`Adv AUC May vs Jun-Ago`: `0.98333 -> 0.67118`) entrenando especialistas solo en `Jun–Ago`.
4. **Métrica intra-mes sin mezcla de tasas base:** Nunca se calcula un único `ROC-AUC` mezclando meses (donde el pico de julio `28.40%` inflaría la métrica). El `ROC-AUC` siempre se evalúa **dentro de cada mes por separado**.
5. **Preservación de un "Juez Virgen" (`Agosto`):** Toda selección de features, poda e hiperparámetros (`Optuna`) ocurre sobre `May–Jul` (y `OOT_Jun`), dejando `Agosto` intacto para verificar generalización real al final.

---

## 3. Fase 0 — Diagnóstico, Coherencia con el Diccionario y Hallazgos Críticos

Scripts: `modelo/src/eda_auditoria.py`, `modelo/src/eda_multivariado_y_leakage.py`, `modelo/src/check_hipotesis_negocio.py`.

### 3.1 Estructura Temporal y la Trampa de Julio
| Corte (`FECHA`) | Uso en EDA / Tuning | Filas | Positivos (`TARGET = 1`) | Tasa |
|---|---|---:|---:|---:|
| `2025-05-31` | `Train_Base` | 67,069 | 12,177 | 18.16% |
| `2025-06-30` | `Train_Base` (y referencia limpia `OOT Jun`) | 68,622 | 12,497 | 18.21% |
| `2025-07-31` | `Train_Base` (**Mes pico anómalo**) | 68,525 | 19,460 | **28.40%** |
| `2025-08-31` | `Val_OOT` (**Juez Virgen** en Fase 3) | 68,514 | 13,267 | 19.36% |
| `2025-09-30` | `Test` (`prueba.csv`) | 68,248 | — | — |

- **Anomalía `Jul -> Ago`:** Al vincular clientes consecutivos, en transiciones normales (`May -> Jun` y `Jun -> Jul`) la correlación entre `TARGET_{t-1}` y `TARGET_t` es `0.1740` y `0.1876`; en cambio, en `Jul -> Ago` salta a **`0.6193`** (`P(y_Ago=1 | y_Jul=1) = 62.54%` vs `6.05%` si `y_Jul=0`), tanto en clientes con tarjeta (`65.61%` vs `6.62%`) como sin tarjeta (`58.62%` vs `5.89%`).
- **Consecuencia:** Se prohibió usar `lag_TARGET` dentro de los árboles (inflaría agosto falsamente y fallaría en septiembre) y se demostró la necesidad de atenuar el peso de julio (`w_jul`).

### 3.2 Auditoría contra `diccionario.xlsx`
- **Esquema:** `49/49` columnas del diccionario presentes en `entrenamiento.csv` (más `ID_REGISTRO`) y `48/49` en `prueba.csv` (sin `TARGET`). `ID_REGISTRO` coincide 1 a 1 en orden exacto con `plantilla_envio.csv` y no presenta fuga (`corr = -0.0027` en `Train_Base`, `-0.0015` en `Val_OOT`). El diccionario menciona 6 cortes (`may-25 a oct-25`), mientras los datos públicos incluyen 5 (`may-25 a sep-25`).
- **Inconsistencia de unidades detectada:** `PLAZO_MESES_MIN_ORI` viene expresado en **días** (mediana `730`, ~`31.8x` respecto a `PLAZO_PROM_MESES_ENT` con mediana `18.53` meses) en ~`99.77%` de filas.
- **Fuga temporal en `ANTIGÜEDAD_SF` (`KS = 0.1577` Train vs Test):** ~15.5% de clientes se encuentran en el tope histórico SBS, que avanza `+1` por mes (`226` May -> `227` Jun -> `228` Jul -> `229` Ago -> `230` Sep). Sin corrección, los árboles identifican el mes de julio (`228`) y ven un valor inédito (`230`) en Test.
- **Drift real en tasas de interés:** `TASA_MAXIMA_ACTUAL_ENT` (`KS = 0.0679` Train_Base vs Test, `0.0176` Val_OOT vs Test) y `TASA_MAX_ENT` (`KS = 0.0674` vs `0.0182`) muestran tendencia creciente mes a mes.
- **Entidad confirmada como CMAC:** `SOW_ENT > SALDO_CMAC_ENTRE_SALDOTOT` tiene **`0` casos** en todos los splits. Además, `SOW_ENT` difiere en mediana ~`6.2–6.3` puntos porcentuales respecto a `(SALDO_VIGENTE / SALCAP_TOT_RCC) * 100` (diferencia entre saldo contable interno y saldo capital reportado en RCC).
- **Señales válidas que no deben eliminarse:**
  - `AVANCE_MONTO_MAX < 0`: `172` en Train_Base, `72` en Val_OOT, `56` en Test (advertido en diccionario; se conserva + bandera).
  - `ANTIGUEDAD_PRIMER_DESEM_ENT > ANTIGÜEDAD_SF`: ~`12.3%` estable en los 3 splits (ventana histórica RCC).
  - `NROENT_DIR_CONSUMO_RCC_3M > NROENT_TOT_RCC`: `3.13%`–`3.62%` (cancelación reciente en los últimos 3 meses).
  - `PEOR_CALIFICACION_RCC_ULT12M`: aparece `8.SIN CALIFICACION` (`4 / 1 / 1` filas) además de las 5 listadas.
- **Datos faltantes (`< 1.3%`, altamente informativos):**
  - `PROM_INC_RCC_ULT60M` nulo (`217 / 64 / 63`): tasa `TARGET` cae a **`3.69%`** en Train_Base y **`4.69%`** en Val_OOT (vs `~21.6%` / `19.4%`).
  - Bloque simultáneo de 7 variables de desembolso de la entidad (`229 / 45 / 37`): tasa **`8.30%`** en Train_Base.
  - `INGRESO` (`1,188 / 359 / 354`), `NIVEL_EDUCATIVO` (`2,297 / 822 / 838`), `NRO_DESEMBOLSOS_ENT_ULT60M` (`1,125 / 316 / 293`). Los productos sin tenencia (tarjetas, convenios) no vienen nulos sino en **`0`** (`70.8%` y `64.8%` ceros).

### 3.3 Outliers Multivariados (Isolation Forest sin Supuesto de Normalidad) y Verificación de Hipótesis de Negocio
- **Isolation Forest** (`150` árboles, ajustado **solo en `Train_Base`**): en el subespacio financiero de 10 variables, el top 1% anómalo (`>= p99` de Train) mantiene proporción idéntica en `Train_Base` (`1.000%`), `Val_OOT` (`1.047%`) y `Test` (`1.059%`), con **el doble de propensión a desembolsar** (`44.10%` vs `21.38%` en Train_Base; `39.33%` vs `19.15%` en Val_OOT futuro). Conclusión: no borrar outliers multivariados.
- **Verificación de hipótesis bancarias (`check_hipotesis_negocio.py`):**
  - *Confirmadas:* menor `SOW_ENT` (`10.88%` en exclusivos `100%` vs `29.74%` en `<= 20%`), re-tanqueo (`MESES_PENDIENTES_MAX <= 3` -> `28.22%`), hábito (`NRO_DESEMBOLSOS_ENT_ULT60M > 10` -> `34.16%`), tasas altas (`> 35%` -> `26.3%–27.6%`), curva en U invertida de `EDAD` (pico `26–35` años: `24.57%`).
  - *Desmentidas por los datos:* no existe "U invertida" en `NROENT_TOT_RCC` (`10.55%` con 1 entidad hasta `49.47%` con 7+) ni en `SALCAP_TOT_RCC / INGRESO` (`18.90%` hasta `35.24%` en `>30.6x`), y la mora/calificación histórica (`PEOR_ATRASO_RCC > 90` -> `22.22%` Train / `25.37%` Val; `4.EN PERDIDA` -> `21.68%` / `18.96%`) no anula los desembolsos en la base.

---

## 4. Fase 1 — Preprocesamiento, `CLIENT_KEY` y Auditoría Pre-Modelado

Script: `modelo/src/preprocess.py` | Salidas: `modelo/processed/train_processed.pkl`, `test_processed.pkl`, `modelo/reports/preprocess_feature_audit.csv`.

1. **Reconstrucción de `CLIENT_KEY`:**
   - Llave base `K1` (`GENERO | INGRESO | origen_SF | origen_desem`, `337,716` filas) + desambiguación `K2` (`ESTADO_CIVIL | TIPO_VIVIENDA | PLAZO_MESES_MIN_ORI`, `1,335` filas) + fallback único por `ID_REGISTRO` (`1,927` filas).
   - Resultado: **`110,434` clientes únicos**, **`0` colisiones dentro del mismo mes**, y validación física en `57,940` pares `Jul -> Ago` con **`99.9948%`** de coherencia en `EDAD` y **`99.9965%`** en `NRO_MESES_ACTIVO_ENT_ULT60M`.
2. **Ingeniería de `55` nuevas variables (`100` totales junto con `45` base limpias):**
   - `hygiene_new` (`15`): banderas de nulidad (`miss_*`), `PLAZO_MIN_ORI_MESES = PLAZO_MESES_MIN_ORI / 30.4375`, `ANTIGUEDAD_SF_CAPPED = min(x, 225)` + `ANTIGUEDAD_SF_AT_CAP` (bajó `KS` hacia Test de `0.1577` a **`0.0109`**), `es_avance_negativo`, ordinal RCC y banderas de producto.
   - `block1_financial` (`16`): `DEUDA_EXT_RCC`, `DEUDA_EXT_POR_ENT`, cargas sobre `INGRESO` (`SALCAP`, `SALDO_VIG`, `TARJETA`, `CUOTA_EST_MENSUAL`), shares de deuda (`TARJETA`, `CONVENIO`, `CONSUMO3M`), `ES_EXCLUSIVO_SOW100`, `ES_SOLO_CMAC`, `DEUDA_NO_CMAC_EST`, `DIFF_SOW_VS_SALDO_RATIO`, `DIFF_SALDO_CONT_VS_RCC_ENT`.
   - `block2_cycle` (`13`): spreads de tasas, `GAP_AVANCE_CUO_MONTO`, `RATIO_VIG_PLAZO_ORI`, `PROX_FIN_CREDITO_3M`, `DESEM_POR_PRODUCTO`, `FREQ_DESEM_ANUAL`, `CANCELO_ENT_DIR_3M`, `DIFF_ANTIG_ENT_SF`, aceleración `6M/24M` (`STD` y `CV`), `MIGRACION_CMAC_3M`.
   - `block3_panel_deltas` (`11`): deltas causales `t` vs `t-1` (solo hacia atrás, sin `TARGET`) en saldos, tarjetas, entidades RCC, `SOW_ENT`, desembolsos, `RATIOSALDO_RCC_3M` y tasa.
3. **Auditoría previa al modelado:**
   - **Cero infinitos** (`inf_columns = {}`).
   - Top señales nuevas estables entre `Train_Base` y `Val_OOT` (con `KS < 0.021` hacia Test): `tiene_tarjeta_rcc` (`+0.233 / +0.212`), `TARJETA_SOBRE_INGRESO` (`+0.184 / +0.175`), `ES_EXCLUSIVO_SOW100` (`-0.179 / -0.164`), `TARJETA_SHARE_DEUDA` (`+0.175 / +0.165`), `DEUDA_EXT_RCC` (`+0.136 / +0.125`), `CUOTA_SOBRE_INGRESO` (`-0.088 / -0.091`).
   - **Fuga evitada antes de modelar:** `has_prev_1m` presentó `KS = 0.2748` e invirtió signo (`+0.0345` en Train vs `-0.0253` en Val) porque Mayo (`2025-05-31`) es el corte inicial y tiene `0%` de historial previo (`45.19%` de nulos en `d1_*` en `Train_Base` vs `15.4%` en `Val` y `17.7%` en `Test`). Se eliminó `has_prev_1m` de inmediato.

---

## 5. Fase 2 — Validación Cruzada, Ablación por Bloques y Pesos (`LightGBM` Base)

Script: `modelo/src/baseline_cv.py` | Salidas: `modelo/reports/baseline_cv_summary.csv`, `baseline_cv_results.json`.

### 5.1 Ablación por Bloques de Variables (`sample_weight = 1.0`)
| Experimento | Cols | `GKF_clean` (May/Jun/Ago) | `GKF Jun` | `GKF Ago` | `OOT Jun` | `OOT Ago (Disjoint)` | Brecha (`Train - Val`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_base_clean` | 60 | 0.72199 | 0.71416 | 0.72147 | 0.71346 | 0.68554 | 0.04630 |
| `B1_plus_fin_cycle` | 89 | 0.72417 | 0.71669 | 0.72385 | **0.71479** | **0.69034** | **0.04247** |
| `B2_plus_iforest_fold` | 91 | 0.72419 | 0.71677 | 0.72323 | 0.71467 | 0.68962 | **0.04242** |
| `B3_plus_panel_deltas` | 99 | 0.72462 | 0.71762 | 0.72451 | **0.71479** | 0.68633 | 0.04580 |
| `B4_all_blocks` | 101 | **0.72465** | **0.71775** | **0.72473** | 0.71467 | 0.68712 | 0.04743 |

- **`B1` (financieras + ciclo)** aportó `+0.00218` en `GKF_clean` y `+0.00480` en `OOT Ago Disjoint`, reduciendo la brecha de sobreajuste (`0.04630 -> 0.04247`), con **9 features propias** en el Top 20 de ganancia.
- `IsolationForest` por fold (`B2`) no aportó ganancia práctica adicional a `LightGBM` (`+0.00002`), por lo que se descartó para mantener simplicidad.
- Los deltas `d1_*` (`B3`) subieron `GKF_clean` a `0.72462`, reservándose su validación estricta para la Fase 3.

### 5.2 Experimento de Pesos (`sample_weight`, sobre `B2` de 91 cols)
| Configuración de pesos | `GKF_clean` | `GKF Ago` | `OOT Jun` | `OOT Ago (completo)` | `OOT Ago (Disj)` | Brecha (`Train - Val`) |
|---|---:|---:|---:|---:|---:|---:|
| `W_unif_pos1.0` | 0.72419 | 0.72323 | 0.71467 | 0.75326 | **0.68962** | 0.04242 |
| `W_pos1.5` (clase `1` × 1.5) | 0.72398 | 0.72296 | **0.71494** | 0.75365 | 0.68787 | 0.04623 |
| `W_pos2.0` (clase `1` × 2.0) | 0.72400 | 0.72300 | 0.71460 | **0.75486** | 0.69021 | 0.04936 |
| `W_pos3.75_bal` (balanceo total) | 0.72435 | 0.72338 | 0.71377 | 0.75379 | 0.68545 | 0.04586 |
| **`W_jul0.50_pos1.0` (Julio 50%)** | **0.72442** | **0.72345** | 0.71467 | 0.74130 | 0.68785 | **0.04094** |
| `W_jul0.25_pos1.0` (Julio 25%) | 0.72403 | 0.72287 | 0.71467 | 0.73087 | 0.68467 | **0.03662** |
| `W_jul0.00_drop_jul` (sin Julio) | 0.72396 | 0.72294 | 0.71467 | 0.72177 | 0.68734 | 0.03799 |

- **Balanceo por clase (`1` vs `0`):** incrementar `pos_weight_mult` (`1.5 / 2.0 / 3.75`) elevó la brecha de memorización (`0.04242 -> 0.04623–0.04936`) y empeoró `OOT Jun` / `Disjoint` en `3.75`. Para `ROC-AUC` con ~21% de positivos, se mantuvo **`1.0`**.
- **Peso temporal (`w_jul`):** al bajar el peso de julio (`1.00 -> 0.50 -> 0.25 -> 0.00`), `OOT Ago (completo)` cayó de `0.75326` a `0.72177` (demostrando que el `0.753` provenía de memorizar clientes de julio con la anomalía `0.62`), mientras que en **`GKF_clean` (cero clientes repetidos)** atenuar julio a **`0.50`** logró el **mejor score (`0.72442`)** y menor sobreajuste (`0.04094`).

---

## 6. Fase 3 — Ajuste Acotado con `Optuna` y Auditoría contra Juez Virgen (`Agosto`)

Script: `modelo/src/phase3_tune_lgbm.py` | Salidas: `modelo/reports/phase3_tune_results.json`, `modelo/models/lgbm_phase3_config.json`.

1. **Comparación de deltas exclusivamente sobre `Train_Base (May–Jul)` (`w_jul = 0.50`):**
   - `B1_puro` (`89` cols): `MayJun_AUC = 0.72479` (`May = 0.73227`, `Jun = 0.71731`)
   - `B1_plus_5_core_deltas` (`94` cols): `MayJun_AUC = 0.72414`
   - **`B1_plus_10_deltas` (`99` cols):** **`MayJun_AUC = 0.72493`** (`May = 0.73195`, **`Jun = 0.71791`**) -> seleccionado.
   *(Nota metodológica: se descartó podar columnas por importancia de permutación para evitar sesgo de selección y confusión entre variables colineales; la selección fue por bloque lógico sobre `May–Jul`, dejando `Agosto` intacto.)*
2. **Búsqueda `Optuna` (20 trials, 3-fold `GKF` sobre `May–Jul` + validación 5-fold con `lr = 0.025`):**
   - Parada temprana nativa en C++ evaluada **solo sobre filas de `May + Jun`** (tasa base ~`18.2%`, cero sesgo de julio).
   - `Baseline_Phase2` (`5-fold May–Jul`): `MayJun_5F = 0.72503` (`Jun = 0.71812`, `Gap = 0.05431`).
   - **`optuna_top1_t13_lr025`:** **`MayJun_5F = 0.72578`** (`May = 0.73241`, **`Jun = 0.71915`**), **`Gap = 0.04680`**.
   - Hiperparámetros ganadores: `learning_rate = 0.025`, `max_depth = 6`, `num_leaves = 33`, `min_child_samples = 239`, `subsample = 0.7180`, `colsample_bytree = 0.6693`, `reg_alpha = 1.7399`, `reg_lambda = 25.6041`, `min_split_gain = 0.3774`, `w_jul = 0.353`.
3. **Auditoría final en Juez Virgen (`Agosto`) y `GKF` de 4 meses (promedio de 3 semillas: `42, 1024, 2026`):**

| Métrica (3 semillas) | `Baseline_Phase2` | **`LightGBM Tuneado`** | Diferencia |
|---|---:|---:|---:|
| **`4M GKF clean` (May/Jun/Ago sin repetir cliente)** | `0.72511` | **`0.72596`** | **`+0.00085`** |
| `4M GKF Jun` / `4M GKF Ago` | `0.71871` / `0.72448` | **`0.71953`** / **`0.72549`** | `+0.00082` / `+0.00101` |
| **Brecha `Train - Val` (`4M GKF`)** | `0.04510` | **`0.04084`** | **`-0.00426`** (menos sobreajuste) |
| `OOT Jun` (`May -> Jun`, árboles fijos) | `0.71573` | **`0.71576`** | `+0.00003` |
| `Juez Virgen Ago` — 5-fold Bagging (`All` / `Disj`) | `0.72994` / `0.68861` | `0.72858` / **`0.68936`** | `-0.00136` / `+0.00075` |
| **`Juez Virgen Ago` — Full Refit** (`All` / `Disj`) | `0.72981` / `0.68775` | `0.72899` / **`0.68954`** | `-0.00082` / **`+0.00179`** |

- El **Full Refit** (entrenar sobre el 100% de los meses con número fijo de árboles `1.1 × median_best_iter`) superó al bagging de folds tanto en `Ago` completo (`0.72899` vs `0.72858`) como en clientes nuevos `Disjoint` (`0.68954` vs `0.68936`).
- Top 5 variables por `gain` del modelo tuneado: `MTOUSO_TARJETA_RCC`, `NROENT_DIR_CONSUMO_RCC_3M`, `PROM_INC_RCC_ULT60M`, `TARJETA_SOBRE_INGRESO`, `TARJETA_SHARE_DEUDA` (con `d1_MTOUSO_TARJETA_RCC` en Top 13 y cero variables detectoras de mes).

---

## 7. Primer Envío Verificado (`sub_lgbm_phase3.csv`)

Script: `modelo/src/predict_lgbm_phase3.py` | Reporte: `modelo/reports/sub_lgbm_phase3_report.json`.

1. **Calibración en 4 meses (`StratifiedGroupKFold` `May–Ago`):**
   - `oof_4m_clean_mean_auc = 0.72589` (`May = 0.73276`, `Jun = 0.71940`, `Jul = 0.74451`, `Ago = 0.72550`).
   - `median_best_iter_4m = 717` -> **`refit_trees_used = 789`**.
   - Se guardaron `modelo/models/oof_lgbm_phase3.npy` y `test_lgbm_phase3.npy`.
2. **Full Refit 100% (`272,730` filas, `w_jul = 0.353`) con 5 semillas (`42, 1024, 2026, 777, 999`):**
   - Media predicha en Test por semilla: `0.20213`, `0.20206`, `0.20209`, `0.20210`, `0.20202`.
3. **Validación del archivo `modelo/submissions/sub_lgbm_phase3.csv`:**
   - `68,248` filas exactas, orden e IDs idénticos a `data/plantilla_envio.csv`, `0` NaNs, `0` infinitos.
   - Estadísticos en `Test (Sep)`: `min = 0.010858`, `p10 = 0.058686`, `p50 = 0.170605`, `mean = 0.202081`, `p90 = 0.392671`, `max = 0.847842`, `std = 0.134947`.
   - **Estabilidad `KS` (predicciones `Test Sep` vs `OOF Ago`):** **`0.00556`**.

---

## 8. Diagnóstico Post-Envío 1 y Pruebas de Mejora (Carta 1)

El envío `sub_lgbm_phase3.csv` (un único modelo `LightGBM`) obtuvo **`0.723969`** en el Public LB (30% de septiembre). Antes de entrenar otras familias, auditamos dos frentes sin tocar `prueba.csv`:

1. **Verificación de drift y bloques (`modelo/src/diagnose_lb_gap.py`):**
   - Todas las Top 20 variables mantienen `KS(Ago vs Sep)` entre `0.0011` y `0.0120`.
   - En `4M GKF` con hiperparámetros tuneados: `B1_puro (89 cols)` obtuvo `0.72539` (`Ago = 0.72434`), `B1_7d_stable (96 cols)` obtuvo `0.72568` (`Ago = 0.72512`) y **`B1_10d (99 cols)`** mantuvo **`0.72589`** (`Ago = 0.72550`), confirmando que los 10 deltas suman señal real.
2. **Evaluación controlada de nuevas familias de features (`modelo/src/carta1_features_eval.py`, `lr = 0.04`):**

| Experimento | Cols | `GKF_clean` | `Junio` | `Agosto` | `OOT Ago` (`Disj`) | Decisión |
|---|---:|---:|---:|---:|---:|---|
| **`C0_ref_99cols` (base actual)** | **99** | **0.72555** | 0.71909 | **0.72536** | **0.72799** (`0.68765`) | **Conservada** |
| `C1_plus_panel3m` (trayectoria 2–3M) | 120 | 0.72584 | 0.71986 | 0.72517 | **0.71942** (`0.68743`) | **Descartada:** `d2_*` es nulo en May–Jun y delata a Julio en `OOT Ago` (`-0.00857`). |
| `C2_plus_TE_OOF` (nested `GroupKFold`) | 104 | 0.72554 | 0.71946 | 0.72503 | 0.72814 (`0.68745`) | **Descartada:** empate plano, no aporta sobre LightGBM nativo. |
| `C3_plus_panel3m_and_TE` | 125 | 0.72533 | 0.71924 | 0.72452 | 0.71924 (`0.68932`) | **Descartada.** |
| `C4_ref_recency_ago` (`May=0.8`, `Ago=1.3`) | 99 | 0.72512 | 0.71870 | 0.72502 | 0.72780 (`0.68757`) | **Descartada:** redujo ambas métricas limpias. |

*(También se descartó usar `lag_TARGET` para evitar cualquier riesgo de cambio de régimen entre meses.)*

---

## 9. Fase 4 — Modelos Diversos y Ensamble Final (`sub_phase4_ensemble.csv`)

Scripts: `modelo/src/phase4_train_diverse.py`, `modelo/src/phase4_train_mlp.py`, `modelo/src/phase4_ensemble.py` | Reporte: `modelo/reports/phase4_ensemble_report.json`.

Sobre **exactamente los mismos 5 folds (`StratifiedGroupKFold` por `CLIENT_KEY`)** y manteniendo `w_jul = 0.353`, parada temprana limpia solo sobre `May/Jun/Ago` y `Full Refit` 100% multi-semilla para `Test` (ajustando cualquier escalador/cuantil exclusivamente dentro de cada `train_fold`):

### 9.1 Desempeño Individual y Diversidad (Correlación de Rangos vs `LightGBM`)
| Modelo | Familia / Arquitectura | `clean_mean` (4M) | `Junio` | `Agosto` | Corr. vs `lgbm_phase3` |
|---|---|---:|---:|---:|---:|
| **`lgbm_phase3`** | LightGBM GBDT (`depth=6, leaves=33`, 5 seeds) | `0.72589` | `0.71940` | `0.72550` | `1.0000` |
| **`xgb`** | XGBoost `hist` (`depth=5`, 3 seeds) | `0.72584` | `0.71916` | **`0.72595`** | `0.9946` |
| **`lgb_et`** | LightGBM `extra_trees=True` (`depth=7`, 3 seeds) | `0.72557` | `0.71929` | **`0.72559`** | `0.9892` |
| **`catboost`** | CatBoost simétrico (`depth=6`, 2 seeds) | `0.72478` | `0.71814` | `0.72502` | `0.9873` |
| **`spline_logit`** | Quantile + Splines + Regresión Logística | `0.72170` | `0.71566` | `0.72151` | `0.9652` |
| **`mlp`** | Red Neuronal Tabular (`128-64`, `alpha=0.05`, 3 seeds) | `0.71569` | `0.70942` | `0.71437` | **`0.9355`** |

### 9.2 Comparación de Ensambles (`Nested CV` vs Pesos Fijos Simétricos)
| Ensamble | `clean_mean` | `Mayo` | `Junio` | `Agosto` | Notas |
|---|---:|---:|---:|---:|---|
| `lgbm_phase3` solo | `0.72589` | `0.73276` | `0.71940` | `0.72550` | Referencia Envío 1 |
| `Eq_Rank_Trees` (25% × 4 árboles) | `0.72640` | `0.73291` | `0.71987` | `0.72643` | Sin pesos aprendidos |
| `Eq_Logit_Trees` (25% × 4 árboles) | `0.72641` | `0.73292` | `0.71987` | `0.72643` | Sin pesos aprendidos |
| `Fixed_95Trees_05Spline_Logit` | `0.72645` | `0.73295` | `0.71994` | **`0.72647`** | 5 modelos, pesos fijos |
| `Nested_Reg_Rank_All` (6 modelos) | `0.72646` | `0.73294` | `0.72001` | `0.72642` | Pesos Nested CV |
| `Nested_Reg_Logit_All` (6 modelos) | `0.72649` | `0.73298` | **`0.72007`** | `0.72642` | Pesos Nested CV |
| **`Fixed_90Trees_05MLP_05Spline_Logit`** | **`0.72649`** | **`0.73300`** | **`0.72001`** | **`0.72647`** | **Elegido: pesos fijos (`0.225` × 4 árboles + `0.05` `mlp` + `0.05` `spline`), cero sobreajuste de pesos** |

### 9.3 Validación del Entregable Final (`modelo/submissions/sub_phase4_ensemble.csv`)
- **Integridad:** `68,248` filas exactas, orden e `ID_REGISTRO` idénticos a `data/plantilla_envio.csv`, `0` NaNs, `0` infinitos.
- **Estadísticos en `Test (Sep)`:** `min = 0.014794`, `p50 = 0.170222`, `mean = 0.201577`, `max = 0.870184`, `std = 0.133621`.
- **Consistencia (`KS` vs `sub_lgbm_phase3.csv`):** `0.00690`.

---

## 10. Reproducción Completa

### Requisitos e Instalación
- Python 3.12 con `pandas==2.3.0`, `numpy==2.3.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `lightgbm==4.7.0`, `optuna==5.1.0`, `xgboost==3.4.1`, `catboost==1.2.10`.

### Ejecución Completa en Orden
```powershell
python "modelo/src/eda_auditoria.py"
python "modelo/src/eda_multivariado_y_leakage.py"
python "modelo/src/check_hipotesis_negocio.py"
python "modelo/src/preprocess.py"
python -u "modelo/src/baseline_cv.py"
python -u "modelo/src/phase3_tune_lgbm.py"
python -u "modelo/src/predict_lgbm_phase3.py"
python -u "modelo/src/phase4_train_diverse.py" --models lgb_et xgb spline_logit catboost
python -u "modelo/src/phase4_train_mlp.py"
python -u "modelo/src/phase4_ensemble.py"
```

---

## 11. Auditoría Forense, Reconstrucción v2 Sin Fugas y Ensamble Dual Tri-Familia (`sub_v2_dual_ensemble.csv`)

Tras obtener `0.723969` (`sub_lgbm_phase3.csv`) y `0.724021` (`sub_phase4_ensemble.csv`) en el Public LB, ejecutamos una auditoría forense profunda (`modelo/src/forensic_leakage_audit.py` -> `modelo/reports/forensic_leakage_audit.json`) que identificó tres distorsiones sutiles (sin fuga de `TARGET` ni estadísticas de `Test`):

1. **Fuga calendario 30 vs 31 días (`Adv AUC Ago vs Sep = 0.64173`):** `MESES_VIG_CREORI_MIN` y `ANTIGUEDAD_PRIMER_DESEM_ENT` codifican fracciones `k/31` que saltan en meses de 30 días (`Jun`, `Sep`). Al aplicar `np.floor()` antes de derivar ratios, el `Adv AUC Ago vs Sep` bajó a **`0.56529`**.
2. **Detección de Mayo por nulos en `d1_*` (`Adv AUC May vs Jun-Ago = 0.98333`):** en Mayo `d1_*` es `100% NaN`, distorsionando clientes nuevos (`OOT_Ago Disj = 0.68909` vs `0.69057`). Al separar Mayo de `d1_*`, `May vs Jun-Ago` bajó a **`0.67118`**.
3. **Clientes partidos entre folds (`2,514` firmas / `3.039%` filas):** reconstruimos `CLIENT_KEY` mediante **Union-Find** con máscara bit a bit por mes (`0` colisiones intra-mes, grupos definidos solo en `Train`), bajando los splits rotos a **`155` (`0.1637%`)**.

### 11.1 Nuevas Features Limpias (`modelo/src/preprocess_v2.py` + `domain2c`)
- **Bloque algebraico exacto (`block2b_algebraic`, 12 cols):** `MEAN_SALDO_{6M,12M,24M} = SALDO_STDDEV / SALDO_COEF_VAR` y razones de tendencia (`SALDO_VIG_VS_MEAN6M`, `MEAN_SALDO_6M_SOBRE_INGRESO`, etc.), disponibles en todos los meses y clientes nuevos con `same_sign = True`.
- **Poda + Bloque `domain2c` (8 cols):** se eliminó `VOLATILITY_RATIO_6_12` (`KS = 0.0826`) y los 3 deltas inestables (`d1_NROENT_TOT_RCC`, `d1_RATIOSALDO_RCC_3M`, `d1_NRO_DESEMBOLSOS_ENT`), incorporando ratios limpios (`CARGA_INTERES_ANUAL_ENT`, `CARGA_INTERES_SOBRE_INGRESO`, `DEUDA_EXT_SOBRE_INGRESO`, `USO_POR_TARJETA`, `SALDO_VIG_SOBRE_DESEM`, `RATIO_ACT_VS_DESEM60M`, `SLACK_PLAZO_VIG_PEND`, `STD_RATIO_12_24`).

### 11.2 Arquitectura Dual Tri-Familia y Resultados v2 (`modelo/reports/v2_dual_ensemble_report.json`)
- **Generalistas (`Gen`, 108 cols, `May–Ago`, `w_jul = 0.353`):** `lgbm_gen` (`0.72576`), `xgb_gen` (`0.72547`, **`Ago Disj = 0.69853`**), `catboost_gen` (`0.72429`).
- **Especialistas (`Spec`, 115 cols con 7 deltas limpios, `Jun–Ago` sin Mayo):** `lgbm_spec` (`Ago = 0.72560`, **`Ago Seen = 0.73019`**), `xgb_spec` (`Ago = 0.72513`), `catboost_spec` (`Ago = 0.72413`).
- **Modelos descartados en ablación limpia sobre `Agosto` virgen (`modelo/reports/exp_v2_pruning_and_families.json`):** `lgbm_dart_gen` (`0.72432`), `lgb_et_gen` (`0.72693`), `spline_logit_gen` (`0.72020`) y `mlp_gen` (`0.71842`).
- **Ruteo causal por `has_prev_1m` (`Jun = 0.8434`, `Ago = 0.8513`, `Sep = 0.8575`) con alineación de intercepto y pesos Nested `GroupKFold` (`Nested_Tri_Routed_Aligned`):**
  - **Sin mes previo (`14.25%` en Test):** `0.4655 lgbm_gen + 0.3420 xgb_gen + 0.1925 catboost_gen`.
  - **Con mes previo (`85.75%` en Test):** `0.1982 lgbm_gen + 0.0851 catboost_gen + 0.0963 xgb_gen + 0.3232 lgbm_spec + 0.1614 catboost_spec + 0.1359 xgb_spec`.
  - **`clean_mean` (`May/Jun/Ago`):** **`0.72662`** (`May = 0.73389`, `Jun = 0.71969`, **`Ago = 0.72629`**, `Seen = 0.73070`, **`Disj = 0.69763`**).

| Comparativa Global | `v1` (`sub_phase4_ensemble.csv`) | **`v2` (`sub_v2_dual_ensemble.csv`)** | Cambio |
|---|---:|---:|---:|
| `Adv AUC Ago vs Sep` | `0.64173` | **`0.56529`** (`101` cols sin `d1_*`) | `-0.07644` |
| `Adv AUC May vs Jun-Ago` | `0.98333` | **`0.67118`** | `-0.31215` |
| Clientes partidos entre folds | `2,514` (`2.655%`) | **`155` (`0.1637%`)** | `-93.8%` |
| `OOT Junio` (`May -> Jun`) | `0.71567` | **`0.71625`** (`Gen_108`) | **`+0.00058`** |
| `OOT Agosto` Virgen (`All` / `Disj`) | `0.72880` / `0.68909` | **`0.73045`** / **`0.69569`** (`Routed_Tri`) | **`+0.00165`** / **`+0.00660`** |
| `5-Fold GroupKFold 4M` (`clean_mean`) | `0.72649` (con 2,514 splits) | **`0.72662`** (`Ago = 0.72629`, `Disj = 0.69763`) | **`+0.00013`** sin inflado |

- **Entregable v2 (`modelo/submissions/sub_v2_dual_ensemble.csv`):** `68,248` filas exactas alineadas a `data/plantilla_envio.csv` (`min = 0.017863`, `p10 = 0.059514`, `p50 = 0.168406`, `mean = 0.199392`, `p90 = 0.38481`, `max = 0.875149`, `std = 0.131888`, `KS vs v1 = 0.00637`).

### Ejecución Reproducible v2
```powershell
python -u "modelo/src/forensic_leakage_audit.py"
python -u "modelo/src/preprocess_v2.py"
python -u "modelo/src/eval_v2_clean.py"
python -u "modelo/src/exp_v2_pruning_and_families.py"
python -u "modelo/src/tune_and_verify_v2_dual.py"
python -u "modelo/src/train_v2_models.py" --models lgbm_gen lgbm_spec xgb_gen xgb_spec
python -u "modelo/src/train_v2_models.py" --models catboost_gen catboost_spec
python -u "modelo/src/eval_v2_gkf_summary.py"
python -u "modelo/src/ensemble_v2_dual.py"
```
