# Estado del Proyecto, Logros de Fase 0 y Hoja de Ruta (Rama `yunna_2`)

Registro consolidado de todo lo logrado hasta ahora sobre la copia del mejor modelo del equipo (`0.725316` Kaggle Public LB, puesto #6; meta de podio `#3 = 0.727145`, `#1 = 0.728614`), más las fases exactas que quedan por ejecutar.

---

## 1. Lo que se logró hasta el momento

### A. Auditoría fría del modelo base de Daniel (`0.725316`)
Se auditó línea por línea [src/data_prep.py](../src/data_prep.py), [src/model_lgbm.py](../src/model_lgbm.py), [src/model_xgb.py](../src/model_xgb.py), [src/ensemble.py](../src/ensemble.py) y [outputs/ensemble_metrics.json](../outputs/ensemble_metrics.json):
- **Confirmación de arquitectura actual:** Daniel aplicó **Gradient Boosting** (`LightGBM`, `CatBoost`, `XGBoost`) con **multi-seed averaging ligero** en OOT estándar/test y **blending lineal en `logit`** sin meta-modelo ni stacking.
- **Fortalezas a conservar:** validación `Client-Disjoint OOT`, variables banco-vs-SBS (`SOW_DISCREPANCY`, `ENT_RECENT_DELTA_PROXY`, ratios con `PROM_INC_RCC`), poda por permutación (`94`/`101` features) y regularización alta en árboles.
- **Fallas detectadas:**
  1. **Cero diversidad real en el ensamble:** peso `0.81` en un solo LGBM (`0.04` CatBoost, `0.15` XGB_lag1, `0.00` XGB_main, `0.00` Spline), con correlaciones Spearman de `0.971–0.991`.
  2. **`july_weight = 1.0`:** el pico de Julio (`28.40%` target) infla medias de predicción en modelos `lag1` (`TestMean = 0.2240` vs `0.2148`).
  3. **`PSEUDO_CLIENT_ID` con colisiones:** `2,551` grupos repetidos en el mismo mes (`1,440` en `AT_CAP`), omitiendo `ANTIGUEDAD_PRIMER_DESEM_ENT` y rompiéndose cuando cambia `INGRESO` o `EDAD`.
  4. **Bugs y omisiones:** olvido de `/ 100.0` en `RCC_GROWTH_AMT` de `model_xgb.py`, omisión de `NIVEL_EDUCATIVO` y `PEOR_CALIFICACION_RCC_ULT12M` como categóricas nativas, XGB con rondas fijas (`1000` sin early stopping), y `SplineLogistic` explotando a ~700 columnas colineales.

### B. Verificaciones matemáticas reales sobre los datos (`entrenamiento.csv` y `prueba.csv`)
1. **Decodificación exacta `k/31` (`Oracle MONTHS_BETWEEN`):** Error máximo **`0.000000`** contra múltiplos de `1/31` en los 5 cortes (`31` valores en meses de 31d; `30` en meses de 30d). Permite recuperar `dia_origen` limpio sin destruir la señal intra-mes ni filtrar si el mes tiene 30 o 31 días.
2. **Medias móviles `m6 / m12 / m24 = STDDEV / COEF_VAR`:** Verificado en clientes jóvenes (`3.0–4.5` meses) que la mediana de `m6 / m12 = 1.0` y `m12 / m24 = 1.0` -> promedia **solo meses activos**, no rellena con ceros. En clientes con `>= 7` meses de historial continuo, `6*m6_t - S_t - S_{t-1}` y `S(t-6)` salen limpios al **99.8%–99.98%**.
3. **Estabilidad real entre meses (`12,437` pares verificados `SOW=100%` Jul→Ago):** `INGRESO` estable al `99.47%`, `ESTADO_CIVIL` `99.82%`, `TIPO_VIVIENDA` `99.77%`, `NIVEL_EDUCATIVO` `99.81%`, `ANTIGÜEDAD_SF` `+1` al `99.56%`, `ANTIGUEDAD_PRIMER_DESEM_ENT` `+1` al `99.45%`, `NRO_MESES_ACTIVO` en `{0, +1}` al `99.58%`, y `EDAD` igual en `91.13%` (`+1` en ~8.5% por cumpleaños).

### C. Fase 0 Completa — Enlazador 1-a-1 + Validación Dual (`Jun + Ago`)
Implementado en [src/entity_resolver.py](../src/entity_resolver.py) y [src/validation_fase0.py](../src/validation_fase0.py), con artefactos y checkpoints en `outputs/fase0/`:

1. **Nuevo Enlazador 1-a-1 + Union-Find (`8.16 s`):**
   - `96,888` grupos cliente en Train con **`max_rows_per_group_same_month = 1` (0 colisiones)** y `730` enlaces extra de meses saltados (`May→Jul: 229`, `Jun→Aug: 423`, `May→Aug: 78`).
   - Ground truth independiente `SOW=100%` (`SALCAP(t) == SALDO_VIGENTE(t-1)`):
     - `May → Jun`: `58,002` links (`cov 84.52%`) | Prec `0.99976` | Rec `0.99960`
     - `Jun → Jul`: `58,688` links (`cov 85.64%`) | Prec `1.00000` | Rec `1.00000`
     - `Jul → Aug`: `58,422` links (`cov 85.27%`) | Prec `0.99984` | Rec `0.99984`
     - `Aug → Sep`: `58,620` links (`cov 85.89%`) | Prec `0.99992` | Rec `0.99967`

2. **Scoreboard Baseline Dual Disjoint (`Agosto + Junio`, 1 semilla en CV — [outputs/fase0/fase0_baseline_metrics.json](../outputs/fase0/fase0_baseline_metrics.json)):**
   - `lgb_reg`: Dual `0.72100` | Ago `0.72448` (`Rec 0.72882` / **`Uns 0.69803`**) | Jun `0.71751` (`Rec 0.71959` / **`Uns 0.70523`**)
   - `lgb_et`: Dual `0.72117` | Ago `0.72464` | Jun `0.71770`
   - `old_lgb_lag1` (ID Daniel): Dual `0.72176` | Ago `0.72543` (`Rec 0.73057` / `Uns 0.69363`) | Jun `0.71809`
   - `new_lgb_lag1` (1-a-1 limpio, mismas 12 cols): Dual `0.72086` | Ago `0.72489` | Jun `0.71683`
   - `xgb_main`: Dual `0.72007` | Ago `0.72365` | Jun `0.71649`
   - **`xgb_lag1` (1-a-1 limpio):** Dual `0.72152` | **Ago `0.72567`** | Jun `0.71738`
   - `cb_mj`: Dual `0.72034` | Ago `0.72390` | Jun `0.71679`
   - `cb_lag1`: Dual `0.72081` | Ago `0.72463` | Jun `0.71699`
   - `new_lgb_blend30_20_50`: Dual `0.72252` | Ago `0.72629` | Jun `0.71875`
   - **`daniel_eq_logit` (referencia Fase 0):** Dual **`0.72261`** | Ago **`0.72651`** | Jun `0.71872`

3. **Tres Descubrimientos Clave de Fase 0 (ajustan la Fase 1):**
   - **Señal de oro `INGRESO_CHANGED` (`86.5%–93.8%` de desembolso):** Cuando un cliente actualiza su `INGRESO` entre `t-1` y `t`, su tasa de desembolso salta a **`91.30%` en Jun (`n=115`), `93.84%` en Jul (`n=146`), `86.47%` en Ago (`n=133`), con `131` casos idénticos en Sep Test** (frente a ~`18%–19%` base). El hash de Daniel rompía esos enlaces por completo y `new_lgb_lag1` aún no tenía la feature explícita `INGRESO_CHANGED / DELTA_1M_INGRESO`.
   - **Brecha de régimen `Unseen` vs `Recurring`:** En clientes nuevos (`has_lag1 = 0`, ~15%), `lgb_reg` supera a todos los `lag1` por **`+0.0023 a +0.0044`**, y su tasa real (`20.9%`/`19.5%`) es mayor que la de recurrentes (`18.9%`/`17.8%`).
   - **Optimización de velocidad en CPU:** Para Fase 1, hacer pruebas A/B rápidas solo con **LightGBM + early stopping (`~2–3 min`)** y **bootstrap vectorizado (`~2 s`)**, reservando CatBoost (`one_hot_max_size=16`) y XGBoost solo para el cierre de cada fase.

---

## 2. Fases que Seguimos y Qué Falta por Hacer

### Fase 1 — Higiene, Señales Oro y Nuevas Features (sobre CV Dual `Jun + Ago`)
*(Validar en bloques rápidos con LightGBM + bootstrap pareado; cada bloque debe mejorar el promedio `Dual (Jun+Ago)` sin empeorar ninguno más allá del ruido.)*
- [ ] **1.1 Bloque Higiene + Perfil de Enlace (`INGRESO_CHANGED`):**
  - Corregir `/ 100.0` en `RCC_GROWTH_AMT` (XGB).
  - Activar `NIVEL_EDUCATIVO` y `PEOR_CALIFICACION_RCC_ULT12M` como categóricas nativas.
  - Agregar **`INGRESO_CHANGED`**, **`DELTA_1M_INGRESO`**, **`RATIO_1M_INGRESO`**, **`DEMO_CHANGED`** y densidad de colisión (`PROFILE_BUCKET_COUNT`, `IS_AT_CAP_COLLISION`) usando el enlazador 1-a-1 limpio.
  - Barrido de `july_weight ∈ {0.0, 0.35, 0.70, 1.0}` validado en `Jun + Ago`.
- [ ] **1.2 Decodificación de `dia_origen` (`k/31`) vs `floor()`:**
  - Extraer `dia_origen = dias_mes_FECHA - round((x % 1) * 31)` (más componentes cíclicos `sin/cos` / distancia a quincena y fin de mes) y validar A/B en `Jun (30d) + Ago (31d)` y chequeo adversarial `Ago vs Sep`.
- [ ] **1.3 Trayectoria de saldo + Amortización teórica + Eventos de panel:**
  - Reconstruir tramos (`t-2..t-5`, `6..11`, `12..23`) desde `m6/m12/m24` escalando por meses activos reales (`ANTIGUEDAD_PRIMER_DESEM_ENT`), más `S(t-6)` encadenado en historial continuo.
  - Calcular amortización teórica francesa vs `AVANCE_MONTO_MAX` (residuo de prepago/refinanciación).
  - Detectar eventos de desembolso reciente en panel (reset de `MESES_VIG_CREORI_MIN`, saltos en `NRO_DESEMBOLSOS_ENT_ULT60M`, `NRO_CREDITOS_ACTUAL_ENT`) y lags de ventana fija `<= 3m` (`lag2`/`lag3` validados en `Ago`).
- [ ] **1.4 Modelo unificado con `May` + `lag-dropout` (15%)** para evitar la caída en `Unseen` (`has_lag1 = 0`).

### Fase 2 — Diversidad Real de Familias (romper correlación `0.98–0.99`)
- [ ] **2.1 LGBM Principal unificado (`lag-dropout`)** + **LGBM/XGB Ranking (`lambdarank` / `rank:pairwise` agrupado por `FECHA`)** o `linear_tree` / `extra_trees`.
- [ ] **2.2 CatBoost optimizado** (`one_hot_max_size=16`, categóricas nativas completas) con las features finales de Fase 1.
- [ ] **2.3 XGBoost Main + Lag1** con bug corregido y early stopping agrupado en Union-Find.
- [ ] **2.4 MLP Tabular (5–10 semillas):** `QuantileTransformer(normal)` + indicadores de nulo por bloque + **Entity Embeddings** para categóricas + `LayerNorm` + `Dropout` + early stopping en el fold disjunto *(evaluando si instalar PyTorch en entorno o `sklearn`/ONNX según velocidad)*.
- [ ] **2.5 Logit WoE monotónico compacto (`< 40` variables):** entra **solo si** logra aporte marginal positivo en el OOF Dual.

### Fase 3 — Calibración por Régimen, Test `β (y_{t-1})` y Entrega Final (`Sep`)
- [ ] **3.1 Calibración y Blend / Meta-modelo por régimen (`has_lag1 == 1` vs `has_lag1 == 0`):**
  - Optimizar pesos en `logit` sobre OOF concatenado `Jun + Ago` con calibración isotónica o Platt por régimen (y comparar contra meta-logística `<= 8` parámetros con interacción `has_lag1 * logit`).
- [ ] **3.2 Prueba controlada de `β` sobre `y_{t-1}`:**
  - Ajustar único escalar `β` (o por régimen) sobre el score base exclusivamente en los pares limpios (`May→Jun` y `Jun→Jul`); mantener solo si suma mejora clara fuera de ruido.
- [ ] **3.3 Entrenamiento final `May–Ago → Sep` (`prueba.csv`):**
  - Peso óptimo de Julio confirmado, recencia en Agosto (`1.0–1.25` validada), iteraciones `OOF × ~1.10–1.15`, `5–10` semillas y validación integral contra `plantilla_envio.csv`.
