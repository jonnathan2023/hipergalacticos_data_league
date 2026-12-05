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

## 2. Fases Ejecutadas y Resultados Finales (Fases 1, 2 y 3)

### Fase 1 — Higiene, Señales Oro y Ablaciones Duales ([src/features_fase1.py](../src/features_fase1.py), [src/run_fase1_ablations.py](../src/run_fase1_ablations.py))
- [x] **1.1 Bloque Higiene + Perfil de Enlace (`E1`, `118` cols — GANADOR):**
  - Categóricas completas activadas (`NIVEL_EDUCATIVO`, `PEOR_CALIFICACION_RCC_ULT12M`), bug `/ 100.0` corregido en XGBoost y señales `INGRESO_CHANGED`, `ABS_DELTA_1M_INGRESO`, `INGRESO_UP_FLAG`, `LINK_SCORE`, `RATIO_1M_INGRESO` y `lag-dropout = 0.15`.
  - **Resultado en un solo LightGBM (`Dual CV`):** **`Dual = 0.72432` | `Ago = 0.72751` (`+0.00231`, `p=0.000` vs `E0`) | `Jun = 0.72113` (`+0.00294`, `p=0.000` vs `E0`)**, superando ya al ensamble completo de Fase 0 (`p=0.007` en Ago, `p=0.000` en Jun).
  - Barrido de `july_weight`: **`1.0` (`0.72432`)** superó a `0.70` (`0.72398`), `0.35` (`0.72368`) y `0.0` (`0.72167`).
  - `lag-dropout = 0.15` (`0.72432`) superó a `0.0` (`0.72402`, sobre todo en `Unseen` Jun).
- [x] **1.2–1.3 Ablaciones descartadas con evidencia en `Jun + Ago`:**
  - `E2 (+DiaOrigen_k31)`: `Ago=0.72762`, pero cayó en `Jun=0.72057` (`Dual=0.72409`, `p=0.960`). Descartado.
  - `E3 (+Trayec_AmortFranc)` (`Dual=0.72379`) y prueba compacta `E1_+Clean1M_Amort` (`Dual=0.72393`, `Ago=0.72742`, `Jun=0.72043`). Descartados frente a `E1` limpio.
  - `E4 (+Eventos_Panel3M / lag2)`: hundió `Ago=0.72321` (`-0.00413`, `p=1.000`) porque `HAS_LAG2` solo existía en Julio (`28.4%`) dentro de `May–Jul`, actuando como detector de Julio. Descartado.

### Fase 2 — Diversidad Real de Familias ([src/probe_fase2_diversity.py](../src/probe_fase2_diversity.py), [src/train_fase2_oof.py](../src/train_fase2_oof.py))
- [x] **Sonda y entrenamiento completo de 7 paradigmas sobre `E1` + `15% lag-dropout`:**
  - **`lgbm_main` (2 seeds):** `Dual=0.72435` (`Ago=0.72775` | `Jun=0.72095`)
  - **`lgbm_et` (`extra_trees`):** `Dual=0.72354` (`Ago=0.72689` | `Jun=0.72019`)
  - **`cb_e1` (CatBoost `one_hot_max_size=16`):** `Dual=0.72351` (`Ago=0.72688` | `Jun=0.72014`)
  - **`lgbm_linear` (`linear_tree`):** `Dual=0.72230` (`Ago=0.72596` | `Jun=0.71863`)
  - **`xgb_e1` (`enable_categorical=True`, #1 en `Unseen`):** `Dual=0.72222` (`Ago=0.72573`, `Uns=0.69845` | `Jun=0.71871`, `Uns=0.70478`)
  - **`mlp_e1_v2` (2 seeds `(256,128,64)`):** `Dual=0.71749` (`Ago=0.72062` | `Jun=0.71435`), con correlación Spearman de **`0.95382`** vs `lgbm_main`.
  - *Descartados:* `LGBM_LambdaRank` (`Ago=0.70404`, NDCG@10 trunca el ranking global) y `compact_spline` (`Ago=0.71977`, peso `0.0` automático en Fase 3A).

### Fase 3 — Calibración por Régimen, Test `β (y_{t-1})` y Entregas Finales ([src/run_fase3_and_submit.py](../src/run_fase3_and_submit.py))
- [x] **3.1 Selección estricta `Nested 5-Fold GroupKFold` (`Jun + Ago`):**
  - Ganó **`regime_aligned`** (`Dual=0.72527` | **`Ago=0.72865`** | **`Jun=0.72189`**), superando a `lgbm_main` en **`+0.00091` Ago (`p=0.000`)** y **`+0.00093` Jun (`p=0.000`)**, y superando al baseline Fase 0 de Daniel en **`+0.00214` Ago** (`0.72651 → 0.72865`) y **`+0.00317` Jun** (`0.71872 → 0.72189`).
  - Pesos `Recurring`: `40.1% lgbm_main + 30.5% cb_e1 + 18.2% lgbm_et + 7.5% mlp_e1_v2 + 3.6% xgb_e1`.
  - Pesos `Unseen`: `56.7% xgb_e1 + 30.8% lgbm_main + 7.7% mlp_e1_v2 + 4.9% lgbm_linear`.
- [x] **3.2–3.3 Entrenamiento final `May–Ago → Sep` multi-semilla y envíos validados:**
  - [submissions/submission.csv](../submissions/submission.csv) (idéntico a `submission_fase3_clean.csv`): ensamble puro `regime_aligned` (`68,248` filas válidas, `mean=0.1772`, `max=0.9336`, Spearman `0.99370` vs envío previo respaldado en `submission_daniel_baseline.csv`).
  - [submissions/submission_fase3_beta.csv](../submissions/submission_fase3_beta.csv): añade `β = 0.20` sobre `y_Aug` limpio (`85.89%` de `Sep` vinculados a `Aug`, media `0.1321`, alineada con `May→Jun=0.1243` y `Jun→Jul=0.1220`, donde `β=0.25` aportó `+0.00056` en ambos cortes).
