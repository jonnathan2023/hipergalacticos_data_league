# Data League 2026 — Reto 1: Ensamble CatBoost + LightGBM + XGBoost

> **Métrica oficial:** `ROC-AUC` · **Entregables:** `submissions/submission_ens3_boost.csv` y `submissions/submission_ens3_boost_sin_julio.csv` (68.248 predicciones, 6 decimales, validados)

---

## Resumen ejecutivo

Se estima, para cada cliente del corte de **septiembre 2025**, la propensión a recibir un desembolso de crédito de consumo en **octubre 2025** (`TARGET = 1`).

| Métrica | Resultado (ensamble de 3 boosters) |
|---|---:|
| ROC-AUC validación junio (entrena mayo) | 0,7163 |
| ROC-AUC validación julio (entrena mayo+junio) | 0,7411 |
| ROC-AUC validación agosto (entrena mayo+junio, **sin julio**) | 0,7230 |
| **ROC-AUC medio por mes** | **0,7268** |
| Leaderboard público Kaggle (`submission_ens3_boost.csv`) | 0,721774 |
| Estabilidad de la predicción agosto → septiembre (PSI) | ≈ 0,04 |

---

## 1. Datos

| Corte (`FECHA`) | Uso | Tasa `TARGET` |
|---|---|---:|
| 2025-05-31 | Entrenamiento | 18,2 % |
| 2025-06-30 | Entrenamiento / validación | 18,2 % |
| 2025-07-31 | Entrenamiento / validación (**anómalo**) | 28,4 % |
| 2025-08-31 | Entrenamiento / validación | 19,4 % |
| 2025-09-30 | Prueba (sin `TARGET`) | — |

- Train: 272.730 filas × 50 columnas · Test: 68.248 filas.
- Faltantes llegan como texto `"NA"` y se leen como `NaN`.
- Categóricas: `PEOR_CALIFICACION_RCC_ULT12M`, `GENERO`, `ESTADO_CIVIL`, `TIPO_VIVIENDA`, `NIVEL_EDUCATIVO`.

### Hallazgo crítico: julio → agosto
Los mismos clientes aparecen en varios meses con distinto `ID_REGISTRO`. El `TARGET` del mismo cliente está anormalmente correlacionado entre julio y agosto (0,61, frente a 0,15–0,19 entre otros meses consecutivos). Si julio entra al entrenamiento del fold de agosto, el modelo memoriza clientes y el AUC de agosto se infla (0,79–0,82) sin generalizar.

**Decisión:** el fold de agosto **excluye julio**, y no se vinculan clientes entre meses ni se usa el `TARGET` del mes anterior.

---

## 2. Validación temporal (`artifacts/cv/folds.json`)

| Fold | Entrena con | Valida en |
|---|---|---|
| 1 | mayo | junio |
| 2 | mayo + junio | julio |
| 3 | mayo + junio (sin julio) | agosto |

- Métrica de decisión: **AUC medio por mes** (cada mes imita el escenario de test).
- Septiembre **nunca** se usa para elegir modelos, variables, pesos ni iteraciones; solo se predice.
- Una mejora se acepta solo si aparece en los 3 meses y es estadísticamente significativa (IC95 bootstrap + test de DeLong).

---

## 3. Variables (`scripts/fe_build.py`)

- **61 variables** = 47 originales + 14 ratios financieros (lista en `artifacts/features/selected_features.json`).
- Prueba anti-fuga por truncamiento: se recalculan las variables quitando los meses futuros y se verifica que ninguna cambie → `artifacts/features/leakage_check.json` (ninguna depende del futuro).
- Grupos de variables probados y rechazados en la etapa anterior: ranks por mes, indicadores de nulos y conteos.

---

## 4. Modelos

Todos usan las mismas 61 variables, los mismos folds y early stopping (200 rondas) con el mes de validación.

| Modelo | Cómo se ajustó | Jun | Jul | Ago | **Media** | Iter. finales |
|---|---|---:|---:|---:|---:|---:|
| HGB `hgb_fe_reg` (referencia) | 15 hojas, min_leaf 500, l2 5, lr 0,05 | 0,7137 | 0,7389 | 0,7212 | 0,7246 | 552 |
| CatBoost base | parámetros por defecto | 0,7137 | 0,7399 | 0,7213 | 0,7250 | — |
| **CatBoost optimizado** | Optuna 15 trials (objetivo media − 0,5·std), 3 semillas | 0,7151 | 0,7407 | 0,7226 | 0,7261 | 1.850 |
| **LightGBM** | Optuna 25 trials, 2 semillas | 0,7158 | 0,7403 | 0,7224 | 0,7262 | 1.221 |
| **XGBoost** | Optuna (≤ 25 min), 2 semillas | 0,7158 | 0,7404 | 0,7223 | 0,7261 | 810 |

Parámetros elegidos:
- CatBoost (`artifacts/catboost/best_params.json`): depth 6, learning_rate 0,0257, l2_leaf_reg 15,3, rsm 0,886, border_count 128, bagging_temperature 1,97, random_strength 0,37.
- LightGBM (`artifacts/boosting/lightgbm_tuned_params.json`): learning_rate 0,0144, num_leaves 61, max_depth 6, min_child_samples 316, colsample_bytree 0,58, subsample 0,83, reg_alpha 6,1, reg_lambda 0,38, min_split_gain 0,94.
- XGBoost (`artifacts/boosting/xgboost_tuned_params.json`): learning_rate 0,0116, max_depth 9, min_child_weight 85,4, colsample_bytree 0,885, subsample 0,722, gamma 2,2, reg_alpha 0,55, reg_lambda 0,18.

### Importancia de variables (SHAP, CatBoost)
1. `PROM_INC_RCC_ULT60M`
2. `NROENT_DIR_CONSUMO_RCC_3M`
3. `SALCAP_TOT_RCC`
4. `MTOUSO_TARJETA_RCC`
5. Ratio `NRO_DESEMBOLSOS_ENT_ULT60M / NRO_MESES_ACTIVO_ENT_ULT60M`

---

## 5. Comparación estadística (`scripts/auc_report.py`, 500 bootstrap)

| Comparación | Diferencia AUC media | IC95 | DeLong p (jun / jul / ago) | Conclusión |
|---|---:|---|---|---|
| LightGBM vs HGB | +0,0016 | [0,0012 ; 0,0020] | 0,0000 / 0,0000 / 0,0005 | Mejora robusta |
| LightGBM vs CatBoost | 0,0000 | [−0,0004 ; 0,0004] | 0,107 / 0,171 / 0,572 | Empate |
| LightGBM vs XGBoost | 0,0000 | [−0,0002 ; 0,0003] | 0,849 / 0,667 / 0,651 | Empate |

Los tres boosters superan a HGB de forma significativa en los tres meses; entre ellos no hay diferencia significativa.

---

## 6. Ensamble (`scripts/ensemble.py` + `scripts/check_ensemble.py`)

Solo con predicciones fuera de muestra (OOF), en escala de **rangos por mes**.

| Método | AUC media |
|---|---:|
| Promedio de 4 modelos (incluye HGB) | 0,72662 |
| **Promedio simple de 3 boosters** | **0,72683** |
| Pesos optimizados (3 boosters) | 0,72684 |

- Ensamble de 3 boosters vs mejor modelo individual: **+0,00066**, IC95 [+0,00048 ; +0,00083], DeLong p = 0,0034 / 0,0000 / 0,0000 → mejora pequeña pero robusta.
- Los pesos optimizados no aportan (+0,00001) → se usa el **promedio simple** (más robusto).
- HGB se excluye por ser significativamente más débil que cada booster.
- La salida es un **percentil** (media ≈ 0,50), válido para ROC-AUC (solo importa el orden). El redondeo a 6 decimales no cambia el AUC.

---

## 7. Envíos (`scripts/make_final.py`)

| Archivo | Entrenamiento | Notas |
|---|---|---|
| `submission_ens3_boost.csv` | mayo–agosto (272.730 filas) | Público Kaggle 0,721774 |
| `submission_ens3_boost_sin_julio.csv` | mayo, junio, agosto (204.205 filas) | Mismos parámetros, iteraciones y semillas |

- Spearman entre ambos envíos: 0,9928.
- Ambos validados con `scripts/validate_submission.py` → **APTO** (68.248 filas, orden de la plantilla, sin nulos, en [0, 1], 6 decimales).

---

## 8. Cómo reproducir

### Requisitos
Python 3.13 · pandas 3.0.5 · numpy 2.5.3 · scipy 1.18.1 · scikit-learn 1.9.1 · catboost 1.2.10 · lightgbm 4.7.0 · xgboost 3.4.1 · optuna 5.1.0 · shap 0.54.1

```bash
pip install pandas numpy scipy scikit-learn catboost lightgbm xgboost optuna shap
```

### Datos
Colocar en `data/` (no se incluyen en el repositorio): `entrenamiento.txt`, `prueba.csv`, `plantilla_envio.csv`.

### Ejecución (en este orden, desde la raíz del proyecto)
```bash
# 1. Variables + prueba anti-fuga
python scripts/fe_build.py --config dl_config.json --spec feature_spec.json --out artifacts/features

# 2. CatBoost optimizado (Optuna + 3 semillas + SHAP)
python scripts/cb_optimize.py --config dl_config.json --trials 30 --timeout 3000 --seeds 3 --shap

# 3. LightGBM y XGBoost con tuning; HGB de referencia
python scripts/compare_boosters.py --config dl_config.json --models lightgbm xgboost --tune 25 --timeout 1500 --seeds 2 --tag tuned
python scripts/compare_boosters.py --config dl_config.json --models hgb --params hgb=artifacts/boosting/hgb_fe_reg_input.json --seeds 2 --tag fe_reg

# 4. Comparación estadística
python scripts/auc_report.py --config dl_config.json --n-boot 500

# 5. Ensamble (solo OOF) y verificación de significancia
python scripts/ensemble.py --config dl_config.json --space rank --models catboost lightgbm_tuned xgboost_tuned
python scripts/check_ensemble.py

# 6. Envíos con y sin julio
python scripts/make_final.py --weights artifacts/ensemble/weights.json --tag ens3_boost

# 7. Validación de formato
python scripts/validate_submission.py check --config dl_config.json --submission submissions/submission_ens3_boost.csv --sample data/plantilla_envio.csv --pred artifacts/preds/test_ensemble.csv
```

> Nota: Optuna usa un límite de tiempo, así que el número de trials puede variar entre máquinas. Los parámetros finales usados están guardados en `artifacts/catboost/best_params.json` y `artifacts/boosting/*_params.json`, y `make_final.py` reutiliza esos parámetros, iteraciones y semillas.

---

## 9. Estructura

```text
├── README.md
├── dl_config.json            # columnas, rutas y formato del envío
├── feature_spec.json         # definición de variables
├── scripts/
│   ├── dl_io.py, dl_models.py, fe_lib.py
│   ├── fe_build.py           # variables + prueba anti-fuga
│   ├── cb_optimize.py        # CatBoost + Optuna + SHAP
│   ├── compare_boosters.py   # LightGBM / XGBoost / HGB
│   ├── auc_report.py         # AUC por mes, IC95, DeLong, estabilidad
│   ├── ensemble.py           # ensamble con OOF
│   ├── check_ensemble.py     # significancia del ensamble
│   ├── make_final.py         # envíos con y sin julio
│   └── validate_submission.py
├── artifacts/
│   ├── cv/folds.json
│   ├── features/             # selected_features.json, leakage_check.json
│   ├── catboost/             # best_params, optuna_trials, SHAP
│   ├── boosting/             # parámetros y comparaciones
│   ├── auc/                  # reportes ROC-AUC
│   ├── ensemble/             # pesos y reportes
│   └── preds/                # predicciones OOF y test
├── logs/                     # salida de cada ejecución
└── submissions/              # envíos validados
```
