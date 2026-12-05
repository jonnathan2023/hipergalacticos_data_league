# Código reproducible — Los hipergaláticos (Data League 2026, Reto 1)

Reproduce de principio a fin el submission ganador **`sub_ranking_lagy.csv`** (public 0.725772),
partiendo de los CSV originales.

## Estructura

```
replica_ranking/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── correr_todo.py            <- EL ÚNICO QUE SE CORRE
│   ├── __init__.py
│   ├── data_prep.py              limpieza, validación OOT y verificación del submission
│   ├── model_lgbm.py             LightGBM (3 variantes) + CatBoost (2 variantes)
│   ├── model_xgb.py              XGB_Main + XGB_Lag1 + SplineLogistic
│   ├── ensemble.py               mezcla de los 5 modelos -> ensemble base
│   └── replicar_sub_ranking.py   ensemble + julio corregido + ranking + ajuste lag -> GANADOR
├── data/                         los 3 CSV REALES (no los punteros de Git LFS)
│   ├── entrenamiento.csv         (~105 MB)
│   ├── prueba.csv                (~26 MB)
│   └── plantilla_envio.csv       (~1 MB)
├── outputs/                      se llena al correr (o copiar los 2 .npy del envío para --rapido)
├── outputs_ENVIO/                respaldo: los 2 .npy originales del envío (no tocar)
└── submissions/
    ├── sub_ranking_lagy.csv          <- lo genera el paso 4
    └── sub_ranking_lagy_SUBIDO.csv   <- el que se subió a Kaggle (para comparar)
```

## Cómo reproducirlo: un solo archivo

```
pip install -r requirements.txt
python src/correr_todo.py            # todo, de principio a fin
python src/correr_todo.py --rapido   # solo la última etapa, usando los .npy de outputs/ (~15-20 min)
```

`correr_todo.py` ejecuta en orden: `model_lgbm.py` → `model_xgb.py` → `ensemble.py` → `replicar_sub_ranking.py`.
Al final compara con `submissions/sub_ranking_lagy_SUBIDO.csv` y dice **IGUAL / PRÁCTICAMENTE IGUAL / DIFERENTE**.

Respaldo: `outputs_ENVIO/` guarda los 2 `.npy` originales con los que se hizo el envío (no tocar).

Nota: LightGBM, XGBoost y CatBoost usan varios hilos; en otra computadora los decimales pueden
variar mínimamente. El orden de los clientes (lo que mide el AUC) se mantiene prácticamente igual.

## Qué hace cada etapa

| Etapa | Qué es | Evidencia (validación disjoint por cliente) |
|---|---|---|
| Ensemble base | LightGBM 0.81 + CatBoost 0.04 + XGB_Lag1 0.15 | AUC agosto 0.72668 |
| + julio corregido (peso 0.17) | LightGBM grande con la etiqueta de julio reconstruida a 1 mes (28.4 % -> 18.8 %) | 0.72691 |
| + ranking (peso 0.20) | LightGBM con objetivo `rank_xendcg` (optimiza el orden) | 0.72703 |
| + ajuste por target del mes anterior | `0.9287·z + 0.1843·LAG1_TARGET − 0.0385·HAS_LAG1` (y_Aug = desembolso en septiembre, conocido al corte) | +0.00054 en junio, IC95 sin cero |

Sin fuga de información: el target del mes anterior no se usa en agosto (y_Jul abarca agosto+septiembre);
en septiembre, y_Aug es un hecho pasado al corte del 30-sep.
