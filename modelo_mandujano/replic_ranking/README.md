# Réplica del submission `sub_ranking_lagy.csv` (Data League 2026 – Reto 1)

Public LB: **0.725772** (equipo Los hipergaláticos).

Esta carpeta es independiente: contiene solo lo necesario para volver a generar ese submission.

## Estructura

```
replica_ranking/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_prep.py              <- copia del repo original
│   ├── model_lgbm.py             <- copia del repo original
│   └── replicar_sub_ranking.py   <- el script que genera el submission
├── data/                         <- copiar los 3 CSV REALES (no los punteros de Git LFS)
│   ├── entrenamiento.csv         (~105 MB)
│   ├── prueba.csv                (~26 MB)
│   └── plantilla_envio.csv       (~1 MB)
├── outputs/                      <- copiar del repo original (salen de ensemble.py)
│   ├── oof_ensemble_disjoint.npy
│   └── test_ensemble.npy
└── submissions/                  <- se crea sola al correr
    └── sub_ranking_lagy_SUBIDO.csv   (opcional: el que se subió a Kaggle, para comparar)
```

## Cómo correrlo

1. Instalar dependencias (una sola vez): `pip install -r requirements.txt`
2. Abrir `src/replicar_sub_ranking.py` en VS Code y darle al botón ▶
   (o en la terminal, desde esta carpeta: `python src/replicar_sub_ranking.py`).
3. Tarda ~15–20 min. El resultado queda en `submissions/sub_ranking_lagy.csv`.
4. Si pusiste `submissions/sub_ranking_lagy_SUBIDO.csv`, al final dice
   **IGUAL / PRÁCTICAMENTE IGUAL / DIFERENTE** respecto al que se subió.

## Qué hace el modelo

| Paso | Qué es | Por qué |
|---|---|---|
| Ensemble original | LightGBM + CatBoost + XGB + Spline (pesos 0.81/0.04/0/0.15/0) | Punto de partida (AUC agosto 0.72668) |
| + julio corregido (modelo grande), peso 0.17 | LightGBM entrenado con la etiqueta de julio reconstruida a 1 mes | El target de julio cubre 2 meses (28.4 % de positivos vs ~18–19 %); corregido queda en 18.8 % |
| + ranking, peso 0.20 | LightGBM con objetivo `rank_xendcg` | Optimiza el orden de los clientes, que es lo que mide el AUC |
| + ajuste por el target del mes anterior | `0.9287·z + 0.1843·LAG1_TARGET − 0.0385·HAS_LAG1` | El TARGET de agosto = desembolso durante septiembre, conocido al corte; validado en junio (+0.00054, IC95 sin cero) |

Validación: GroupKFold por cliente (PSEUDO_CLIENT_ID), entrenando mayo–julio y evaluando agosto;
pesos elegidos con folds anidados y comparados con bootstrap pareado por cliente.
AUC agosto: 0.72668 → 0.72691 → 0.72703 (+ ajuste lag, medido en junio: +0.0005).

## Opciones

- `python src/replicar_sub_ranking.py --recalcular` → re-estima pesos y coeficientes en vez de usar los fijos.
- `python src/replicar_sub_ranking.py --comparar ruta/al/archivo.csv` → compara contra otro CSV.
