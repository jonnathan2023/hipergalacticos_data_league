# Bitácora de envíos — Reto 1

Anotar cada envío a Kaggle. Cambiar **una sola cosa** por envío para saber qué funcionó.

| # | Fecha/hora | Archivo | Qué cambió | AUC jun→jul | AUC jul→ago | AUC público | Notas |
|---|---|---|---|---|---|---|---|
| 1 | | envio_A_gbm_agosto.csv | GBM solo agosto | | | | |
| 2 | | envio_B_gbm_jun_ago.csv | GBM junio a agosto | | | | |
| 3 | | envio_C_ensamble_AB.csv | Rangos A+B | | | | |
| 4 | | envio_D_AB_logit.csv | A+B + 20% logística | | | | |

## Decisiones tomadas
- Validación temporal (mes t → mes t+1), nunca aleatoria.
- Variables sensibles: quitar si cuestan < `UMBRAL_SENSIBLES` de AUC (ver `utils_reto1.py`).
- Hiperparámetros elegidos por peor caso entre las dos validaciones.

## Finales elegidos (viernes antes de las 6 pm)
1. Mejor AUC público:
2. Más robusto en validación local:
3. Ensamble:
