# modelo_mandujano — Reto 1: Anticipa quién tomará un crédito

Data League 2026 · Métrica: ROC-AUC · Datos en `../data/`

## Cómo correr (en este orden)
```bash
pip install -r requirements.txt
```
| Paso | Archivo | Qué hace | Tiempo aprox. |
|---|---|---|---|
| 1 | `01_eda.ipynb` | EDA según la guía (perdidos, distribuciones, multicolinealidad ≥ 0.6, outliers, normalidad) + análisis del reto | 1–2 min |
| 2 | `02_seleccion_variables.ipynb` | Selección híbrida (filtro + wrapper) con criterio de negocio → `resultados/` | 5–7 min |
| 3 | `03_modelos.ipynb` | Logística WoE, LightGBM, ensamble, tabla de ganancia, envíos → `envios/` | 4–6 min |
| 4 | `reto1_pipeline.py` | Regenera los envíos de principio a fin (código reproducible de la entrega) | 1–2 min |

## Flujo
```
Limpieza básica  →  Selección (filtro + wrapper)  →  Receta por modelo  →  Modelo  →  Ensamble
 (utils_reto1)        (02_seleccion_variables)        A: WoE / B: mínima   (03_modelos)
```

## Archivos
- `utils_reto1.py` — configuración (rutas, variables protegidas/riesgo/sensibles), limpieza, historial del cliente, WoE/IV, modelos y envíos.
- `resultados/` — tabla de selección de variables, listas de variables e hiperparámetros elegidos.
- `envios/` — CSVs para Kaggle (6 decimales, orden de la plantilla).
- `bitacora.md` — registro de envíos y decisiones.

## Criterio de negocio (editable en `utils_reto1.py`)
- **Protegidas:** entran siempre (ingreso, deuda/ingreso, avance de cuotas, SOW, n.º entidades, historial, antigüedad).
- **Riesgo:** calificación SBS y atraso; si el modelo no las usa, se aplican como filtro después del modelo.
- **Sensibles:** género, edad, estado civil; se quitan si cuestan menos de `UMBRAL_SENSIBLES` de AUC.

## Sin fuga de información
Todo lo que aprende de los datos (cortes WoE/IV, selección, modelo) se calcula solo con los meses de entrenamiento.
El historial del cliente usa solo información disponible al corte de cada mes.
