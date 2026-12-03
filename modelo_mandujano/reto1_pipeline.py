"""
reto1_pipeline.py — Código reproducible de la entrega (Data League 2026 · Reto 1)

Regenera los 4 envíos de Kaggle de principio a fin, usando las decisiones guardadas por los notebooks:
  resultados/variables_gbm.txt          (02_seleccion_variables.ipynb)
  resultados/variables_logit_final.txt  (03_modelos.ipynb)
  resultados/hiperparametros.json       (03_modelos.ipynb)

Uso (desde la carpeta modelo_mandujano):
    python reto1_pipeline.py
"""
import json
import numpy as np
from scipy.stats import rankdata
import utils_reto1 as u


def leer_lista(nombre):
    ruta = u.OUT_DIR / nombre
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}. Corre primero 02_seleccion_variables.ipynb y 03_modelos.ipynb.")
    return [c for c in ruta.read_text(encoding="utf-8").split("\n") if c]


def main():
    print("Motor GBM:", "LightGBM" if u.HAY_LGB else "sklearn HistGradientBoosting")
    VARS_GBM = leer_lista("variables_gbm.txt")
    VARS_LOGIT = leer_lista("variables_logit_final.txt")
    HP = json.loads((u.OUT_DIR / "hiperparametros.json").read_text(encoding="utf-8"))
    print(f"Variables GBM: {len(VARS_GBM)} | logit: {len(VARS_LOGIT)} | hiperparámetros: {HP}")

    # 1. Limpieza básica + historial del cliente
    d, X, y, m = u.construir_dataset()
    TEST = m == 4
    rk = lambda p: rankdata(p) / len(p)

    # 2. Validación temporal (referencia)
    print("Validación GBM:", {k: round(v, 4) for k, v in u.validar(X, y, m, VARS_GBM, **HP).items()})

    # 3. Modelos finales
    cA, colsA = u.entrenar(X, y, m == 3, VARS_GBM, **HP)                    # A: solo agosto
    pA = u.predecir(cA, colsA, X, TEST)
    cB, colsB = u.entrenar(X, y, np.isin(m, [1, 2, 3]), VARS_GBM, **HP)     # B: junio a agosto
    pB = u.predecir(cB, colsB, X, TEST)
    rec = u.RecetaLogit(VARS_LOGIT).fit(X.loc[m == 3], y[m == 3])          # logit con WoE
    lg = u.modelo_logit().fit(rec.transform(X.loc[m == 3]), y[m == 3])
    pL = lg.predict_proba(rec.transform(X.loc[TEST]))[:, 1]

    pC = (rk(pA) + rk(pB)) / 2
    pD = 0.8 * pC + 0.2 * rk(pL)

    # 4. Envíos
    for nombre, p in [("A_gbm_agosto", pA), ("B_gbm_jun_ago", pB), ("C_ensamble_AB", pC), ("D_AB_logit", pD)]:
        print("Guardado:", u.guardar_envio(d, p, nombre))


if __name__ == "__main__":
    main()
