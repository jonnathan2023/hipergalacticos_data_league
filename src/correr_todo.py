"""CORRER TODO — reproduce el submission ganador de principio a fin. Solo hay que correr ESTE archivo.

Corre en orden:
  1/4  model_lgbm.py            LightGBM + CatBoost
  2/4  model_xgb.py             XGBoost + Spline
  3/4  ensemble.py              ensemble de los 5 modelos
  4/4  replicar_sub_ranking.py  mejoras finales -> submissions/sub_ranking_lagy.csv (GANADOR)

Opción rápida (si no hay tiempo, ~15-20 min):
  python src/correr_todo.py --rapido
  -> salta 1/4 a 3/4 y usa los .npy que ya están en outputs/

Uso: botón ▶ en VS Code (corre todo), o en la terminal desde la carpeta replica_ranking.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent

PASOS = [
    ("1/4 LightGBM + CatBoost", "model_lgbm.py"),
    ("2/4 XGBoost + Spline", "model_xgb.py"),
    ("3/4 Ensemble de los 5 modelos", "ensemble.py"),
    ("4/4 Mejoras finales -> sub_ranking_lagy.csv", "replicar_sub_ranking.py"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="usa los .npy de outputs/ y corre solo el último paso")
    args = ap.parse_args()

    pasos = PASOS[-1:] if args.rapido else PASOS
    if args.rapido:
        for f in ["oof_ensemble_disjoint.npy", "test_ensemble.npy"]:
            if not (ROOT / "outputs" / f).exists():
                sys.exit(f"Falta outputs/{f}. Cópialo o corre sin --rapido.")

    t0 = time.time()
    for nombre, archivo in pasos:
        print(f"\n{'=' * 70}\n>>> {nombre}   ({archivo})\n{'=' * 70}", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, str(SRC / archivo)], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"\n!! Falló {archivo}. Copia el error de arriba y revísalo.")
        print(f"--- {archivo} terminó en {(time.time() - t) / 60:.1f} min", flush=True)

    print(f"\nLISTO en {(time.time() - t0) / 60:.1f} min. El resultado está en submissions/sub_ranking_lagy.csv", flush=True)


if __name__ == "__main__":
    main()
