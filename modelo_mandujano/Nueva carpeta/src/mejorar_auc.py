"""TODO EN UNO — corre esto y nada más.

Hace, en orden y solo:
1. Calcula el ajuste por el target del mes anterior (paso 3).
2. Prueba 5 variantes del modelo y genera un submission por cada una (paso 6).
3. Junta todo en una mezcla final (paso 7).

Tarda ~1 hora. Al final, todo queda en la carpeta resultados/:
- resultados/subs/*.csv           -> submissions listos para subir
- resultados/*_salida.txt         -> lo que imprimió cada parte (pásaselos a Claude)

Uso:  python src/mejorar_auc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import paso3_ajuste_lag_target as paso3  # noqa: E402
from src import paso6_variantes_submission as paso6  # noqa: E402
from src import paso7_mezcla_final as paso7  # noqa: E402


def main() -> None:
    print("\n########## 1/3 Ajuste por el target del mes anterior ##########", flush=True)
    c = paso3.main()
    lagy = ["--lagy", f"{c[0]:.6f}", f"{c[1]:.6f}", f"{c[2]:.6f}"]

    print("\n########## 2/3 Variantes del modelo (lo más largo) ##########", flush=True)
    sys.argv = ["paso6"] + lagy
    paso6.main()

    print("\n########## 3/3 Mezcla final ##########", flush=True)
    sys.argv = ["paso7"] + lagy
    paso7.main()

    print("\nLISTO. Pásale a Claude los archivos resultados/paso3_salida.txt, paso6_salida.txt y paso7_salida.txt", flush=True)


if __name__ == "__main__":
    main()
