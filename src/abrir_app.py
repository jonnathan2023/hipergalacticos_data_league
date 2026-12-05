"""Abre la app Radar de Crédito en el navegador (tema oscuro). Dale ▶ a este archivo o a app.py.

Para cerrar la app: en la terminal, Ctrl + C.
"""

import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent / "app.py"
TEMA = ["--theme.base", "dark", "--theme.primaryColor", "#7C5CFF", "--theme.backgroundColor", "#0E1117",
        "--theme.secondaryBackgroundColor", "#161B26", "--theme.textColor", "#E8ECF3"]

subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP), *TEMA], cwd=APP.parents[1])
