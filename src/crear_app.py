"""Crea la app "Radar de Crédito · Plataforma Comercial" (HTML con 3 pestañas) y la abre en el navegador.

Pestañas: 📊 Resumen · 🧭 Asignación de leads · 👤 Ficha del cliente.

Requiere haber corrido antes:  src/preparar_mvp.py   (y opcional src/preparar_shap.py para el SHAP)
Uso: dale ▶ a este archivo.  Sale en resultados_mvp/radar_app.html

El HTML lleva datos de la base: es para tu laptop, NO lo subas a internet (las bases lo prohíben).
"""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path

from crear_dashboard import DATA, construir_datos, libs_en_linea

PLANTILLA = Path(__file__).resolve().parent / "app_plantilla.html"
SALIDA = DATA / "radar_app.html"


def main() -> None:
    datos = construir_datos()
    datos.pop("_ejemplo", None)
    for r in datos["rows"]:          # la app no usa mapa: quitamos lat/lon para que pese menos
        r[6] = r[7] = 0
    html = PLANTILLA.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(datos, ensure_ascii=False))
    libs = libs_en_linea(solo=("xlsx.full.min.js",))
    if libs:
        a, b = html.index("<!--__LIBS__-->"), html.index("<!--__FIN_LIBS__-->") + len("<!--__FIN_LIBS__-->")
        html = html[:a] + libs + html[b:]
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Listo: {SALIDA}")
    print(f"  {len(datos['rows']):,} clientes · Excel {'incrustado (funciona sin internet)' if libs else 'desde internet'}")
    print("  Recuerda: este HTML lleva datos de la base. Úsalo en tu laptop, no lo subas a internet.")
    webbrowser.open(SALIDA.as_uri())


if __name__ == "__main__":
    main()
