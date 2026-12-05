"""¿Los datos respaldan la idea de "fuga a la competencia"?

El TARGET dice que el cliente desembolsó un crédito en CUALQUIER banco, pero no en cuál.
Se deduce mirando el mes siguiente del mismo cliente:
  - si subió lo que le desembolsó ESTE banco (MONTO_DESEMBOLSADO_ENT o NRO_DESEMBOLSOS_ENT_ULT60M)
    -> desembolsó AQUÍ
  - si no subió -> desembolsó en OTRO banco
Luego se mira si los clientes con poca participación del banco en su deuda (SOW_ENT bajo)
desembolsan más en otros bancos.

Usa mayo->junio, junio->julio y agosto->septiembre (julio se omite: su target cubre 2 meses).
Solo es un análisis exploratorio: usa el mes siguiente para ENTENDER los datos, no para predecir.

Uso: botón ▶ en VS Code, o  python src/verificar_fuga.py     (~1-2 min)
Salida: en consola y en resultados_mvp/verificar_fuga_salida.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATE_COL, TARGET_COL, clean_base_features, load_raw_data  # noqa: E402

OUT_DIR = PROJECT_ROOT / "resultados_mvp"
COLS_ENT = ["MONTO_DESEMBOLSADO_ENT", "NRO_DESEMBOLSOS_ENT_ULT60M", "SALDO_VIGENTE"]
COLS_RCC = ["SALCAP_TOT_RCC"]
PAIRS = [("2025-05-31", "2025-06-30"), ("2025-06-30", "2025-07-31"), ("2025-08-31", "2025-09-30")]


class Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, t):
        for x in self.s:
            x.write(t)
            x.flush()

    def flush(self):
        for x in self.s:
            x.flush()


def next_month(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Valores del mismo PSEUDO_CLIENT_ID en el mes siguiente (solo IDs únicos en su mes)."""
    cnt = df.groupby([DATE_COL, "PSEUDO_CLIENT_ID"])[DATE_COL].transform("size")
    u = df.loc[cnt == 1, ["MONTH_IDX", "PSEUDO_CLIENT_ID"] + cols].copy()
    u["MONTH_IDX"] = u["MONTH_IDX"].astype(int) - 1
    u["_SEEN"] = 1.0
    u = u.rename(columns={c: f"N_{c}" for c in cols})
    left = df[["MONTH_IDX", "PSEUDO_CLIENT_ID"]].copy()
    left["MONTH_IDX"] = left["MONTH_IDX"].astype(int)
    out = left.merge(u, on=["MONTH_IDX", "PSEUDO_CLIENT_ID"], how="left").drop(columns=["MONTH_IDX", "PSEUDO_CLIENT_ID"])
    out.index = df.index
    out.loc[(cnt != 1).values, :] = np.nan
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.__stdout__, open(OUT_DIR / "verificar_fuga_salida.txt", "w", encoding="utf-8"))

    tr_raw, te_raw, _ = load_raw_data()
    tr, te = clean_base_features(tr_raw, te_raw, cat_mode="str")
    allx = pd.concat([tr, te.assign(**{TARGET_COL: np.nan})], ignore_index=True)
    nx = next_month(allx, COLS_ENT + COLS_RCC)

    rows = []
    for m0, _ in PAIRS:
        s = allx[allx[DATE_COL] == m0]
        n = nx.loc[s.index]
        d = pd.DataFrame({
            "y": s[TARGET_COL].astype(int).values,
            "sow": s["SOW_ENT"].values,
            "nroent": s["NROENT_TOT_RCC"].values,
            "seen": n["_SEEN"].notna().values,
            "d_monto_ent": (n["N_MONTO_DESEMBOLSADO_ENT"] - s["MONTO_DESEMBOLSADO_ENT"]).values,
            "d_nro_ent": (n["N_NRO_DESEMBOLSOS_ENT_ULT60M"] - s["NRO_DESEMBOLSOS_ENT_ULT60M"]).values,
            "d_saldo_ent": (n["N_SALDO_VIGENTE"] - s["SALDO_VIGENTE"]).values,
            "d_rcc": (n["N_SALCAP_TOT_RCC"] - s["SALCAP_TOT_RCC"]).values,
        })
        d["mes"] = m0
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["aqui"] = (d["d_monto_ent"] > 1) | (d["d_nro_ent"] > 0)

    print("=== 1. ¿Quién sigue en la base el mes siguiente? ===")
    print(d.groupby("y")["seen"].mean().rename({0: "no pidió", 1: "sí pidió"}).round(3).to_string())

    pos = d[(d["y"] == 1) & d["seen"]]
    neg = d[(d["y"] == 0) & d["seen"]]
    print("\n=== 2. Entre los que SÍ pidieron crédito (y siguen en la base): ¿dónde desembolsaron? ===")
    print(f"  desembolsó AQUÍ (subió lo prestado por este banco): {pos['aqui'].mean():.3f}")
    print(f"  desembolsó en OTRO banco:                           {1 - pos['aqui'].mean():.3f}")
    print(f"  (control: entre los que NO pidieron, 'subió lo de este banco' = {neg['aqui'].mean():.3f}; debería ser ~0)")
    print(f"  mediana del cambio de deuda total en el sistema: sí pidieron={pos['d_rcc'].median():,.0f} | no pidieron={neg['d_rcc'].median():,.0f}")

    print("\n=== 3. Por participación del banco en la deuda del cliente (SOW_ENT) ===")
    allm = d[d["sow"].notna()].copy()
    allm["SOW_grupo"] = pd.qcut(allm["sow"], 5, duplicates="drop")
    pos2 = pos[pos["sow"].notna()].copy()
    pos2["SOW_grupo"] = pd.cut(pos2["sow"], allm["SOW_grupo"].cat.categories)
    t = pd.DataFrame({
        "clientes": allm.groupby("SOW_grupo", observed=True).size(),
        "tasa_pide_credito": allm.groupby("SOW_grupo", observed=True)["y"].mean(),
        "de_ellos_AQUI": pos2.groupby("SOW_grupo", observed=True)["aqui"].mean(),
    })
    t["de_ellos_OTRO_banco"] = 1 - t["de_ellos_AQUI"]
    print(t.round(3).to_string())

    print("\n=== 4. Por número de entidades con deuda (NROENT_TOT_RCC) ===")
    allm["ENT_grupo"] = pd.cut(allm["nroent"], [-0.5, 1.5, 2.5, 3.5, 5.5, 100], labels=["1", "2", "3", "4-5", "6+"])
    pos2["ENT_grupo"] = pd.cut(pos2["nroent"], [-0.5, 1.5, 2.5, 3.5, 5.5, 100], labels=["1", "2", "3", "4-5", "6+"])
    t2 = pd.DataFrame({
        "clientes": allm.groupby("ENT_grupo", observed=True).size(),
        "tasa_pide_credito": allm.groupby("ENT_grupo", observed=True)["y"].mean(),
        "de_ellos_OTRO_banco": 1 - pos2.groupby("ENT_grupo", observed=True)["aqui"].mean(),
    })
    print(t2.round(3).to_string())

    print("\n=== CÓMO LEERLO ===")
    print("  La idea de 'fuga' se respalda si, al bajar SOW_ENT, sube 'de_ellos_OTRO_banco'.")
    print("  Si la columna es parecida en todos los grupos, la idea NO se respalda: no usarla.")


if __name__ == "__main__":
    main()
