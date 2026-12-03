"""Verifica hipotesis de negocio sobre Train_Base (May-Jul) y contrasta con Val_OOT (Ago).
No toca Test (Sep) para ninguna estadistica dependiente de TARGET.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
train_full = pd.read_csv(ROOT / "data" / "entrenamiento.csv", low_memory=False)
tr = train_full[train_full["FECHA"].isin(["2025-05-31", "2025-06-30", "2025-07-31"])].copy()
va = train_full[train_full["FECHA"] == "2025-08-31"].copy()

def show_buckets(name: str, tr_key: pd.Series, va_key: pd.Series) -> None:
    t1 = tr.groupby(tr_key, observed=False)["TARGET"].agg(["count", "mean"])
    t2 = va.groupby(va_key, observed=False)["TARGET"].agg(["count", "mean"])
    out = t1.join(t2, lsuffix="_tr", rsuffix="_va")
    out["mean_tr"] = (out["mean_tr"] * 100).round(2)
    out["mean_va"] = (out["mean_va"] * 100).round(2)
    print(f"\n=== {name} (tasa % en Train_Base vs Val_OOT) ===")
    print(out.to_string())

# 1. NROENT_TOT_RCC (U invertida?)
tr_ent = tr["NROENT_TOT_RCC"].clip(upper=7)
va_ent = va["NROENT_TOT_RCC"].clip(upper=7)
show_buckets("NROENT_TOT_RCC (7 = 7+)", tr_ent, va_ent)

# 2. Deuda / Ingreso (U invertida?) - bins definidos SOLO en Train_Base
tr_dti = tr["SALCAP_TOT_RCC"] / tr["INGRESO"]
va_dti = va["SALCAP_TOT_RCC"] / va["INGRESO"]
bins_dti = [-1] + list(np.nanquantile(tr_dti, [0.2, 0.4, 0.6, 0.8, 0.9, 0.95])) + [1e9]
bins_dti = sorted(set(round(x, 2) for x in bins_dti))
show_buckets("SALCAP_TOT_RCC / INGRESO (deciles/colas Train)", pd.cut(tr_dti, bins_dti), pd.cut(va_dti, bins_dti))

# 3. Retanqueo: AVANCE_CUO_TOT y MESES_PENDIENTES_MAX
bins_av = [-1, 20, 40, 60, 80, 100]
show_buckets("AVANCE_CUO_TOT (%)", pd.cut(tr["AVANCE_CUO_TOT"], bins_av), pd.cut(va["AVANCE_CUO_TOT"], bins_av))

bins_mp = [-1, 3, 6, 12, 24, 48, 300]
show_buckets("MESES_PENDIENTES_MAX", pd.cut(tr["MESES_PENDIENTES_MAX"], bins_mp), pd.cut(va["MESES_PENDIENTES_MAX"], bins_mp))

# 4. Compra de deuda: TASA_MAXIMA_ACTUAL_ENT
bins_tasa = [-1, 15, 25, 35, 45, 100]
show_buckets("TASA_MAXIMA_ACTUAL_ENT (%)", pd.cut(tr["TASA_MAXIMA_ACTUAL_ENT"], bins_tasa), pd.cut(va["TASA_MAXIMA_ACTUAL_ENT"], bins_tasa))

# 5. Elegibilidad: PEOR_ATRASO_RCC
bins_atr = [-1, 0, 8, 30, 90, 10000]
show_buckets("PEOR_ATRASO_RCC (dias)", pd.cut(tr["PEOR_ATRASO_RCC"], bins_atr), pd.cut(va["PEOR_ATRASO_RCC"], bins_atr))

# 6. SOW_ENT y SALDO_CMAC_ENTRE_SALDOTOT
bins_sow = [-1, 20, 50, 80, 99.99, 100]
show_buckets("SOW_ENT (%)", pd.cut(tr["SOW_ENT"], bins_sow), pd.cut(va["SOW_ENT"], bins_sow))

bins_cmac = [-1, 50, 90, 99.99, 100]
show_buckets("SALDO_CMAC_ENTRE_SALDOTOT (%)", pd.cut(tr["SALDO_CMAC_ENTRE_SALDOTOT"], bins_cmac), pd.cut(va["SALDO_CMAC_ENTRE_SALDOTOT"], bins_cmac))

# 7. Habito: NRO_DESEMBOLSOS_ENT_ULT60M
bins_des = [0, 1, 2, 3, 5, 10, 100]
show_buckets("NRO_DESEMBOLSOS_ENT_ULT60M", pd.cut(tr["NRO_DESEMBOLSOS_ENT_ULT60M"], bins_des), pd.cut(va["NRO_DESEMBOLSOS_ENT_ULT60M"], bins_des))

# 8. Edad
bins_ed = [17, 25, 35, 45, 55, 65, 100]
show_buckets("EDAD", pd.cut(tr["EDAD"], bins_ed), pd.cut(va["EDAD"], bins_ed))
