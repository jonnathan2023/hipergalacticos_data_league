"""Diagnostico rapido (10s) para entender la brecha hacia 0.7277-0.7282:
1. Cuanto suma y_{t-1} (May->Jun) y y_{t-2}, y_{t-3} (May/Jun->Ago) encima de nuestro ensamble 0.72645.
2. Cuanto varian las features reales en Sep cuando y_{Ago}=1 (verificando normalidad Ago->Sep).
3. Como rinde el ensamble en clientes nuevos vs recurrentes en Jun y Ago.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "modelo" / "processed"
MODELS_DIR = ROOT / "modelo" / "models"

train_df = pd.read_pickle(PROC_DIR / "train_processed.pkl")
test_df = pd.read_pickle(PROC_DIR / "test_processed.pkl")

# Reconstruir ensamble Fixed_95Trees_05Spline_Logit OOF
names = ["lgbm_phase3", "lgb_et", "xgb", "catboost", "spline_logit"]
w = [0.2375, 0.2375, 0.2375, 0.2375, 0.05]
ens_logit = np.zeros(len(train_df))
for name, wi in zip(names, w):
    p = np.clip(np.load(MODELS_DIR / f"oof_{name}.npy"), 1e-6, 1 - 1e-6)
    ens_logit += wi * logit(p)

train_df["ens_logit"] = ens_logit

# 1. Evaluar en Junio usando y_May (t-1 limpio!)
may = train_df[train_df["FECHA"] == "2025-05-31"].set_index("CLIENT_KEY")["TARGET"]
jun = train_df[train_df["FECHA"] == "2025-06-30"].copy()
jun["y_prev1"] = jun["CLIENT_KEY"].map(may)
jun["has_y_prev1"] = jun["y_prev1"].notna().astype(int)
jun_y1_centered = jun["y_prev1"].fillna(0.1816) - 0.1816

print("=== 1. SENAL LIMPIA DE y_{t-1} EN JUNIO (encima del ensamble 0.71994) ===")
base_jun = roc_auc_score(jun["TARGET"], jun["ens_logit"])
print(f"Base ensemble Jun AUC: {base_jun:.5f}")
for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
    auc_a = roc_auc_score(jun["TARGET"], jun["ens_logit"] + alpha * jun_y1_centered)
    print(f"  alpha={alpha:.1f} -> Jun AUC={auc_a:.5f} (delta={auc_a - base_jun:+.5f})")

# 2. Evaluar en Agosto usando y_Jun (t-2 limpio!) y y_May (t-3 limpio!), SIN tocar Jul!
jun_t = train_df[train_df["FECHA"] == "2025-06-30"].set_index("CLIENT_KEY")["TARGET"]
ago = train_df[train_df["FECHA"] == "2025-08-31"].copy()
ago["y_prev2"] = ago["CLIENT_KEY"].map(jun_t)
ago["y_prev3"] = ago["CLIENT_KEY"].map(may)
ago_y2_c = ago["y_prev2"].fillna(0.1821) - 0.1821
ago_y3_c = ago["y_prev3"].fillna(0.1816) - 0.1816

print("\n=== 2. SENAL LIMPIA DE y_{t-2} y y_{t-3} EN AGOSTO (sin tocar Julio!) ===")
base_ago = roc_auc_score(ago["TARGET"], ago["ens_logit"])
print(f"Base ensemble Ago AUC: {base_ago:.5f}")
for a2 in [0.1, 0.2, 0.3, 0.5, 0.7]:
    auc_2 = roc_auc_score(ago["TARGET"], ago["ens_logit"] + a2 * ago_y2_c)
    print(f"  y_prev2 alpha={a2:.1f} -> Ago AUC={auc_2:.5f} (delta={auc_2 - base_ago:+.5f})")
for a23 in [0.1, 0.2, 0.3, 0.4, 0.5]:
    auc_23 = roc_auc_score(ago["TARGET"], ago["ens_logit"] + a23 * (ago_y2_c + ago_y3_c))
    print(f"  y_prev2+3 alpha={a23:.1f} -> Ago AUC={auc_23:.5f} (delta={auc_23 - base_ago:+.5f})")

# 3. Verificar correlacion de nuestro ensamble vs y_{t-1} en Junio y y_{t-2} en Agosto
m_j = jun["y_prev1"].notna()
print(f"\nCorr(ens_logit, y_May) en Jun: {jun.loc[m_j, 'ens_logit'].corr(jun.loc[m_j, 'y_prev1']):.4f}")
m_a = ago["y_prev2"].notna()
print(f"Corr(ens_logit, y_Jun) en Ago: {ago.loc[m_a, 'ens_logit'].corr(ago.loc[m_a, 'y_prev2']):.4f}")
print(f"AUC solo de y_May sobre Jun (en matched): {roc_auc_score(jun.loc[m_j, 'TARGET'], jun.loc[m_j, 'y_prev1']):.4f}")
print(f"AUC solo de y_Jun sobre Ago (en matched): {roc_auc_score(ago.loc[m_a, 'TARGET'], ago.loc[m_a, 'y_prev2']):.4f}")

# 4. Chequeo Ago -> Sep (en Test, sin TARGET): cuando y_Ago==1, que paso con las variables en Sep?
ago_t = ago.set_index("CLIENT_KEY")["TARGET"]
sep = test_df.copy()
sep["y_ago"] = sep["CLIENT_KEY"].map(ago_t)
print("\n=== 3. COMPORTAMIENTO EN SEP SEGUN y_AGO ===")
print(sep.groupby("y_ago", dropna=False)[["NRO_DESEMBOLSOS_ENT_ULT60M", "SALCAP_TOT_RCC", "NROENT_TOT_RCC", "MTOUSO_TARJETA_RCC"]].mean().round(2))
