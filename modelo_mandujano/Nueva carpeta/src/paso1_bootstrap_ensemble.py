"""PASO 1 — ¿El ensemble le gana de verdad a sus componentes? ¿Cuánto ruido tiene el leaderboard?

Requiere en outputs/: oof_<modelo>.npy, oof_<modelo>_disjoint.npy y oof_ensemble*.npy
(los genera model_lgbm.py, model_xgb.py y ensemble.py).

Imprime:
1. AUC disjoint y standard de cada modelo.
2. Correlación de rangos (Spearman) entre modelos.
3. Bootstrap pareado por cliente: ensemble vs cada componente.
4. Simulación del corte public (30 %) / private (70 %) sobre agosto.

Uso:  python src/paso1_bootstrap_ensemble.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import OUTPUTS_DIR, TARGET_COL, clean_base_features, get_oot_split, load_raw_data  # noqa: E402
from src.utils_eval import fmt_boot, paired_boot  # noqa: E402

MODELS = ["ensemble", "lgbm", "catboost", "xgb_main", "xgb_lag1", "spline"]
N_SIM = 400


def main() -> None:
    tr_raw, te_raw, _ = load_raw_data()
    tr, _ = clean_base_features(tr_raw, te_raw, cat_mode="str")
    val_idx = get_oot_split(tr)["val_idx"]
    y = tr[TARGET_COL].values[val_idx].astype(int)
    groups = tr["PSEUDO_CLIENT_ID"].values[val_idx]

    disj = {m: np.load(OUTPUTS_DIR / f"oof_{m}_disjoint.npy") for m in MODELS}
    std = {m: np.load(OUTPUTS_DIR / f"oof_{m}.npy") for m in MODELS}

    print("=== 1. AUC por modelo (agosto) ===")
    for m in MODELS:
        print(f"  {m:9s} | Disjoint={roc_auc_score(y, disj[m]):.5f} | Standard={roc_auc_score(y, std[m]):.5f}")

    print("\n=== 2. Correlación de rangos (Spearman), OOF disjoint ===")
    corr = pd.DataFrame(
        [[spearmanr(disj[a], disj[b])[0] for b in MODELS] for a in MODELS], index=MODELS, columns=MODELS
    )
    print(corr.round(4).to_string())

    print("\n=== 3. Bootstrap pareado por cliente: ensemble - componente ===")
    for kind, preds in [("disjoint", disj), ("standard", std)]:
        for m in MODELS[1:]:
            r = paired_boot(y, preds["ensemble"], preds[m], groups)
            print(f"  [{kind:8s}] ensemble - {m:9s}: {fmt_boot(r)}")

    print(f"\n=== 4. Simulación public 30 % / private 70 % ({N_SIM} particiones al azar) ===")
    rng = np.random.default_rng(1)
    e = disj["ensemble"]
    pub, priv = [], []
    gaps = {m: [] for m in MODELS[1:]}
    for _ in range(N_SIM):
        mask = rng.random(len(y)) < 0.30
        pub.append(roc_auc_score(y[mask], e[mask]))
        priv.append(roc_auc_score(y[~mask], e[~mask]))
        for m in gaps:
            gaps[m].append(priv[-1] - roc_auc_score(y[~mask], disj[m][~mask]))
    pub, priv = np.array(pub), np.array(priv)
    d = pub - priv
    print(f"  sd AUC public={pub.std():.4f} | sd AUC private={priv.std():.4f}")
    print(f"  public - private: sd={d.std():.4f}  P5={np.percentile(d, 5):+.4f}  P95={np.percentile(d, 95):+.4f}")
    for m, v in gaps.items():
        v = np.array(v)
        print(f"  private: ensemble - {m:9s} media={v.mean():+.4f} sd={v.std():.4f} P(ensemble pierde)={np.mean(v < 0):.3f}")


if __name__ == "__main__":
    main()
