"""PASO 5 — ¿Algún experimento del paso 4 le suma algo al ensemble de tu amigo?

Una idea puede ganarle al `base` del paso 4 y aun así no aportar nada al ensemble, porque lo que gana
ya está dentro del ensemble. Esta es la prueba que decide si vale la pena agregarla.

Para cada outputs/exp/oof_<exp>.npy:
- Mezcla en logit: (1-w)*ensemble + w*experimento, con w elegido en 4 folds de clientes de agosto
  y evaluado en el 5.º (pesos anidados, sin sobreajustar el peso).
- Bootstrap pareado vs el ensemble solo.

Uso:  python src/paso5_blend_con_ensemble.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import OUTPUTS_DIR, TARGET_COL, clean_base_features, get_oot_split, load_raw_data  # noqa: E402
from src.utils_eval import EXP_DIR, fmt_boot, paired_boot  # noqa: E402

WEIGHTS = np.linspace(0.0, 0.6, 13)


def clip_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def main() -> None:
    tr_raw, te_raw, _ = load_raw_data()
    tr, _ = clean_base_features(tr_raw, te_raw, cat_mode="str")
    val_idx = get_oot_split(tr)["val_idx"]
    y = tr[TARGET_COL].values[val_idx].astype(int)
    g = tr["PSEUDO_CLIENT_ID"].values[val_idx]

    ens = np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy")
    z_ens = clip_logit(ens)
    print(f"Ensemble de tu amigo (disjoint): AUC={roc_auc_score(y, ens):.5f}\n")

    folds = list(GroupKFold(n_splits=5).split(y, y, g))
    for path in sorted(EXP_DIR.glob("oof_*.npy")):
        name = path.stem.replace("oof_", "")
        z_exp = clip_logit(np.load(path))
        nested = np.zeros(len(y))
        chosen = []
        for a, b in folds:
            w = max(WEIGHTS, key=lambda w: roc_auc_score(y[a], (1 - w) * z_ens[a] + w * z_exp[a]))
            chosen.append(float(w))
            nested[b] = (1 - w) * z_ens[b] + w * z_exp[b]
        r = paired_boot(y, nested, ens, g, n_boot=300)
        print(f"  ensemble + {name:24s} pesos={np.round(chosen, 2)} AUC anidado={roc_auc_score(y, nested):.5f} | vs ensemble {fmt_boot(r)}")


if __name__ == "__main__":
    main()
