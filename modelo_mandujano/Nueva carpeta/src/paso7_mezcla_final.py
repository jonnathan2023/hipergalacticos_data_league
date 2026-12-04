"""PASO 7 — Mezcla final: ensemble de tu amigo + promedio de las variantes del paso 6.

Promediar varias variantes reduce el ruido de cada una. Se toma el promedio (en logit) de todas
las variantes de resultados/subs/, se mezcla con el ensemble con un peso elegido en folds anidados
de agosto, y se compara contra el ensemble solo con bootstrap pareado.

Escribe resultados/subs/sub_mezcla_final.csv (+ _lagy si pasas --lagy).

Uso:
  python src/paso7_mezcla_final.py
  python src/paso7_mezcla_final.py --solo julio_corr_grande julio_corr_reciente
  python src/paso7_mezcla_final.py --lagy 0.992 0.176 -0.049
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import DATA_DIR, DATE_COL, ID_COL, OOT_VAL_MONTH, OUTPUTS_DIR, SUB_PROB_COL, TARGET_COL, validate_submission  # noqa: E402
from src.utils_eval import RESULTS_DIR, add_lag_target, fmt_boot, load_all_frames, paired_boot, split_frames, start_log  # noqa: E402

WEIGHTS = np.linspace(0.0, 0.8, 17)


def clip_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", nargs="+", default=None, help="usar solo estas variantes")
    ap.add_argument("--lagy", nargs=3, type=float, default=None, metavar=("C_LOGIT", "C_LAG", "C_HAS"))
    args = ap.parse_args()
    start_log("paso7")
    subs_dir = RESULTS_DIR / "subs"

    tr, te = split_frames(add_lag_target(load_all_frames()))
    va = tr[DATE_COL].values == OOT_VAL_MONTH
    y = tr[TARGET_COL].values[va]
    g = tr["PSEUDO_CLIENT_ID"].values[va]
    tmpl = pd.read_csv(DATA_DIR / "plantilla_envio.csv")

    names = sorted(p.stem.replace("oof_", "") for p in subs_dir.glob("oof_*.npy"))
    names = [n for n in names if (subs_dir / f"test_{n}.npy").exists()]
    if args.solo:
        names = [n for n in names if n in args.solo]
    assert names, "No hay variantes en resultados/subs/ (corre primero el paso 6)"
    print(f"Variantes usadas: {names}")

    ens_oof = np.load(OUTPUTS_DIR / "oof_ensemble_disjoint.npy")
    ens_test = np.load(OUTPUTS_DIR / "test_ensemble.npy")
    z_var_oof = np.mean([clip_logit(np.load(subs_dir / f"oof_{n}.npy")) for n in names], axis=0)
    z_var_test = np.mean([clip_logit(np.load(subs_dir / f"test_{n}.npy")) for n in names], axis=0)
    z_ens_oof, z_ens_test = clip_logit(ens_oof), clip_logit(ens_test)

    print(f"AUC ensemble={roc_auc_score(y, ens_oof):.5f} | AUC promedio variantes={roc_auc_score(y, z_var_oof):.5f}")
    nested = np.zeros(len(y))
    ws = []
    for a, b in GroupKFold(n_splits=5).split(y, y, g):
        w = max(WEIGHTS, key=lambda w: roc_auc_score(y[a], (1 - w) * z_ens_oof[a] + w * z_var_oof[a]))
        ws.append(float(w))
        nested[b] = (1 - w) * z_ens_oof[b] + w * z_var_oof[b]
    w_final = float(np.mean(ws))
    boot = paired_boot(y, nested, ens_oof, g, n_boot=500)
    print(f"Pesos por fold={np.round(ws, 2)} -> w={w_final:.3f}")
    print(f"Mezcla final AUC anidado={roc_auc_score(y, nested):.5f} | vs ensemble {fmt_boot(boot)}")
    print("  -> mejora real" if boot["ic_lo"] > 0 else "  -> no se distingue del ensemble solo")

    z_final = (1 - w_final) * z_ens_test + w_final * z_var_test
    out = subs_dir / "sub_mezcla_final.csv"
    pd.DataFrame({ID_COL: tmpl[ID_COL].values, SUB_PROB_COL: np.clip(expit(z_final), 1e-6, 1 - 1e-6)}).to_csv(out, index=False)
    print(f"{out.name}: valid={validate_submission(out)['valid']} | Spearman vs ensemble={spearmanr(expit(z_final), ens_test)[0]:.4f}")

    if args.lagy is not None:
        c0, c1, c2 = args.lagy
        z_adj = c0 * z_final + c1 * te["LAG1_TARGET"].fillna(0.0).values + c2 * te["HAS_LAG1"].values
        z_adj = z_adj - (z_adj.mean() - z_final.mean())
        out2 = subs_dir / "sub_mezcla_final_lagy.csv"
        pd.DataFrame({ID_COL: tmpl[ID_COL].values, SUB_PROB_COL: np.clip(expit(z_adj), 1e-6, 1 - 1e-6)}).to_csv(out2, index=False)
        print(f"{out2.name}: valid={validate_submission(out2)['valid']}")


if __name__ == "__main__":
    main()
