"""Train & save lightweight production LightGBM booster for live MVP scoring."""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
MVP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import TARGET_COL, clean_base_features, load_raw_data
from src.model_lgbm import SELECTED_FEATURES, build_lgbm_features


def main() -> None:
    MVP_DIR.mkdir(parents=True, exist_ok=True)
    tr_raw, te_raw, _ = load_raw_data()

    # Save a 1,000-row sample CSV (without TARGET) for live demo upload
    sample_path = MVP_DIR / "ejemplo_corte_mensual.csv"
    te_raw.sample(n=1000, random_state=42).to_csv(sample_path, index=False)
    print(f"Saved demo upload CSV: {sample_path} (1,000 rows)")

    tr_cat, te_cat = clean_base_features(tr_raw, te_raw, cat_mode="category")
    tr_fe, _ = build_lgbm_features(tr_cat, te_cat)

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 35,
        "max_depth": 6,
        "min_child_samples": 220,
        "colsample_bytree": 0.50,
        "subsample": 0.75,
        "subsample_freq": 1,
        "reg_alpha": 5.0,
        "reg_lambda": 25.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    dtrain = lgb.Dataset(tr_fe[SELECTED_FEATURES], label=tr_fe[TARGET_COL].values)
    booster = lgb.train(params, dtrain, num_boost_round=850)
    model_path = MVP_DIR / "lgbm_prod.txt"
    booster.save_model(str(model_path))
    print(f"Saved production model: {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
