from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.params as cfg
import config.paths as paths
from src.features_extraction import feature_columns


MODEL_FACTORIES = {
    "xgboost": lambda config: XGBClassifier(
        n_estimators=config.xgb_n_estimators,
        learning_rate=config.xgb_learning_rate,
        max_depth=config.xgb_max_depth,
        random_state=config.random_seed,
        eval_metric="mlogloss",
    ),
    "random_forest": lambda config: RandomForestClassifier(
        n_estimators=config.rf_n_estimators,
        random_state=config.random_seed,
        n_jobs=config.rf_n_jobs,
    ),
}


class TrainModel:
    def __init__(self, model_name: str = "xgboost") -> None:
        if model_name not in MODEL_FACTORIES:
            choices = ", ".join(MODEL_FACTORIES)
            raise ValueError(f"Unknown model: {model_name}. Choose from: {choices}")

        self.config = cfg.MODEL_TRAINING
        self.model_name = model_name
        self.model = MODEL_FACTORIES[model_name](self.config)

    def load_train_data(self) -> tuple[pd.DataFrame, pd.Series]:
        frame = pd.read_csv(paths.FEATURE_CSV_BY_SPLIT["train"])
        return frame[feature_columns()], frame["class_id"].astype(int)

    def fit(self) -> object:
        features, target = self.load_train_data()
        sample_weight = None
        if self.config.balance_classes:
            sample_weight = compute_sample_weight(class_weight="balanced", y=target)
        self.model.fit(features, target, sample_weight=sample_weight)
        return self.model

    def save(self) -> Path:
        paths.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, paths.MODEL_PATH)
        return paths.MODEL_PATH

    def run(self) -> Path:
        self.fit()
        model_path = self.save()
        print(f"Trained {self.model_name}")
        print(f"Saved model: {model_path}")
        return model_path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Train one blood-cell classifier.")
    parser.add_argument("--model", choices=MODEL_FACTORIES, default="xgboost")
    args = parser.parse_args(argv)
    return TrainModel(args.model).run()


if __name__ == "__main__":
    main()
