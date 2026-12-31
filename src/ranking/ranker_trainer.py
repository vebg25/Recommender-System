
from __future__ import annotations

import numpy as np
import pandas as pd

from .lambdamart import build_lightgbm_ranker


METADATA_COLUMNS = {
    "label",
    "query_id",
    "snapshot_id",
    "user_idx",
    "item_idx",
}


def prepare_ranking_data(
    frame: pd.DataFrame,
    feature_names: list[str] | None = None,
):
    """Sort rows by query and calculate LightGBM group sizes."""
    data = frame.sort_values(
        ["query_id", "item_idx"]
    ).reset_index(drop=True)

    if feature_names is None:
        feature_names = [
            col for col in data.columns
            if col not in METADATA_COLUMNS
        ]

    X = (
        data.reindex(columns=feature_names, fill_value=0)
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )
    y = data["label"].astype(int).to_numpy()

    group = (
        data.groupby("query_id", sort=False)
        .size()
        .to_numpy(dtype=int)
    )

    if int(group.sum()) != len(data):
        raise ValueError("Query group sizes do not match row count.")

    return X, y, group, feature_names


class RankerTrainer:
    def __init__(self, config=None):
        self.config = config or {}
        self.model = None
        self.feature_names = None

    def fit(
        self,
        train_frame: pd.DataFrame,
        validation_frame: pd.DataFrame,
    ):
        X_train, y_train, group_train, feature_names = (
            prepare_ranking_data(train_frame)
        )
        X_val, y_val, group_val, val_features = (
            prepare_ranking_data(
                validation_frame,
                feature_names=feature_names,
            )
        )

        self.feature_names = feature_names
        self.model = build_lightgbm_ranker(self.config)

        self.model.fit(
            X_train,
            y_train,
            group=group_train,
            eval_set=[(X_val, y_val)],
            eval_group=[group_val],
            eval_at=[5, 10, 20],
            callbacks=[
                __import__("lightgbm").early_stopping(
                    40, verbose=False
                ),
                __import__("lightgbm").log_evaluation(50),
            ],
        )

        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Train the ranker before predicting.")
        return self.model.predict(X[self.feature_names])

    def save(self, model_path: str, config_path: str):
        import json

        if self.model is None:
            raise RuntimeError("No trained model to save.")

        self.model.booster_.save_model(model_path)

        config = {
            "feature_names": self.feature_names,
            "hyperparameters": self.config,
            "best_iteration": int(
                self.model.best_iteration_ or
                self.model.n_estimators
            ),
        }

        with open(config_path, "w") as file:
            json.dump(config, file, indent=2)


def optimize_ranker(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    metric_fn,
    n_trials: int = 30,
    seed: int = 42,
):
    """Optimize LightGBM hyperparameters using Optuna."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "Install Optuna using: pip install optuna"
        ) from exc

    X_train, y_train, group_train, feature_names = (
        prepare_ranking_data(train_frame)
    )
    X_val, y_val, group_val, _ = prepare_ranking_data(
        validation_frame, feature_names
    )

    def objective(trial):
        config = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "n_estimators": 800,
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.08, log=True
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 127
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 12
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 80
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.65, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.65, 1.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-4, 5.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-4, 10.0, log=True
            ),
            "random_state": seed,
            "verbosity": -1,
            "n_jobs": -1,
        }

        model = build_lightgbm_ranker(config)
        model.fit(
            X_train,
            y_train,
            group=group_train,
            eval_set=[(X_val, y_val)],
            eval_group=[group_val],
            eval_at=[10],
            callbacks=[
                __import__("lightgbm").early_stopping(
                    40, verbose=False
                )
            ],
        )

        predictions = model.predict(X_val)
        return metric_fn(
            y_val,
            predictions,
            validation_frame.sort_values(
                ["query_id", "item_idx"]
            )["query_id"].to_numpy(),
        )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)

    return study
