
from __future__ import annotations

import numpy as np
import lightgbm as lgb

from sklearn.ensemble import GradientBoostingRegressor


class LambdaMARTScratch:
    """
    Educational pairwise gradient-boosting ranker.

    This is a simplified LambdaMART-style baseline, not a
    production-equivalent implementation of LightGBM LambdaRank.
    """

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_leaf=2,
        regularization=1.0,
        k=10,
        seed=42,
    ):
        self.k = k
        self.regularization = regularization
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=seed,
            loss="huber",
        )

    def fit(self, X, labels, query_ids):
        X = np.asarray(X, dtype=float)
        labels = np.asarray(labels, dtype=int)
        query_ids = np.asarray(query_ids)

        pair_x = []
        pair_y = []

        for query in np.unique(query_ids):
            indices = np.flatnonzero(query_ids == query)
            positives = indices[labels[indices] > 0]
            negatives = indices[labels[indices] == 0]

            if len(positives) == 0 or len(negatives) == 0:
                continue

            for pos in positives:
                for neg in negatives:
                    pair_x.append(X[pos] - X[neg])
                    pair_y.append(1.0)

                    pair_x.append(X[neg] - X[pos])
                    pair_y.append(-1.0)

        if not pair_x:
            raise ValueError("No positive-negative pairs found.")

        self.model.fit(
            np.asarray(pair_x),
            np.asarray(pair_y),
        )
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=float))


def lightgbm_ranker_config(seed: int = 42) -> dict:
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "n_estimators": 600,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": -1,
    }


def build_lightgbm_ranker(
    config: dict | None = None,
) -> lgb.LGBMRanker:
    params = lightgbm_ranker_config()
    if config:
        params.update(config)
    return lgb.LGBMRanker(**params)
