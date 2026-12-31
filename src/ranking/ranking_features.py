
from __future__ import annotations

import numpy as np
import pandas as pd

from .entity_statistics import (
    build_entity_statistics,
    bayesian_item_ratings,
    recent_activity_counts,
    build_global_mean,
)
from .cross_features import (
    genre_cross_features,
    retrieval_rank_features,
)


class RankingFeatureEngine:
    def __init__(
        self,
        n_users: int,
        n_items: int,
        genre_matrix: np.ndarray | None = None,
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.genre_matrix = genre_matrix

    def fit(self, history, cutoff, retrievers=None):
        data = history.loc[history["timestamp"] < cutoff].copy()

        self.cutoff = cutoff
        self.global_mean = build_global_mean(data, cutoff)

        self.user_stats = build_entity_statistics(
            data, "user_idx", self.n_users, cutoff
        )
        self.item_stats = build_entity_statistics(
            data, "item_idx", self.n_items, cutoff
        )

        self.item_stats = bayesian_item_ratings(
            self.item_stats, self.global_mean
        )

        self.user_recent = recent_activity_counts(
            data, "user_idx", self.n_users, cutoff
        )
        self.item_recent = recent_activity_counts(
            data, "item_idx", self.n_items, cutoff
        )

        self.user_genre_preferences = None
        if self.genre_matrix is not None:
            positive = data.loc[data["rating"] >= 4]
            rows = positive["user_idx"].to_numpy(dtype=int)
            cols = positive["item_idx"].to_numpy(dtype=int)

            interaction = __import__(
                "scipy.sparse", fromlist=["csr_matrix"]
            ).csr_matrix(
                (np.ones(len(rows)), (rows, cols)),
                shape=(self.n_users, self.n_items),
            )

            preferences = interaction @ self.genre_matrix
            preferences = (
                preferences.toarray()
                if hasattr(preferences, "toarray")
                else np.asarray(preferences)
            )

            totals = preferences.sum(axis=1)
            totals[totals == 0] = 1.0
            self.user_genre_preferences = preferences / totals[:, None]

        self.fitted = True
        return self

    def transform(
        self,
        user_idx: int,
        candidates,
        retrieval_scores: dict[str, dict[int, float]],
        source_candidates: dict[str, list[int]] | None = None,
    ) -> pd.DataFrame:
        if not getattr(self, "fitted", False):
            raise RuntimeError("Call fit() before transform().")

        candidates = list(dict.fromkeys(int(x) for x in candidates))

        result = pd.DataFrame({
            "user_idx": user_idx,
            "item_idx": candidates,
        })

        user_stats = self.user_stats.set_index("user_idx")
        item_stats = self.item_stats.set_index("item_idx")

        user_recent = self.user_recent.set_index("user_idx")
        item_recent = self.item_recent.set_index("item_idx")

        user_row = user_stats.loc[user_idx]
        user_recent_row = user_recent.loc[user_idx]

        result["user_interaction_count"] = user_row["interaction_count"]
        result["user_mean_rating"] = user_row["mean_rating"]
        result["user_rating_std"] = user_row["rating_std"]
        result["user_days_since_last"] = user_row[
            "days_since_last_interaction"
        ]

        for col in user_recent.columns:
            result[f"user_{col}"] = user_recent_row[col]

        item_rows = item_stats.reindex(candidates)
        for col in [
            "interaction_count",
            "mean_rating",
            "rating_std",
            "positive_count",
            "unique_users",
            "bayesian_rating",
            "days_since_last_interaction",
        ]:
            result[f"item_{col}"] = item_rows[col].to_numpy()

        item_recent_rows = item_recent.reindex(candidates)
        for col in item_recent_rows.columns:
            result[f"item_{col}"] = item_recent_rows[col].to_numpy()

        result = result.fillna(0)

        if self.genre_matrix is not None:
            genre_features = genre_cross_features(
                user_idx,
                candidates,
                self.user_genre_preferences,
                self.genre_matrix,
            )
            result = result.merge(
                genre_features, on="item_idx", how="left"
            )

        retrieval_features = retrieval_rank_features(
            candidates,
            retrieval_scores,
            source_candidates,
        )
        result = result.merge(
            retrieval_features, on="item_idx", how="left"
        )

        return result.replace([np.inf, -np.inf], 0).fillna(0)
