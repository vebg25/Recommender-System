
from __future__ import annotations

import numpy as np
import pandas as pd

from .snapshot_retrievers import generate_candidates


class RankingService:
    def __init__(
        self,
        retrievers,
        feature_engine,
        ranker,
        feature_names: list[str],
    ):
        self.retrievers = retrievers
        self.feature_engine = feature_engine
        self.ranker = ranker
        self.feature_names = list(feature_names)

    def recommend(
        self,
        user_idx: int,
        k: int = 10,
        blocked_items=None,
    ) -> pd.DataFrame:
        candidates, retrieval_scores, source_candidates = (
            generate_candidates(
                self.retrievers,
                user_idx,
                per_source=100,
            )
        )

        blocked = set(blocked_items or [])
        candidates = [
            item for item in candidates if item not in blocked
        ]

        if not candidates:
            return pd.DataFrame(
                columns=["user_idx", "item_idx", "score", "rank"]
            )

        features = self.feature_engine.transform(
            user_idx,
            candidates,
            retrieval_scores,
            source_candidates,
        )

        X = features.reindex(
            columns=self.feature_names,
            fill_value=0,
        ).replace([np.inf, -np.inf], 0).fillna(0)

        scores = np.asarray(self.ranker.predict(X))

        result = features[["user_idx", "item_idx"]].copy()
        result["score"] = scores

        result = result.sort_values(
            "score", ascending=False, kind="stable"
        ).head(k).reset_index(drop=True)

        result["rank"] = np.arange(1, len(result) + 1)
        return result

    def score_candidates(
        self,
        user_idx: int,
        candidates,
        retrieval_scores,
        source_candidates=None,
    ) -> pd.DataFrame:
        """Score an externally supplied candidate set."""
        features = self.feature_engine.transform(
            user_idx,
            candidates,
            retrieval_scores,
            source_candidates,
        )

        X = features.reindex(
            columns=self.feature_names,
            fill_value=0,
        ).replace([np.inf, -np.inf], 0).fillna(0)

        result = features[["user_idx", "item_idx"]].copy()
        result["score"] = self.ranker.predict(X)

        return result.sort_values(
            "score", ascending=False
        ).reset_index(drop=True)
