import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from src.evaluation.ranking import top_k_items


class PopularityRecommender:
    """Recommend items based on positive interaction frequency."""

    def __init__(self):
        self.scores = None

    def fit(self, interaction_matrix: csr_matrix):
        self.scores = np.asarray(
            interaction_matrix.sum(axis=0)
        ).ravel().astype(np.float64)

        return self

    def recommend(self, seen_items, k=10):
        if self.scores is None:
            raise RuntimeError("Call fit() before recommend().")

        return top_k_items(self.scores, seen_items, k=k)


def weighted_rating_scores(train, n_items, m=50):
    """
    Bayesian weighted rating score.

    Uses the global mean as a prior for items with few ratings.
    """
    item_stats = (
        train.groupby("item_idx")["rating"]
        .agg(["count", "mean"])
    )

    global_mean = train["rating"].mean()

    counts = np.zeros(n_items, dtype=np.float64)
    means = np.full(n_items, global_mean, dtype=np.float64)

    valid_items = item_stats.index.to_numpy(dtype=int)

    counts[valid_items] = item_stats["count"].to_numpy()
    means[valid_items] = item_stats["mean"].to_numpy()

    scores = (
        counts / (counts + m) * means
        + m / (counts + m) * global_mean
    )

    return scores


class GlobalScoreRecommender:
    """Recommend items using a precomputed global score array."""

    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float64)

    def recommend(self, seen_items, k=10):
        return top_k_items(self.scores, seen_items, k=k)


def trending_scores(
    train,
    n_items,
    half_life_days=30,
    reference_time=None
):
    """
    Compute time-decayed popularity scores.

    More recent interactions receive higher weights.
    MovieLens timestamps are Unix timestamps in seconds.
    """
    timestamps = train["timestamp"].to_numpy(dtype=np.float64)
    item_ids = train["item_idx"].to_numpy(dtype=int)

    if reference_time is None:
        reference_time = timestamps.max()

    age_days = (reference_time - timestamps) / 86400.0
    age_days = np.maximum(age_days, 0)

    decay_weights = np.exp(
        -np.log(2) * age_days / half_life_days
    )

    scores = np.bincount(
        item_ids,
        weights=decay_weights,
        minlength=n_items
    )

    return scores