import numpy as np

from src.evaluation.ranking import top_k_items


def minmax_normalize(scores):
    """Scale scores between 0 and 1."""

    scores = np.asarray(scores, dtype=np.float64)

    min_score = scores.min()
    max_score = scores.max()

    if max_score == min_score:
        return np.zeros_like(scores)

    return (scores - min_score) / (max_score - min_score)


class HybridRecommender:
    """
    Combine content-based and popularity recommendations.

    alpha = 1.0 -> content only
    alpha = 0.0 -> popularity only
    """

    def __init__(
        self,
        content_model,
        popularity_scores,
        alpha=0.5
    ):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1.")

        self.content_model = content_model
        self.alpha = alpha

        popularity_scores = np.asarray(
            popularity_scores,
            dtype=np.float64
        )

        self.popularity_scores = minmax_normalize(
            np.log1p(popularity_scores)
        )

    def score(self, user_idx):
        content_scores = self.content_model.score(user_idx)

        # Use popularity alone if the user has no content profile.
        if (
            user_idx < 0
            or user_idx >= self.content_model.user_profiles.shape[0]
            or self.content_model.user_profiles[user_idx].nnz == 0
        ):
            return self.popularity_scores.copy()

        content_scores = minmax_normalize(content_scores)

        hybrid_scores = (
            self.alpha * content_scores
            + (1 - self.alpha) * self.popularity_scores
        )

        return hybrid_scores

    def recommend(self, user_idx, seen_items, k=10):
        scores = self.score(user_idx)

        return top_k_items(scores, seen_items, k=k)