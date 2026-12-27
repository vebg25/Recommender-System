import numpy as np
from sklearn.decomposition import TruncatedSVD

from src.evaluation.ranking import top_k_items


class SVDRecommender:

    def __init__(
        self,
        n_components=64,
        random_state=42,
    ):
        self.n_components = n_components
        self.random_state = random_state

        self.model = None
        self.user_factors = None
        self.item_factors = None

    def fit(self, interaction_matrix):
        n_users, n_items = interaction_matrix.shape

        n_components = min(
            self.n_components,
            n_users - 1,
            n_items - 1,
        )

        self.model = TruncatedSVD(
            n_components=n_components,
            random_state=self.random_state,
        )

        self.user_factors = self.model.fit_transform(
            interaction_matrix
        )

        self.item_factors = self.model.components_.T

        return self

    def score(self, user_idx):
        return (
            self.user_factors[user_idx]
            @ self.item_factors.T
        )

    def recommend(
        self,
        user_idx,
        seen_items,
        k=10,
    ):
        return top_k_items(
            self.score(user_idx),
            seen_items,
            k,
        )