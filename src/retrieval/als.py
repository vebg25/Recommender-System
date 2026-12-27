import numpy as np
from implicit.als import AlternatingLeastSquares

from src.evaluation.ranking import top_k_items


class ImplicitALS:

    def __init__(
        self,
        factors=64,
        regularization=0.01,
        iterations=20,
        alpha=40,
        random_state=42,
    ):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.random_state = random_state

        self.model = None
        self.user_item = None

    def fit(self, interaction_matrix):
        self.user_item = interaction_matrix.tocsr().astype(
            np.float32
        )

        weighted = self.user_item * self.alpha

        self.model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )

        # implicit expects item-user input for fitting.
        self.model.fit(weighted.T.tocsr())

        return self

    def score(self, user_idx):
        return (
            self.model.user_factors[user_idx]
            @ self.model.item_factors.T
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