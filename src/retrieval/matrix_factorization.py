import numpy as np

from src.evaluation.ranking import top_k_items


class SGDMatrixFactorization:

    def __init__(
        self,
        n_factors=64,
        learning_rate=0.005,
        regularization=0.02,
        n_epochs=20,
        seed=42,
    ):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs

        self.rng = np.random.default_rng(seed)

    def fit(self, ratings, n_users, n_items):
        self.user_factors = self.rng.normal(
            0, 0.1,
            (n_users, self.n_factors),
        )

        self.item_factors = self.rng.normal(
            0, 0.1,
            (n_items, self.n_factors),
        )

        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)

        self.global_mean = ratings["rating"].mean()

        for _ in range(self.n_epochs):
            shuffled = ratings.sample(
                frac=1,
                random_state=int(
                    self.rng.integers(0, 1_000_000)
                ),
            )

            for row in shuffled.itertuples():
                u = int(row.user_idx)
                i = int(row.item_idx)
                rating = float(row.rating)

                prediction = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + self.user_factors[u]
                    @ self.item_factors[i]
                )

                error = rating - prediction

                user_vector = self.user_factors[u].copy()
                item_vector = self.item_factors[i].copy()

                self.user_bias[u] += self.learning_rate * (
                    error
                    - self.regularization * self.user_bias[u]
                )

                self.item_bias[i] += self.learning_rate * (
                    error
                    - self.regularization * self.item_bias[i]
                )

                self.user_factors[u] += self.learning_rate * (
                    error * item_vector
                    - self.regularization * user_vector
                )

                self.item_factors[i] += self.learning_rate * (
                    error * user_vector
                    - self.regularization * item_vector
                )

        return self

    def score(self, user_idx):
        scores = (
            self.global_mean
            + self.user_bias[user_idx]
            + self.item_bias
            + self.item_factors @ self.user_factors[user_idx]
        )

        return scores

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