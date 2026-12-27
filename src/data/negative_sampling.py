import numpy as np


class NegativeSampler:

    def __init__(
        self,
        interaction_matrix,
        strategy="uniform",
        popularity_power=0.75,
        seed=42,
    ):
        self.matrix = interaction_matrix.tocsr()
        self.strategy = strategy

        self.rng = np.random.default_rng(seed)

        self.n_users, self.n_items = self.matrix.shape

        self.active_items = np.where(
            np.asarray(self.matrix.getnnz(axis=0)) > 0
        )[0]

        popularity = np.asarray(
            self.matrix.getnnz(axis=0)
        ).ravel().astype(float)

        self.popularity = popularity

        probabilities = np.power(
            popularity,
            popularity_power,
        )

        probabilities[popularity == 0] = 0

        if probabilities.sum() > 0:
            probabilities /= probabilities.sum()

        self.popularity_probabilities = probabilities

    def sample(self, user_idx, n_negatives=1):
        seen = set(
            self.matrix[user_idx].indices.tolist()
        )

        candidates = np.array([
            item for item in self.active_items
            if item not in seen
        ])

        if len(candidates) == 0:
            return np.array([], dtype=int)

        count = min(n_negatives, len(candidates))

        if self.strategy == "uniform":
            return self.rng.choice(
                candidates,
                size=count,
                replace=False,
            )

        if self.strategy == "popularity":
            probabilities = self.popularity_probabilities[
                candidates
            ]

            probabilities = probabilities / probabilities.sum()

            return self.rng.choice(
                candidates,
                size=count,
                replace=False,
                p=probabilities,
            )

        raise ValueError(
            f"Unknown sampling strategy: {self.strategy}"
        )

    def sample_triplets(self, positive_matrix):
        """
        Generates (user, positive_item, negative_item) triplets.
        """

        positive_matrix = positive_matrix.tocsr()

        triplets = []

        for user_idx in range(self.n_users):
            positives = positive_matrix[user_idx].indices

            if len(positives) == 0:
                continue

            for positive_item in positives:
                negatives = self.sample(user_idx, 1)

                if len(negatives):
                    triplets.append(
                        (
                            user_idx,
                            positive_item,
                            negatives[0],
                        )
                    )

        return np.asarray(
            triplets,
            dtype=np.int64,
        )