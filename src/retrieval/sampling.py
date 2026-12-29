"""Negative sampling utilities."""

import numpy as np


class NegativeSampler:

    def __init__(
        self,
        R_positive,
        seed=42,
        popularity_power=0.75
    ):
        self.R = R_positive.tocsr()

        self.rng = np.random.default_rng(seed)

        counts = np.asarray(
            self.R.sum(axis=0)
        ).ravel().astype(float)

        weights = (
            np.maximum(counts, 1)
            ** popularity_power
        )

        self.probabilities = (
            weights / weights.sum()
        )

        self.n_items = self.R.shape[1]

    def sample(
        self,
        users,
        n_negatives=1
    ):
        users = np.asarray(
            users,
            dtype=int
        )

        result = np.empty(
            (len(users), n_negatives),
            dtype=np.int64
        )

        for j, user in enumerate(users):
            seen = set(
                self.R.indices[
                    self.R.indptr[user]:
                    self.R.indptr[user + 1]
                ]
            )

            for n in range(n_negatives):
                for _ in range(1000):
                    item = int(
                        self.rng.choice(
                            self.n_items,
                            p=self.probabilities
                        )
                    )

                    if item not in seen:
                        break

                else:
                    raise RuntimeError(
                        f"No unseen negative available for user {user}"
                    )

                result[j, n] = item

        return result


def positive_pairs(R_positive):
    coo = R_positive.tocoo()

    return np.column_stack(
        [coo.row, coo.col]
    ).astype(np.int64)