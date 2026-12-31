
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize


class SnapshotRetrievers:
    def __init__(
        self,
        n_users: int,
        n_items: int,
        positive_threshold: float = 4.0,
        content_matrix=None,
        user_factors=None,
        item_factors=None,
        item_neighbors: int = 100,
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.positive_threshold = positive_threshold
        self.content_matrix = content_matrix
        self.user_factors = user_factors
        self.item_factors = item_factors
        self.item_neighbors = item_neighbors

    def fit(self, history):
        data = history.loc[
            history["rating"] >= self.positive_threshold
        ].copy()

        self.R = sp.csr_matrix(
            (
                np.ones(len(data), dtype=np.float32),
                (data["user_idx"], data["item_idx"]),
            ),
            shape=(self.n_users, self.n_items),
        )
        self.R.data[:] = 1.0
        self.R.eliminate_zeros()

        self.popularity = np.asarray(
            self.R.sum(axis=0)
        ).ravel().astype(float)

        # Item-item cosine similarity.
        item_users = normalize(self.R.T, axis=1)
        similarity = item_users @ item_users.T
        similarity.setdiag(0)
        similarity = similarity.tocsr()

        # Retain only the strongest neighbours per item.
        pruned = sp.lil_matrix(similarity.shape, dtype=np.float32)

        for item in range(self.n_items):
            start, end = similarity.indptr[item:item + 2]
            indices = similarity.indices[start:end]
            values = similarity.data[start:end]

            if len(values) == 0:
                continue

            keep = np.argsort(-values)[:self.item_neighbors]
            pruned.rows[item] = indices[keep].tolist()
            pruned.data[item] = values[keep].astype(float).tolist()

        self.item_similarity = pruned.tocsr()
        self.item_similarity.eliminate_zeros()

        if self.content_matrix is not None:
            self.content_matrix = normalize(
                sp.csr_matrix(self.content_matrix), axis=1
            )

        self.fitted = True
        return self

    def score(self, user_idx: int) -> dict[str, np.ndarray]:
        if not getattr(self, "fitted", False):
            raise RuntimeError("Call fit(history) before score().")

        user_history = self.R[user_idx]

        popularity = self.popularity.copy()
        item_cf = np.asarray(
            user_history @ self.item_similarity
        ).ravel()

        scores = {
            "popularity": popularity,
            "item_cf": item_cf,
        }

        if self.content_matrix is not None:
            profile = user_history @ self.content_matrix
            content_scores = np.asarray(
                profile @ self.content_matrix.T
            ).ravel()
            scores["content"] = content_scores

        if self.user_factors is not None and self.item_factors is not None:
            scores["als"] = (
                np.asarray(self.user_factors[user_idx])
                @ np.asarray(self.item_factors).T
            )

        # Do not recommend historically observed items.
        seen = user_history.indices
        for values in scores.values():
            values[seen] = -np.inf

        return scores


def generate_candidates(
    retrievers: SnapshotRetrievers,
    user_idx: int,
    per_source: int = 50,
) -> tuple[list[int], dict[str, dict[int, float]], dict[str, list[int]]]:
    """Return candidate union, source score maps and source candidate lists."""
    all_scores = retrievers.score(user_idx)

    source_scores = {}
    source_candidates = {}
    candidate_union = set()

    for source, scores in all_scores.items():
        finite = np.flatnonzero(np.isfinite(scores))
        if len(finite) == 0:
            source_scores[source] = {}
            source_candidates[source] = []
            continue

        order = finite[np.argsort(-scores[finite], kind="stable")]
        selected = order[:per_source].astype(int).tolist()

        source_candidates[source] = selected
        source_scores[source] = {
            int(item): float(scores[item]) for item in selected
        }
        candidate_union.update(selected)

    return (
        sorted(candidate_union),
        source_scores,
        source_candidates,
    )
