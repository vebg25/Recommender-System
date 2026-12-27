from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from src.evaluation.ranking import top_k_items


class CollaborativeFiltering:
    """
    Item-item collaborative filtering recommender.

    Uses item-item cosine similarity to generate recommendations
    from a user-item interaction matrix.
    """

    def __init__(self, top_k_neighbors: int = 50):
        self.top_k_neighbors = top_k_neighbors
        self.interactions = None
        self.similarity_matrix = None

    def fit(self, interaction_matrix: sparse.spmatrix):
        """
        Fit the recommender using a user-item interaction matrix.

        Parameters
        ----------
        interaction_matrix : scipy sparse matrix
            Rows represent users and columns represent items.
        """
        self.interactions = interaction_matrix.tocsr().astype(np.float32)

        # Transpose so each row represents an item.
        item_users = self.interactions.T.tocsr()

        # Calculate item-item cosine similarity.
        similarity = cosine_similarity(
            item_users,
            dense_output=False
        ).tocsr()

        # Remove self-similarity.
        similarity.setdiag(0)
        similarity.eliminate_zeros()

        # Keep only top-K neighbors per item.
        self.similarity_matrix = self._prune_neighbors(
            similarity,
            self.top_k_neighbors
        )

        return self

    @staticmethod
    def _prune_neighbors(
        similarity: sparse.csr_matrix,
        top_k: int
    ) -> sparse.csr_matrix:
        """Keep only the strongest top-K similarities per item."""

        similarity = similarity.tocsr()
        rows, cols, values = [], [], []

        for row in range(similarity.shape[0]):
            start = similarity.indptr[row]
            end = similarity.indptr[row + 1]

            row_indices = similarity.indices[start:end]
            row_values = similarity.data[start:end]

            if len(row_values) == 0:
                continue

            k = min(top_k, len(row_values))
            selected = np.argpartition(row_values, -k)[-k:]

            rows.extend([row] * k)
            cols.extend(row_indices[selected])
            values.extend(row_values[selected])

        pruned = sparse.csr_matrix(
            (values, (rows, cols)),
            shape=similarity.shape,
            dtype=np.float32
        )

        return pruned

    def score(self, user_id: int) -> np.ndarray:
        """
        Generate scores for all items for a given user.
        """
        if self.interactions is None:
            raise RuntimeError("Call fit() before score().")

        if not 0 <= user_id < self.interactions.shape[0]:
            raise ValueError(f"Invalid user_id: {user_id}")

        user_interactions = self.interactions.getrow(user_id)

        scores = user_interactions @ self.similarity_matrix

        return np.asarray(scores.toarray()).ravel()

    def recommend(
        self,
        user_id: int,
        k: int = 10
    ) -> list[tuple[int, float]]:
        """
        Recommend top-K unseen items for a user.

        Returns
        -------
        list of (item_id, score)
        """
        scores = self.score(user_id)

        seen_items = self.interactions.getrow(user_id).indices

        return top_k_items(
            scores=scores,
            seen_items=seen_items,
            k=k
        )