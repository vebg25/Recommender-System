"""Exact inner-product vector search.
Approximate indexes are introduced in Checkpoint 5.
"""

import numpy as np


class ExactVectorSearch:

    def __init__(
        self,
        item_vectors,
        item_ids=None,
        normalize=True
    ):
        vectors = np.asarray(
            item_vectors,
            dtype=np.float32
        )

        if vectors.ndim != 2:
            raise ValueError(
                "item_vectors must be a 2D array."
            )

        if normalize:
            norms = np.linalg.norm(
                vectors,
                axis=1,
                keepdims=True
            )

            vectors = vectors / np.maximum(
                norms,
                1e-12
            )

        self.item_vectors = np.ascontiguousarray(
            vectors
        )

        if item_ids is None:
            self.item_ids = np.arange(
                len(vectors),
                dtype=np.int64
            )
        else:
            self.item_ids = np.asarray(item_ids)

        if len(self.item_ids) != len(vectors):
            raise ValueError(
                "item_ids length must match item_vectors."
            )

    def search(
        self,
        query_vectors,
        k=10,
        exclude_ids=None
    ):
        queries = np.asarray(
            query_vectors,
            dtype=np.float32
        )

        if queries.ndim == 1:
            queries = queries[None, :]

        if queries.shape[1] != self.item_vectors.shape[1]:
            raise ValueError(
                "Embedding dimension mismatch."
            )

        norms = np.linalg.norm(
            queries,
            axis=1,
            keepdims=True
        )

        queries = queries / np.maximum(
            norms,
            1e-12
        )

        scores = queries @ self.item_vectors.T

        ids_out = []
        scores_out = []

        for row_idx, row in enumerate(scores):
            valid = np.ones(
                len(self.item_ids),
                dtype=bool
            )

            if exclude_ids is not None:
                if (
                    len(exclude_ids) == len(queries)
                    and len(exclude_ids) > 0
                    and isinstance(
                        exclude_ids[0],
                        (list, tuple, set, np.ndarray)
                    )
                ):
                    exclusions = exclude_ids[row_idx]
                else:
                    exclusions = exclude_ids

                valid &= ~np.isin(
                    self.item_ids,
                    list(exclusions)
                )

            candidates = np.flatnonzero(valid)

            n = min(
                max(0, k),
                len(candidates)
            )

            if n:
                idx = candidates[
                    np.argpartition(
                        -row[candidates],
                        n - 1
                    )[:n]
                ]

                idx = idx[
                    np.argsort(
                        -row[idx],
                        kind="stable"
                    )
                ]
            else:
                idx = np.array([], dtype=int)

            ids_out.append(
                self.item_ids[idx].tolist()
            )

            scores_out.append(
                row[idx].tolist()
            )

        return ids_out, scores_out

    def search_one(
        self,
        query_vector,
        k=10,
        seen_item_ids=None
    ):
        query = np.asarray(
            query_vector,
            dtype=np.float32
        ).reshape(1, -1)

        query_norm = max(
            float(np.linalg.norm(query)),
            1e-12
        )

        query = query / query_norm

        scores = (
            query @ self.item_vectors.T
        )

        valid = np.ones(
            len(self.item_ids),
            dtype=bool
        )

        if seen_item_ids is not None:
            valid &= ~np.isin(
                self.item_ids,
                list(seen_item_ids)
            )

        candidates = np.flatnonzero(valid)

        idx = candidates[
            np.argsort(
                -scores.ravel()[candidates],
                kind="stable"
            )[:k]
        ]

        return (
            self.item_ids[idx].tolist(),
            scores.ravel()[idx].tolist()
        )