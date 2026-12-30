from pathlib import Path

import faiss
import numpy as np


class ANNRetrievalService:

    def __init__(
        self,
        index,
        normalize=True
    ):

        self.index = index

        self.dimension = index.d

        self.normalize = normalize

    def prepare_queries(self, queries):

        queries = np.asarray(
            queries,
            dtype=np.float32
        )

        if queries.ndim == 1:

            queries = queries.reshape(
                1, -1
            )

        if queries.ndim != 2:

            raise ValueError(
                "Queries must be 1D or 2D"
            )

        if queries.shape[1] != self.dimension:

            raise ValueError(
                "Embedding dimension mismatch"
            )

        if not np.isfinite(queries).all():

            raise ValueError(
                "Invalid embedding values"
            )

        queries = np.array(
            queries,
            dtype=np.float32,
            order="C",
            copy=True
        )

        if self.normalize:

            norms = np.linalg.norm(
                queries,
                axis=1
            )

            if np.any(norms == 0):

                raise ValueError(
                    "Zero-norm query"
                )

            faiss.normalize_L2(queries)

        return queries

    def search(
        self,
        query,
        k=10,
        excluded_ids=None
    ):

        if k < 1:

            raise ValueError(
                "k must be positive"
            )

        query = self.prepare_queries(
            query
        )

        if len(query) != 1:

            raise ValueError(
                "Use batch_search for multiple queries"
            )

        excluded_ids = set(
            [] if excluded_ids is None
            else excluded_ids
        )

        if self.index.ntotal == 0:

            return [], []

        search_k = min(
            self.index.ntotal,
            k + len(excluded_ids)
        )

        while True:

            scores, ids = self.index.search(
                query,
                search_k
            )

            results = [

                (int(item), float(score))

                for item, score in zip(
                    ids[0],
                    scores[0]
                )

                if item >= 0

                and item not in excluded_ids
            ]

            if (
                len(results) >= k

                or

                search_k >= self.index.ntotal
            ):

                results = results[:k]

                return (

                    [i for i, _ in results],

                    [s for _, s in results]
                )

            search_k = min(

                self.index.ntotal,

                search_k * 2
            )

    def batch_search(
        self,
        queries,
        k=10
    ):

        if k < 1:

            raise ValueError(
                "k must be positive"
            )

        queries = self.prepare_queries(
            queries
        )

        scores, ids = self.index.search(
            queries,
            k
        )

        return ids, scores

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(path)
        )

    @classmethod
    def load(
        cls,
        path,
        normalize=True
    ):

        index = faiss.read_index(
            str(path)
        )

        return cls(
            index,
            normalize
        )

    @property
    def size(self):

        return self.index.ntotal