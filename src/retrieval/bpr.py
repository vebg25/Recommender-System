import numpy as np
import torch
import torch.nn as nn

from src.evaluation.ranking import top_k_items


class BPRNumPy:

    def __init__(
        self,
        n_factors=64,
        learning_rate=0.01,
        regularization=0.01,
        n_epochs=20,
        seed=42,
    ):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs

        self.rng = np.random.default_rng(seed)

    def fit(
        self,
        interaction_matrix,
        sampler,
    ):
        n_users, n_items = interaction_matrix.shape

        self.user_factors = self.rng.normal(
            0, 0.1,
            (n_users, self.n_factors),
        )

        self.item_factors = self.rng.normal(
            0, 0.1,
            (n_items, self.n_factors),
        )

        for _ in range(self.n_epochs):

            triplets = sampler.sample_triplets(
                interaction_matrix
            )

            self.rng.shuffle(triplets)

            for u, positive, negative in triplets:
                user_vector = self.user_factors[u].copy()
                positive_vector = self.item_factors[positive].copy()
                negative_vector = self.item_factors[negative].copy()

                x = user_vector @ (
                    positive_vector - negative_vector
                )

                # Stable sigmoid(-x)
                gradient = 1.0 / (
                    1.0 + np.exp(np.clip(x, -50, 50))
                )

                self.user_factors[u] += self.learning_rate * (
                    gradient * (
                        positive_vector - negative_vector
                    )
                    - self.regularization * user_vector
                )

                self.item_factors[positive] += self.learning_rate * (
                    gradient * user_vector
                    - self.regularization * positive_vector
                )

                self.item_factors[negative] += self.learning_rate * (
                    -gradient * user_vector
                    - self.regularization * negative_vector
                )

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


class BPRMF(nn.Module):

    def __init__(
        self,
        n_users,
        n_items,
        embedding_dim=64,
        regularization=0.01,
    ):
        super().__init__()

        self.user_embedding = nn.Embedding(
            n_users,
            embedding_dim,
        )

        self.item_embedding = nn.Embedding(
            n_items,
            embedding_dim,
        )

        self.regularization = regularization

        nn.init.normal_(
            self.user_embedding.weight,
            std=0.1,
        )

        nn.init.normal_(
            self.item_embedding.weight,
            std=0.1,
        )

    def forward(
        self,
        users,
        positive_items,
        negative_items,
    ):
        user_vectors = self.user_embedding(users)

        positive_vectors = self.item_embedding(
            positive_items
        )

        negative_vectors = self.item_embedding(
            negative_items
        )

        positive_scores = (
            user_vectors * positive_vectors
        ).sum(dim=1)

        negative_scores = (
            user_vectors * negative_vectors
        ).sum(dim=1)

        return (
            positive_scores,
            negative_scores,
            user_vectors,
            positive_vectors,
            negative_vectors,
        )

    def predict_user(self, user_idx):
        user = torch.tensor(
            [user_idx],
            dtype=torch.long,
            device=self.user_embedding.weight.device,
        )

        with torch.no_grad():
            user_vector = self.user_embedding(user)

            scores = (
                user_vector
                @ self.item_embedding.weight.T
            )

        return scores.squeeze(0).cpu().numpy()


class BPRAdapter:

    def __init__(self, model):
        self.model = model

    def score(self, user_idx):
        return self.model.predict_user(user_idx)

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