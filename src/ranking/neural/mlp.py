"""Numerical-only and categorical-embedding MLP rankers."""
from torch import nn
import torch

try:
    from .layers import CategoricalEmbeddings, build_mlp, categorical_dropout
except ImportError:
    from layers import CategoricalEmbeddings, build_mlp, categorical_dropout


class MLPRanker(nn.Module):
    def __init__(
        self,
        n_numeric,
        cardinalities,
        embedding_dim=32,
        hidden_dims=(128, 64),
        dropout=0.1,
        id_dropout=0.1,
        use_embeddings=True,
    ):
        super().__init__()
        self.cardinalities = list(cardinalities)
        self.id_dropout = float(id_dropout)
        self.use_embeddings = bool(use_embeddings)
        input_dim = int(n_numeric)
        if self.use_embeddings:
            self.embeddings = CategoricalEmbeddings(self.cardinalities, embedding_dim)
            input_dim += len(self.cardinalities) * int(embedding_dim)
        self.mlp = build_mlp(input_dim, hidden_dims, dropout)

    def forward(self, numerical, categorical):
        if self.use_embeddings:
            categorical = categorical_dropout(
                categorical, self.cardinalities, self.id_dropout, self.training
            )
            embeddings = self.embeddings(categorical).flatten(start_dim=1)
            x = torch.cat([numerical, embeddings], dim=1)
        else:
            x = numerical
        return self.mlp(x).squeeze(-1)
