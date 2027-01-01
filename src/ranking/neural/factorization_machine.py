"""Factorization-machine ranker matching Checkpoint 7 Part 1."""
from torch import nn
import torch

try:
    from .layers import (
        CategoricalEmbeddings, NumericalEmbeddings, FMInteraction, categorical_dropout
    )
    from .wide_deep import WideBranch
except ImportError:
    from layers import (
        CategoricalEmbeddings, NumericalEmbeddings, FMInteraction, categorical_dropout
    )
    from wide_deep import WideBranch


class FMRanker(nn.Module):
    def __init__(self, n_numeric, cardinalities, embedding_dim=16, id_dropout=0.1):
        super().__init__()
        self.cardinalities = list(cardinalities)
        self.id_dropout = float(id_dropout)
        self.linear = WideBranch(n_numeric, cardinalities, use_cross=False)
        self.numeric_embeddings = NumericalEmbeddings(n_numeric, embedding_dim)
        self.categorical_embeddings = CategoricalEmbeddings(cardinalities, embedding_dim)
        self.fm = FMInteraction()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward_components(self, numerical, categorical):
        categorical = categorical_dropout(
            categorical, self.cardinalities, self.id_dropout, self.training
        )
        linear_score = self.linear(numerical, categorical)
        numeric_fields = self.numeric_embeddings(numerical)
        categorical_fields = self.categorical_embeddings(categorical)
        fields = torch.cat([numeric_fields, categorical_fields], dim=1)
        interaction_score = self.fm(fields)
        return linear_score, interaction_score

    def forward(self, numerical, categorical):
        linear, interaction = self.forward_components(numerical, categorical)
        return self.bias + linear + interaction
