"""Reusable neural-ranking layers matching Checkpoint 7 Part 1."""
import torch
from torch import nn


def categorical_dropout(categorical, cardinalities, probability=0.1, training=True):
    """Replace categorical IDs with each feature's reserved unknown ID."""
    if not training or probability <= 0:
        return categorical
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0, 1].")
    result = categorical.clone()
    for j, cardinality in enumerate(cardinalities):
        if cardinality < 1:
            raise ValueError("Every categorical cardinality must be positive.")
        mask = torch.rand(len(result), device=result.device) < probability
        result[mask, j] = cardinality - 1
    return result


class CategoricalEmbeddings(nn.Module):
    def __init__(self, cardinalities, embedding_dim=32):
        super().__init__()
        self.cardinalities = list(cardinalities)
        self.embedding_dim = int(embedding_dim)
        if not self.cardinalities or any(c < 1 for c in self.cardinalities):
            raise ValueError("cardinalities must be a non-empty sequence of positive integers.")
        self.tables = nn.ModuleList([
            nn.Embedding(int(cardinality), self.embedding_dim)
            for cardinality in self.cardinalities
        ])
        for table in self.tables:
            nn.init.normal_(table.weight, mean=0.0, std=0.01)

    def forward(self, categorical):
        if categorical.ndim != 2 or categorical.shape[1] != len(self.tables):
            raise ValueError("categorical must have shape [batch, number_of_features].")
        return torch.stack([
            table(categorical[:, j]) for j, table in enumerate(self.tables)
        ], dim=1)

