"""ID-based two-tower retrieval model."""

import torch
from torch import nn
import torch.nn.functional as F


class TwoTower(nn.Module):

    def __init__(
        self,
        n_users,
        n_items,
        embedding_dim=64,
        hidden_dim=128,
        dropout=0.1
    ):
        super().__init__()

        self.user_embedding = nn.Embedding(
            n_users,
            embedding_dim
        )

        self.item_embedding = nn.Embedding(
            n_items,
            embedding_dim
        )

        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )

        self.item_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def encode_users(self, user_ids):
        x = self.user_embedding(user_ids)
        x = self.user_tower(x)

        return F.normalize(x, dim=-1)

    def encode_items(self, item_ids):
        x = self.item_embedding(item_ids)
        x = self.item_tower(x)

        return F.normalize(x, dim=-1)

    def forward(
        self,
        user_ids,
        item_ids
    ):
        return (
            self.encode_users(user_ids),
            self.encode_items(item_ids)
        )