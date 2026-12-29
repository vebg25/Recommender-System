"""Feature-based towers for cold-start-capable representations."""

import torch
from torch import nn
import torch.nn.functional as F


class FeatureTower(nn.Module):

    def __init__(
        self,
        user_feature_dim,
        item_feature_dim,
        embedding_dim=64,
        hidden_dim=128,
        dropout=0.1
    ):
        super().__init__()

        def tower(input_dim):
            return nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embedding_dim)
            )

        self.user_tower = tower(
            user_feature_dim
        )

        self.item_tower = tower(
            item_feature_dim
        )

    def encode_users(self, features):
        return F.normalize(
            self.user_tower(features.float()),
            dim=-1
        )

    def encode_items(self, features):
        return F.normalize(
            self.item_tower(features.float()),
            dim=-1
        )

    def forward(
        self,
        user_features,
        item_features
    ):
        return (
            self.encode_users(user_features),
            self.encode_items(item_features)
        )


FeatureTwoTower = FeatureTower