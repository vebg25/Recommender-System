"""Feature towers with optional ID embeddings and residual fusion."""

import torch
from torch import nn
import torch.nn.functional as F


class AdvancedTwoTower(nn.Module):

    def __init__(
        self,
        user_feature_dim,
        item_feature_dim,
        n_users=None,
        n_items=None,
        embedding_dim=64,
        hidden_dim=128,
        use_id=True,
        dropout=0.1
    ):
        super().__init__()

        self.use_id = use_id

        def mlp(input_dim):
            return nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embedding_dim)
            )

        self.user_features = mlp(
            user_feature_dim
        )

        self.item_features = mlp(
            item_feature_dim
        )

        if use_id:
            if n_users is None or n_items is None:
                raise ValueError(
                    "n_users and n_items are required when use_id=True."
                )

            self.user_id = nn.Embedding(
                n_users,
                embedding_dim
            )

            self.item_id = nn.Embedding(
                n_items,
                embedding_dim
            )

            nn.init.normal_(
                self.user_id.weight,
                std=0.01
            )

            nn.init.normal_(
                self.item_id.weight,
                std=0.01
            )

    def encode_users(
        self,
        features,
        ids=None
    ):
        x = self.user_features(
            features.float()
        )

        if self.use_id:
            if ids is None:
                raise ValueError(
                    "User IDs are required."
                )

            x = x + self.user_id(ids)

        return F.normalize(x, dim=-1)

    def encode_items(
        self,
        features,
        ids=None
    ):
        x = self.item_features(
            features.float()
        )

        if self.use_id:
            if ids is None:
                raise ValueError(
                    "Item IDs are required."
                )

            x = x + self.item_id(ids)

        return F.normalize(x, dim=-1)