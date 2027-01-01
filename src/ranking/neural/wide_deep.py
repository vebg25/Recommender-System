"""Wide & Deep ranker and deterministic user-item feature hashing."""
from torch import nn

try:
    from .layers import CategoricalEmbeddings, build_mlp, categorical_dropout
except ImportError:
    from layers import CategoricalEmbeddings, build_mlp, categorical_dropout


def hash_user_item_cross(categorical, n_buckets=32768):
    if categorical.ndim != 2 or categorical.shape[1] < 2:
        raise ValueError("categorical must contain user_idx and item_idx columns.")
    if n_buckets <= 0:
        raise ValueError("n_buckets must be positive.")
    users = categorical[:, 0]
    items = categorical[:, 1]
    return (users * 73856093 + items * 19349663) % int(n_buckets)


class WideBranch(nn.Module):
    def __init__(self, n_numeric, cardinalities, n_buckets=32768, use_cross=True):
        super().__init__()
        self.n_buckets = int(n_buckets)
        self.use_cross = bool(use_cross)
        self.numeric_linear = nn.Linear(int(n_numeric), 1, bias=False)
        self.category_weights = nn.ModuleList([
            nn.Embedding(int(cardinality), 1) for cardinality in cardinalities
        ])
        for table in self.category_weights:
            nn.init.zeros_(table.weight)
        if self.use_cross:
            self.cross_weights = nn.Embedding(self.n_buckets, 1)
            nn.init.zeros_(self.cross_weights.weight)

    def forward(self, numerical, categorical):
        output = self.numeric_linear(numerical)
        for j, table in enumerate(self.category_weights):
            output = output + table(categorical[:, j])
        if self.use_cross:
            crossed = hash_user_item_cross(categorical, self.n_buckets)
            output = output + self.cross_weights(crossed)
        return output.squeeze(-1)