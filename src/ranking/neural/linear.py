"""Linear neural ranker."""
from torch import nn


class LinearRanker(nn.Module):
    def __init__(self, n_numeric):
        super().__init__()
        self.linear = nn.Linear(int(n_numeric), 1)

    def forward(self, numerical, categorical):
        # categorical is accepted for a consistent ranker interface.
        return self.linear(numerical).squeeze(-1)
