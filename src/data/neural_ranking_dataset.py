"""Dataset and DataLoader helpers for neural ranking."""
import torch
from torch.utils.data import Dataset, DataLoader


class NeuralRankingDataset(Dataset):
    def __init__(self, numerical, categorical, labels):
        self.numerical = torch.as_tensor(numerical, dtype=torch.float32)
        self.categorical = torch.as_tensor(categorical, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
        if len(self.numerical) != len(self.categorical) or len(self.labels) != len(self.numerical):
            raise ValueError("numerical, categorical, and labels must have equal row counts.")
        if self.numerical.ndim != 2 or self.categorical.ndim != 2:
            raise ValueError("numerical and categorical inputs must be 2-D.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.numerical[idx], self.categorical[idx], self.labels[idx]


def make_ranking_loader(dataset, batch_size=1024, shuffle=True, seed=42, device=None):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    pin_memory = device is not None and torch.device(device).type == "cuda"
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        generator=generator,
        num_workers=0,
        pin_memory=pin_memory,
    )


def make_train_validation_datasets(
    X_num_train, X_cat_train, y_train, X_num_val, X_cat_val, y_val
):
    return (
        NeuralRankingDataset(X_num_train, X_cat_train, y_train),
        NeuralRankingDataset(X_num_val, X_cat_val, y_val),
    )
