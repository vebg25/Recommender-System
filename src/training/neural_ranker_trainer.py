"""Training, deterministic inference, validation checkpoint selection and persistence."""
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

try:
    from .neural_ranking_dataset import make_ranking_loader
except ImportError:
    from neural_ranking_dataset import make_ranking_loader


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_bce(logits, targets):
    losses = (
        torch.clamp(logits, min=0)
        - logits * targets
        + torch.log1p(torch.exp(-torch.abs(logits)))
    )
    return losses.mean()


@torch.inference_mode()
def predict_neural(model, loader, device):
    model.eval()
    predictions = []
    for numerical, categorical, _ in loader:
        numerical = numerical.to(device)
        categorical = categorical.to(device)
        logits = model(numerical, categorical)
        predictions.append(logits.detach().cpu().numpy().reshape(-1))