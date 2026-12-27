import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

from src.retrieval.bpr import BPRMF
from src.data.negative_sampling import NegativeSampler


def bpr_loss(
    positive_scores,
    negative_scores,
    user_vectors,
    positive_vectors,
    negative_vectors,
    regularization,
):
    ranking_loss = -F.logsigmoid(
        positive_scores - negative_scores
    ).mean()

    reg_loss = (
        user_vectors.pow(2).sum(dim=1)
        + positive_vectors.pow(2).sum(dim=1)
        + negative_vectors.pow(2).sum(dim=1)
    ).mean()

    return ranking_loss + regularization * reg_loss


def train_bpr_torch(
    interaction_matrix,
    embedding_dim=64,
    learning_rate=0.001,
    regularization=0.01,
    batch_size=1024,
    n_epochs=20,
    sampling_strategy="uniform",
    seed=42,
    device=None,
):
    """
    Train PyTorch BPR matrix factorization.

    Returns:
        model
        training_history
    """

    torch.manual_seed(seed)
    np.random.seed(seed)

    if device is None:
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    interaction_matrix = interaction_matrix.tocsr()

    n_users, n_items = interaction_matrix.shape

    sampler = NegativeSampler(
        interaction_matrix,
        strategy=sampling_strategy,
        seed=seed,
    )

    model = BPRMF(
        n_users=n_users,
        n_items=n_items,
        embedding_dim=embedding_dim,
        regularization=regularization,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    history = []

    for epoch in range(n_epochs):

        triplets = sampler.sample_triplets(
            interaction_matrix
        )

        if len(triplets) == 0:
            raise ValueError(
                "No valid training triplets generated."
            )

        dataset = TensorDataset(
            torch.tensor(
                triplets[:, 0],
                dtype=torch.long,
            ),
            torch.tensor(
                triplets[:, 1],
                dtype=torch.long,
            ),
            torch.tensor(
                triplets[:, 2],
                dtype=torch.long,
            ),
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        model.train()

        epoch_loss = 0.0
        batches = 0

        for users, positives, negatives in loader:

            users = users.to(device)
            positives = positives.to(device)
            negatives = negatives.to(device)

            optimizer.zero_grad()

            (
                positive_scores,
                negative_scores,
                user_vectors,
                positive_vectors,
                negative_vectors,
            ) = model(
                users,
                positives,
                negatives,
            )

            loss = bpr_loss(
                positive_scores,
                negative_scores,
                user_vectors,
                positive_vectors,
                negative_vectors,
                regularization,
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        average_loss = epoch_loss / max(batches, 1)

        history.append({
            "epoch": epoch + 1,
            "loss": average_loss,
        })

        print(
            f"Epoch {epoch + 1}/{n_epochs} "
            f"- BPR Loss: {average_loss:.5f}"
        )

    return model, history