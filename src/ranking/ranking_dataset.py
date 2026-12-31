
from __future__ import annotations

import numpy as np
import pandas as pd

from .snapshot_retrievers import (
    SnapshotRetrievers,
    generate_candidates,
)
from .ranking_features import RankingFeatureEngine


def sample_negative_items(
    candidates,
    positive_items,
    n_samples: int | None = None,
    seed: int = 42,
):
    """Sample negatives from retrieved candidates, never from positives."""
    positives = set(int(x) for x in positive_items)
    negatives = [
        int(x) for x in candidates if int(x) not in positives
    ]

    if n_samples is None or n_samples >= len(negatives):
        return negatives

    rng = np.random.default_rng(seed)
    selected = rng.choice(
        negatives, size=n_samples, replace=False
    )
    return selected.astype(int).tolist()


def build_ranking_dataset(
    history: pd.DataFrame,
    future: pd.DataFrame,
    cutoff: int | float,
    snapshot_id: str,
    per_source: int = 50,
    n_users: int | None = None,
    n_items: int | None = None,
    genre_matrix=None,
    retrievers: SnapshotRetrievers | None = None,
    negative_ratio: int | None = None,
    seed: int = 42,
):
    """
    Build one temporal ranking snapshot.

    Returns:
        rows: candidate feature rows and binary labels
        diagnostics: snapshot-level candidate statistics
    """
    history = history.loc[
        history["timestamp"] < cutoff
    ].copy()

    future = future.loc[
        future["timestamp"] >= cutoff
    ].copy()

    if history.empty:
        raise ValueError("Historical snapshot is empty.")

    if future.empty:
        raise ValueError("Future snapshot is empty.")

    n_users = n_users or int(
        max(history["user_idx"].max(), future["user_idx"].max()) + 1
    )
    n_items = n_items or int(
        max(history["item_idx"].max(), future["item_idx"].max()) + 1
    )

    if retrievers is None:
        retrievers = SnapshotRetrievers(
            n_users=n_users,
            n_items=n_items,
            content_matrix=genre_matrix,
        )

    retrievers.fit(history)

    feature_engine = RankingFeatureEngine(
        n_users=n_users,
        n_items=n_items,
        genre_matrix=genre_matrix,
    ).fit(history, cutoff, retrievers)

    positive_future = future.loc[future["rating"] >= 4]

    truth = (
        positive_future.groupby("user_idx")["item_idx"]
        .apply(lambda x: set(x.astype(int)))
        .to_dict()
    )

    rows = []
    candidate_count = 0
    users_with_candidates = 0

    for user_idx in sorted(history["user_idx"].unique()):
        candidates, retrieval_scores, source_candidates = (
            generate_candidates(
                retrievers, int(user_idx), per_source=per_source
            )
        )

        if not candidates:
            continue

        users_with_candidates += 1
        candidate_count += len(candidates)

        positives = truth.get(int(user_idx), set())

        # Labels are based on future interactions, not retrieval.
        selected = candidates
        if negative_ratio is not None:
            negatives = sample_negative_items(
                candidates,
                positives,
                n_samples=max(
                    len(positives) * negative_ratio, 0
                ),
                seed=seed + int(user_idx),
            )
            selected = sorted(set(negatives) | (
                set(candidates) & positives
            ))

        if not selected:
            continue

        features = feature_engine.transform(
            int(user_idx),
            selected,
            retrieval_scores,
            source_candidates,
        )

        features["label"] = features["item_idx"].isin(
            positives
        ).astype(int)

        features["snapshot_id"] = str(snapshot_id)
        features["query_id"] = (
            str(snapshot_id) + "_" + str(int(user_idx))
        )

        rows.append(features)

    if not rows:
        raise ValueError(
            "No ranking rows generated. Check history and candidate coverage."
        )

    dataset = pd.concat(rows, ignore_index=True)
    dataset = dataset.sort_values(
        ["query_id", "item_idx"]
    ).reset_index(drop=True)

    diagnostics = {
        "snapshot_id": str(snapshot_id),
        "cutoff": cutoff,
        "users_with_candidates": users_with_candidates,
        "candidate_rows": candidate_count,
        "final_rows": len(dataset),
        "positive_rows": int(dataset["label"].sum()),
        "negative_rows": int((dataset["label"] == 0).sum()),
        "positive_rate": float(dataset["label"].mean()),
    }

    return dataset, diagnostics
