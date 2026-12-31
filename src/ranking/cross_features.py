
from __future__ import annotations

import numpy as np
import pandas as pd


def genre_cross_features(
    user_idx: int,
    candidates,
    preferences: np.ndarray,
    genre_matrix: np.ndarray,
) -> pd.DataFrame:
    """Calculate user-genre affinity for every candidate."""
    candidates = np.asarray(list(candidates), dtype=int)

    if len(candidates) == 0:
        return pd.DataFrame(columns=[
            "item_idx", "genre_affinity", "genre_match_count"
        ])

    user_profile = np.asarray(preferences[user_idx], dtype=float)
    item_genres = genre_matrix[candidates]
    item_genres = (
        item_genres.toarray()
        if hasattr(item_genres, "toarray")
        else np.asarray(item_genres)
    )

    affinity = item_genres @ user_profile
    match_count = (item_genres > 0).sum(axis=1)

    return pd.DataFrame({
        "item_idx": candidates,
        "genre_affinity": affinity,
        "genre_match_count": match_count.astype(float),
    })


def retrieval_rank_features(
    candidates,
    retrieval_scores: dict[str, dict[int, float]],
    source_candidates: dict[str, list[int]] | None = None,
) -> pd.DataFrame:
    """Create per-source scores, ranks and candidate-source indicators."""
    candidates = list(dict.fromkeys(int(x) for x in candidates))
    result = pd.DataFrame({"item_idx": candidates})

    for source, scores in retrieval_scores.items():
        score_col = f"{source}_score"
        rank_col = f"{source}_rank"
        present_col = f"{source}_retrieved"

        values = np.array([
            float(scores.get(item, 0.0)) for item in candidates
        ])

        result[score_col] = values

        order = np.argsort(-values, kind="stable")
        ranks = np.empty(len(candidates), dtype=float)
        ranks[order] = np.arange(1, len(candidates) + 1)

        present = (
            set(source_candidates.get(source, []))
            if source_candidates is not None else
            {item for item, score in scores.items() if score != 0}
        )

        result[rank_col] = np.where(
            [item in present for item in candidates],
            ranks,
            0.0,
        )
        result[present_col] = [
            float(item in present) for item in candidates
        ]

    rank_columns = [
        col for col in result.columns if col.endswith("_rank")
    ]
    score_columns = [
        col for col in result.columns if col.endswith("_score")
    ]

    result["best_retrieval_rank"] = (
        result[rank_columns].replace(0, np.nan).min(axis=1)
        if rank_columns else 0.0
    )
    result["best_retrieval_rank"] = (
        result["best_retrieval_rank"].fillna(0)
    )

    result["max_retrieval_score"] = (
        result[score_columns].max(axis=1)
        if score_columns else 0.0
    )

    result["retrieval_source_count"] = (
        result[[c for c in result.columns if c.endswith("_retrieved")]]
        .sum(axis=1)
        if source_candidates or retrieval_scores else 0.0
    )

    return result
