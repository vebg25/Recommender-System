
from __future__ import annotations

import numpy as np
import pandas as pd


def _before_cutoff(history: pd.DataFrame, cutoff: int | float) -> pd.DataFrame:
    return history.loc[history["timestamp"] < cutoff].copy()


def build_entity_statistics(
    history: pd.DataFrame,
    entity_column: str,
    entity_count: int,
    cutoff: int | float,
) -> pd.DataFrame:
    """Build historical statistics for users or items."""
    data = _before_cutoff(history, cutoff)

    if entity_column not in {"user_idx", "item_idx"}:
        raise ValueError("entity_column must be user_idx or item_idx")

    grouped = data.groupby(entity_column).agg(
        interaction_count=("rating", "size"),
        mean_rating=("rating", "mean"),
        rating_std=("rating", "std"),
        positive_count=("rating", lambda x: int((x >= 4).sum())),
        last_interaction=("timestamp", "max"),
        unique_users=("user_idx", "nunique"),
        unique_items=("item_idx", "nunique"),
    )

    result = grouped.reindex(range(entity_count))
    result.index.name = entity_column

    result["interaction_count"] = result["interaction_count"].fillna(0)
    result["positive_count"] = result["positive_count"].fillna(0)
    result["mean_rating"] = result["mean_rating"].fillna(0)
    result["rating_std"] = result["rating_std"].fillna(0)
    result["unique_users"] = result["unique_users"].fillna(0)
    result["unique_items"] = result["unique_items"].fillna(0)

    result["last_interaction"] = result["last_interaction"].fillna(0)
    result["days_since_last_interaction"] = (
        (cutoff - result["last_interaction"]).clip(lower=0) / 86400
    )

    return result.reset_index()


def bayesian_item_ratings(
    item_stats: pd.DataFrame,
    global_mean: float,
    prior_strength: float = 20.0,
) -> pd.DataFrame:
    """Shrink item means towards the global mean."""
    result = item_stats.copy()

    count = result["interaction_count"].to_numpy(dtype=float)
    mean = result["mean_rating"].to_numpy(dtype=float)

    result["bayesian_rating"] = (
        count * mean + prior_strength * global_mean
    ) / np.maximum(count + prior_strength, 1e-12)

    result["bayesian_rating"] = result["bayesian_rating"].fillna(global_mean)
    return result


def recent_activity_counts(
    history: pd.DataFrame,
    entity_column: str,
    entity_count: int,
    cutoff: int | float,
    windows: tuple[int, ...] = (7, 30, 90),
) -> pd.DataFrame:
    """Count interactions in trailing time windows, in days."""
    data = _before_cutoff(history, cutoff)
    result = pd.DataFrame({
        entity_column: np.arange(entity_count)
    })

    for days in windows:
        start = cutoff - days * 86400
        recent = data.loc[data["timestamp"] >= start]

        counts = recent.groupby(entity_column).size()
        result[f"interactions_last_{days}d"] = (
            result[entity_column].map(counts).fillna(0).astype(float)
        )

    return result


def build_global_mean(
    history: pd.DataFrame,
    cutoff: int | float,
    default: float = 3.0,
) -> float:
    data = _before_cutoff(history, cutoff)
    return float(data["rating"].mean()) if len(data) else default
