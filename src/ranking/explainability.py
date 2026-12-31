
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
from math import factorial


def exact_shapley(
    model,
    x: np.ndarray,
    baseline: np.ndarray,
) -> np.ndarray:
    """
    Exact Shapley values for a single observation.

    Computational complexity is exponential. Use only for a
    small number of features.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    baseline = np.asarray(baseline, dtype=float).reshape(-1)

    if len(x) != len(baseline):
        raise ValueError("x and baseline must have equal dimensions.")

    n_features = len(x)
    if n_features > 15:
        raise ValueError(
            "Exact Shapley is expensive above 15 features."
        )

    def value(mask):
        sample = baseline.copy()
        for j in range(n_features):
            if mask & (1 << j):
                sample[j] = x[j]
        return float(np.asarray(
            model.predict(sample.reshape(1, -1))
        ).ravel()[0])

    values = {}
    for mask in range(1 << n_features):
        values[mask] = value(mask)

    shap_values = np.zeros(n_features, dtype=float)
    factorial = np.math.factorial

    for feature in range(n_features):
        for mask in range(1 << n_features):
            if mask & (1 << feature):
                continue

            size = int(mask.bit_count())
            weight = (
                factorial(size)
                * factorial(n_features - size - 1)
                / factorial(n_features)
            )

            with_feature = mask | (1 << feature)
            shap_values[feature] += weight * (
                values[with_feature] - values[mask]
            )

    return shap_values


def tree_shap_values(
    model,
    X: pd.DataFrame,
):
    """Calculate SHAP values for a fitted tree model."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "Install SHAP using: pip install shap"
        ) from exc

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)

    if isinstance(values, list):
        values = values[0]

    return np.asarray(values)


def permutation_importance(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    query_ids: np.ndarray,
    metric_fn,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Permute one feature at a time and measure metric degradation.

    metric_fn signature:
        metric_fn(y_true, predictions, query_ids) -> float
    """
    rng = np.random.default_rng(seed)
    X = X.copy()
    y = np.asarray(y)
    query_ids = np.asarray(query_ids)

    baseline_score = metric_fn(
        y, model.predict(X), query_ids
    )

    results = []

    for column in X.columns:
        drops = []

        for _ in range(n_repeats):
            permuted = X.copy()
            permuted[column] = rng.permutation(
                permuted[column].to_numpy()
            )

            score = metric_fn(
                y,
                model.predict(permuted),
                query_ids,
            )
            drops.append(baseline_score - score)

        results.append({
            "feature": column,
            "importance_mean": float(np.mean(drops)),
            "importance_std": float(np.std(drops)),
        })

    return pd.DataFrame(results).sort_values(
        "importance_mean", ascending=False
    ).reset_index(drop=True)
