import numpy as np

from .metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    average_precision_at_k,
    reciprocal_rank_at_k,
    coverage_at_k,
    novelty_at_k
)


def evaluate(
    all_recommendations,
    ground_truth,
    n_items,
    k=10,
    item_novelty=None
):
    if k <= 0:
        raise ValueError("k must be positive")

    metrics = {
        f"Precision@{k}": [],
        f"Recall@{k}": [],
        f"HitRate@{k}": [],
        f"NDCG@{k}": [],
        f"MAP@{k}": [],
        f"MRR@{k}": []
    }

    evaluated_recs = {}

    for user, relevant in ground_truth.items():

        # Support single-target and multi-target evaluation
        if isinstance(relevant, (int, np.integer)):
            relevant = {int(relevant)}
        else:
            relevant = set(relevant)

        if not relevant:
            continue

        recommended = list(
            all_recommendations.get(user, [])
        )[:k]

        if len(recommended) != len(set(recommended)):
            raise ValueError(
                f"Duplicate recommendations for user {user}"
            )

        if any(
            item < 0 or item >= n_items
            for item in recommended
        ):
            raise ValueError(
                f"Invalid item index for user {user}"
            )

        evaluated_recs[user] = recommended

        metrics[f"Precision@{k}"].append(
            precision_at_k(recommended, relevant, k)
        )

        metrics[f"Recall@{k}"].append(
            recall_at_k(recommended, relevant, k)
        )

        metrics[f"HitRate@{k}"].append(
            hit_rate_at_k(recommended, relevant, k)
        )

        metrics[f"NDCG@{k}"].append(
            ndcg_at_k(recommended, relevant, k)
        )

        metrics[f"MAP@{k}"].append(
            average_precision_at_k(
                recommended, relevant, k
            )
        )

        metrics[f"MRR@{k}"].append(
            reciprocal_rank_at_k(
                recommended, relevant, k
            )
        )

    if not evaluated_recs:
        raise ValueError("No eligible evaluation users")

    results = {
        name: float(np.mean(values))
        for name, values in metrics.items()
    }

    results[f"Coverage@{k}"] = coverage_at_k(
        evaluated_recs,
        n_items,
        k
    )

    if item_novelty is not None:
        results[f"Novelty@{k}"] = novelty_at_k(
            evaluated_recs,
            item_novelty,
            k
        )

    results["EvaluatedUsers"] = len(evaluated_recs)

    return results