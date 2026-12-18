import numpy as np

def novelty_at_k(
    all_recommendations,
    item_novelty,
    k=10
):
    user_novelties = []

    for recommended in all_recommendations.values():
        items = np.asarray(
            recommended[:k],
            dtype=int
        )

        if len(items) == 0:
            user_novelties.append(0.0)
            continue

        novelty = item_novelty[items].mean()

        user_novelties.append(novelty)

    if not user_novelties:
        return 0.0

    return float(np.mean(user_novelties))

def coverage_at_k(
    all_recommendations,
    n_items,
    k=10
):
    if n_items <= 0:
        return 0.0

    unique_items = set()

    for recommended in all_recommendations.values():
        unique_items.update(recommended[:k])

    return len(unique_items) / n_items


def reciprocal_rank_at_k(
    recommended,
    relevant,
    k=10
):
    relevant = set(relevant)

    for rank, item in enumerate(
        recommended[:k], start=1
    ):
        if item in relevant:
            return 1.0 / rank

    return 0.0


def average_precision_at_k(
    recommended,
    relevant,
    k=10
):
    relevant = set(relevant)

    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, item in enumerate(
        recommended[:k], start=1
    ):
        if item in relevant:
            hits += 1
            precision_sum += hits / rank

    return precision_sum / min(len(relevant), k)

def dcg_at_k(recommended, relevant, k=10):
    relevant = set(relevant)

    dcg = 0.0

    for rank, item in enumerate(
        recommended[:k], start=1
    ):
        relevance = int(item in relevant)

        dcg += relevance / np.log2(rank + 1)

    return dcg


def ndcg_at_k(recommended, relevant, k=10):
    relevant = set(relevant)

    if not relevant:
        return 0.0

    dcg = dcg_at_k(
        recommended,
        relevant,
        k
    )

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg

def hit_rate_at_k(recommended, relevant, k=10):
    relevant = set(relevant)
    recommended = recommended[:k]

    return float(
        bool(set(recommended) & relevant)
    )

def recall_at_k(recommended, relevant, k=10):
    relevant = set(relevant)

    if not relevant:
        return 0.0

    recommended = recommended[:k]

    hits = len(set(recommended) & relevant)

    return hits / len(relevant)

def precision_at_k(recommended, relevant, k=10):
    relevant = set(relevant)
    recommended = recommended[:k]

    hits = len(set(recommended) & relevant)

    return hits / k