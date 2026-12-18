import numpy as np

def top_k_items(
    scores,
    seen_items,
    k=10,
    candidate_items=None
):
    if k <= 0:
        raise ValueError("k must be positive")

    scores = np.asarray(
        scores,
        dtype=np.float64
    ).copy()

    if scores.ndim != 1:
        raise ValueError("Expected a 1D score vector")

    # Optionally restrict the available item catalog
    if candidate_items is not None:
        allowed = np.zeros(len(scores), dtype=bool)

        allowed[
            np.asarray(list(candidate_items), dtype=int)
        ] = True

        scores[~allowed] = -np.inf

    # Remove previously observed items
    if len(seen_items) > 0:
        scores[
            np.asarray(list(seen_items), dtype=int)
        ] = -np.inf

    # Exclude masked and invalid scores
    valid_items = np.flatnonzero(
        np.isfinite(scores)
    )

    # Stable sorting makes score ties deterministic
    order = np.argsort(
        -scores[valid_items],
        kind="stable"
    )

    ranked_items = valid_items[order]

    return ranked_items[:k].tolist()