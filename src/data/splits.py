import pandas as pd


def temporal_leave_last_two_out(
    ratings,
    positive_threshold=4,
):
    """
    For each user:
    - Keep earlier interactions in training.
    - Hold out the second-last positive interaction for validation.
    - Hold out the last positive interaction for testing.

    Users with fewer than three positive interactions
    remain in training.
    """

    ratings = ratings.copy()

    ratings = ratings.sort_values(
        ["user_idx", "timestamp", "item_idx"]
    )

    positive = ratings[
        ratings["rating"] >= positive_threshold
    ]

    validation_indices = []
    test_indices = []

    for _, group in positive.groupby("user_idx"):
        if len(group) < 3:
            continue

        validation_indices.append(group.index[-2])
        test_indices.append(group.index[-1])

    validation = ratings.loc[validation_indices].copy()
    test = ratings.loc[test_indices].copy()

    held_out = set(validation_indices + test_indices)

    train = ratings[
        ~ratings.index.isin(held_out)
    ].copy()

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def global_temporal_split(
    ratings,
    train_fraction=0.8,
    validation_fraction=0.1,
):
    """
    Global timestamp split.
    Useful for simulating a chronological production setting.
    """

    ratings = ratings.sort_values("timestamp")

    train_cutoff = ratings["timestamp"].quantile(
        train_fraction
    )

    validation_cutoff = ratings["timestamp"].quantile(
        train_fraction + validation_fraction
    )

    train = ratings[
        ratings["timestamp"] <= train_cutoff
    ]

    validation = ratings[
        (ratings["timestamp"] > train_cutoff)
        & (ratings["timestamp"] <= validation_cutoff)
    ]

    test = ratings[
        ratings["timestamp"] > validation_cutoff
    ]

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )