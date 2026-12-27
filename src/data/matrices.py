import numpy as np
from scipy.sparse import csr_matrix


def build_interaction_matrix(
    df,
    n_users,
    n_items,
    feedback="implicit",
):
    """
    feedback:
        implicit -> positive interactions only
        explicit -> observed ratings
        observed -> all observed interactions as binary values
    """

    if feedback == "implicit":
        df = df[df["rating"] >= 4]
        values = np.ones(len(df), dtype=np.float32)

    elif feedback == "explicit":
        values = df["rating"].astype(
            np.float32
        ).values

    elif feedback == "observed":
        values = np.ones(len(df), dtype=np.float32)

    else:
        raise ValueError(
            "feedback must be implicit, explicit, or observed"
        )

    matrix = csr_matrix(
        (
            values,
            (
                df["user_idx"].values,
                df["item_idx"].values,
            ),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    matrix.sum_duplicates()
    matrix.eliminate_zeros()

    return matrix


def build_all_matrices(
    train,
    n_users,
    n_items,
):
    return {
        "positive": build_interaction_matrix(
            train, n_users, n_items, "implicit"
        ),
        "observed": build_interaction_matrix(
            train, n_users, n_items, "observed"
        ),
        "explicit": build_interaction_matrix(
            train, n_users, n_items, "explicit"
        ),
    }


def get_seen_items(matrix, user_idx):
    return matrix[user_idx].indices.tolist()


def get_active_users(matrix):
    return np.where(
        np.asarray(matrix.getnnz(axis=1)) > 0
    )[0]


def get_active_items(matrix):
    return np.where(
        np.asarray(matrix.getnnz(axis=0)) > 0
    )[0]