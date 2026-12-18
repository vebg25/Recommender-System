def build_interaction_matrix(
    df,
    n_users,
    n_items,
    feedback="positive"
):
    if feedback == "positive":
        df = df[df["implicit_feedback"] == 1]
        values = np.ones(len(df), dtype=np.float32)

    elif feedback == "observed":
        values = np.ones(len(df), dtype=np.float32)

    elif feedback == "explicit":
        values = df["rating"].to_numpy(
            dtype=np.float32
        )

    else:
        raise ValueError(
            f"Unknown feedback type: {feedback}"
        )

    return csr_matrix(
        (
            values,
            (
                df["user_idx"].to_numpy(),
                df["item_idx"].to_numpy()
            )
        ),
        shape=(n_users, n_items)
    )