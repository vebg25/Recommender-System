"""Content and interaction-derived features."""

import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from scipy.sparse import hstack, csr_matrix


def build_item_features(
    items,
    genre_columns=None,
    title_max_features=5000
):
    items = items.sort_values(
        "item_idx"
    ).reset_index(drop=True)

    if genre_columns is None:
        excluded = {
            "item_id",
            "item_idx",
            "title",
            "release_date",
            "imdb_url"
        }

        genre_columns = [
            col for col in items.columns
            if col not in excluded
        ]

    genres = items[genre_columns].fillna(0).to_numpy(
        dtype=np.float32
    )

    titles = items.title.fillna("").map(
        lambda title: re.sub(
            r"\([^)]*\)$",
            "",
            str(title)
        ).lower()
    )

    vectorizer = TfidfVectorizer(
        max_features=title_max_features,
        stop_words="english",
        ngram_range=(1, 2)
    )

    title_matrix = vectorizer.fit_transform(titles)

    features = hstack(
        [
            csr_matrix(genres),
            title_matrix
        ],
        format="csr"
    )

    features = normalize(features, norm="l2")

    return features.tocsr(), vectorizer, genre_columns


def build_user_profiles(
    R_train_positive,
    item_features
):
    profiles = R_train_positive @ item_features

    return normalize(
        csr_matrix(profiles),
        norm="l2"
    ).tocsr()