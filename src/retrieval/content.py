import numpy as np
import scipy.sparse as sp

from scipy.sparse import csr_matrix, diags, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.evaluation.ranking import top_k_items


def combine_item_features(
    X_genres,
    X_titles,
    genre_weight=0.8
):
    """
    Combine genre and title TF-IDF features.

    genre_weight controls the relative importance of genres.
    """
    title_weight = 1.0 - genre_weight

    X_items = hstack(
        [
            X_genres * genre_weight,
            X_titles * title_weight
        ],
        format="csr"
    )

    return normalize(X_items, norm="l2", axis=1)


def build_user_profile(
    user_idx,
    X_items,
    positive_history
):
    """Build one user profile by averaging consumed item vectors."""

    history = positive_history.get(user_idx, set())

    if not history:
        return csr_matrix((1, X_items.shape[1]))

    item_ids = np.fromiter(history, dtype=int)

    profile = X_items[item_ids].mean(axis=0)

    profile = csr_matrix(profile)

    return normalize(profile, norm="l2", axis=1)


def build_user_profiles(
    interaction_matrix,
    item_features
):
    """
    Build profiles for all users.

    interaction_matrix: users x items
    item_features: items x features
    """
    profiles = interaction_matrix @ item_features

    return normalize(profiles, norm="l2", axis=1)


def build_recency_matrix(
    train,
    n_users,
    n_items,
    half_life_days=30,
    use_rating_weights=False
):
    """
    Construct a user-item interaction matrix with time-decayed weights.
    """
    timestamps = train["timestamp"].to_numpy(dtype=np.float64)
    users = train["user_idx"].to_numpy(dtype=int)
    items = train["item_idx"].to_numpy(dtype=int)

    reference_time = timestamps.max()

    age_days = (reference_time - timestamps) / 86400.0
    age_days = np.maximum(age_days, 0)

    weights = np.exp(
        -np.log(2) * age_days / half_life_days
    )

    if use_rating_weights:
        weights *= train["rating"].to_numpy(dtype=np.float64)

    matrix = csr_matrix(
        (weights, (users, items)),
        shape=(n_users, n_items)
    )

    return matrix


def find_similar_movies(
    item_idx,
    item_features,
    k=10
):
    """Find the most similar items using cosine similarity."""

    item_vector = item_features[item_idx]

    scores = (item_vector @ item_features.T).toarray().ravel()

    scores[item_idx] = -np.inf

    return top_k_items(scores, seen_items={item_idx}, k=k)


class ContentRecommender:
    """Content-based recommendation using user profiles and item features."""

    def __init__(self, fallback_scores=None):
        self.item_features = None
        self.user_profiles = None
        self.fallback_scores = fallback_scores

    def fit(self, interaction_matrix, item_features):
        self.item_features = normalize(
            csr_matrix(item_features),
            norm="l2",
            axis=1
        )

        self.user_profiles = build_user_profiles(
            interaction_matrix,
            self.item_features
        )

        return self

    def score(self, user_idx):
        if self.user_profiles is None:
            raise RuntimeError("Call fit() before score().")

        if (
            user_idx < 0
            or user_idx >= self.user_profiles.shape[0]
        ):
            if self.fallback_scores is None:
                return np.zeros(self.item_features.shape[0])

            return np.asarray(self.fallback_scores).copy()

        profile = self.user_profiles[user_idx]

        if profile.nnz == 0:
            if self.fallback_scores is None:
                return np.zeros(self.item_features.shape[0])

            return np.asarray(self.fallback_scores).copy()

        scores = (profile @ self.item_features.T).toarray().ravel()

        return scores

    def recommend(self, user_idx, seen_items, k=10):
        scores = self.score(user_idx)

        return top_k_items(scores, seen_items, k=k)