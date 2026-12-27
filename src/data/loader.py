from pathlib import Path
import pandas as pd
import json


DATA_DIR = Path("data/processed")


def load_ratings(path=DATA_DIR / "train.csv"):
    df = pd.read_csv(path)

    required = {
        "user_idx",
        "item_idx",
        "rating",
        "timestamp",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["user_idx"] = df["user_idx"].astype(int)
    df["item_idx"] = df["item_idx"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df["timestamp"] = df["timestamp"].astype(int)

    return df


def load_splits():
    return {
        "train": load_ratings(DATA_DIR / "train.csv"),
        "validation": load_ratings(DATA_DIR / "validation.csv"),
        "test": load_ratings(DATA_DIR / "test.csv"),
    }


def load_metadata(path=DATA_DIR / "metadata.json"):
    with open(path, "r") as f:
        return json.load(f)


def load_processed_data():
    splits = load_splits()
    metadata = load_metadata()

    return {
        **splits,
        "metadata": metadata,
    }


def load_movielens_items(path="data/raw/ml-100k/u.item"):
    columns = [
        "item_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
    ] + [
        f"genre_{i}" for i in range(19)
    ]

    items = pd.read_csv(
        path,
        sep="|",
        encoding="latin-1",
        names=columns,
        header=None,
    )

    return items