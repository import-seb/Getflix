"""Create frozen v1 global splits for the MovieLens 32M snapshot."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ml-32m"
OUT = ROOT / "data" / "derived_32m" / "v1"
URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ratings_path = DATA / "ratings.csv"
    movies_path = DATA / "movies.csv"
    if not ratings_path.is_file() or not movies_path.is_file():
        raise FileNotFoundError("Expected MovieLens 32M files under data/ml-32m")

    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    if ratings.duplicated(["userId", "movieId"]).any() or ratings.isna().any().any():
        raise ValueError("Unexpected duplicate or missing rating data")
    if not ratings.movieId.isin(movies.movieId).all() or not movies.movieId.is_unique:
        raise ValueError("Unexpected movie catalog")

    timestamps = ratings.timestamp.sort_values().reset_index(drop=True)
    validation_start = int(timestamps.iloc[int(len(timestamps) * 0.70)])
    test_start = int(timestamps.iloc[int(len(timestamps) * 0.85)])
    train = ratings.loc[ratings.timestamp < validation_start].copy()
    validation = ratings.loc[
        (ratings.timestamp >= validation_start) & (ratings.timestamp < test_start)
    ].copy()
    test = ratings.loc[ratings.timestamp >= test_start].copy()

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": URL,
        "sha256": {p.name: sha(p) for p in (ratings_path, movies_path)},
        "split_policy": "global chronological 70/15/15 target; ties go to later split",
        "validation_start_timestamp": validation_start,
        "test_start_timestamp": test_start,
        "counts": {"train": len(train), "validation": len(validation), "test": len(test)},
        "love_threshold": 4.5,
        "minimum_movie_train_ratings": 5,
        "hidden_gem_policy": "at or below median training count among movies with >=5 ratings",
    }
    manifest_path = OUT / "split_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Frozen 32M v1 manifest differs; do not overwrite")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    train.to_csv(OUT / "train.csv", index=False)
    validation.to_csv(OUT / "validation.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)

    movie_counts = train.groupby("movieId").size()
    user_counts = train.groupby("userId").size()
    eligible = movie_counts[movie_counts >= 5]
    cutoff = float(eligible.median()) if len(eligible) else None
    gems = eligible[eligible <= cutoff] if cutoff is not None else eligible
    report = {
        "train_ratings": len(train),
        "train_users": int(user_counts.size),
        "train_movies": int(movie_counts.size),
        "median_ratings_per_movie": float(movie_counts.median()),
        "median_ratings_per_user": float(user_counts.median()),
        "matrix_density": float(len(train) / (len(user_counts) * len(movie_counts))),
        "love_fraction": float((train.rating >= 4.5).mean()),
        "hidden_gem_max_ratings": cutoff,
        "hidden_gem_count": int(len(gems)),
        "users_with_at_least_10_ratings": int((user_counts >= 10).sum()),
        "validation_known_user_fraction": float(validation.userId.isin(train.userId).mean()),
        "test_known_user_fraction": float(test.userId.isin(train.userId).mean()),
    }
    (OUT / "eda_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"manifest": manifest, "training_eda": report}, indent=2))


if __name__ == "__main__":
    main()
