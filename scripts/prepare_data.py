"""Download official MovieLens, freeze time splits, and report training-only EDA."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ml-latest-small"
OUT = ROOT / "data" / "derived"
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    names = ["ratings.csv", "movies.csv"]
    if all((DATA / n).is_file() for n in names):
        return
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    with ZipFile(BytesIO(archive)) as z:
        for name in names:
            (DATA / name).write_bytes(z.read("ml-latest-small/" + name))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_splits(ratings, hashes, manifest_path):
    # Select boundaries using timestamps only; identical timestamps stay together.
    t = ratings.timestamp.sort_values().reset_index(drop=True)
    a, b = int(t.iloc[int(len(t) * .70)]), int(t.iloc[int(len(t) * .85)])
    train = ratings.loc[ratings.timestamp < a].copy()
    val = ratings.loc[(ratings.timestamp >= a) & (ratings.timestamp < b)].copy()
    test = ratings.loc[ratings.timestamp >= b].copy()
    assert min(len(train), len(val), len(test)) > 0
    assert len(train) + len(val) + len(test) == len(ratings)
    manifest = {
        "source": URL, "sha256": hashes,
        "split_policy": "global chronological 70/15/15 target; ties go to later split",
        "validation_start_timestamp": a, "test_start_timestamp": b,
        "counts": {"train": len(train), "validation": len(val), "test": len(test)},
        "love_threshold": 4.5, "minimum_movie_train_ratings": 5,
        "hidden_gem_policy": "at or below median training count among movies with >=5 ratings"
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("Frozen manifest differs; investigate before proceeding.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return train, val, test, manifest


def summarize(train):
    counts = train.groupby("movieId").size()
    users = train.groupby("userId").size()
    eligible = counts[counts >= 5]
    cutoff = float(eligible.median()) if len(eligible) else None
    gems = eligible[eligible <= cutoff] if cutoff is not None else eligible
    return {
        "train_ratings": len(train), "train_users": len(users),
        "train_movies": len(counts),
        "median_ratings_per_movie": float(counts.median()),
        "median_ratings_per_user": float(users.median()),
        "matrix_density": float(len(train) / (len(users) * len(counts))),
        "love_fraction": float((train.rating >= 4.5).mean()),
        "hidden_gem_max_ratings": cutoff, "hidden_gem_count": len(gems),
        "users_with_at_least_10_ratings": int((users >= 10).sum())
    }


def main():
    download()
    OUT.mkdir(parents=True, exist_ok=True)
    ratings = pd.read_csv(DATA / "ratings.csv")
    movies = pd.read_csv(DATA / "movies.csv")
    assert len(ratings) == 100836 and len(movies) == 9742, "Unexpected dataset snapshot"
    assert not ratings.isna().any().any()
    assert not movies.isna().any().any()
    assert not ratings.duplicated(["userId", "movieId"]).any()
    assert movies.movieId.is_unique
    assert ratings.movieId.isin(movies.movieId).all()
    hashes = {n: sha(DATA / n) for n in ("ratings.csv", "movies.csv")}
    train, val, test, manifest = freeze_splits(ratings, hashes, OUT / "split_manifest.json")
    for name, frame in (("train", train), ("validation", val), ("test", test)):
        frame.to_csv(OUT / (name + ".csv"), index=False)
    report = summarize(train)
    # Only counts/identifiers, never validation/test rating values.
    report["validation_known_user_fraction"] = float(val.userId.isin(train.userId).mean())
    report["test_known_user_fraction"] = float(test.userId.isin(train.userId).mean())
    (OUT / "eda_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"manifest": manifest, "training_eda": report}, indent=2))


if __name__ == "__main__":
    main()
