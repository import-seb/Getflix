"""Create the v2 user-disjoint customer/comparison split for MovieLens 32M."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "ml-32m" / "ratings.csv"
OUT = ROOT / "data" / "derived_32m" / "v2"
SEED = 42
MIN_HISTORY = 10
GROUPS = ("train", "validation", "test")


def partition(ratings):
    if ratings.duplicated(["userId", "movieId"]).any() or ratings.isna().any().any():
        raise ValueError("Missing values or duplicate user/movie pairs")
    users = sorted(
        map(int, ratings.userId.unique()),
        key=lambda user_id: (hashlib.sha256(f"{SEED}:{user_id}".encode()).hexdigest(), user_id),
    )
    train_end = len(users) * 70 // 100
    validation_end = len(users) * 85 // 100
    return dict(zip(GROUPS, (users[:train_end], users[train_end:validation_end], users[validation_end:])))


def mask(frame):
    ordered = frame.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)
    group = ordered.groupby("userId", sort=False)
    half_size = group.size()
    half_size = ordered["userId"].map(half_size)
    eligible = half_size >= MIN_HISTORY * 2
    visible = eligible & (ordered.groupby("userId", sort=False).cumcount() < (half_size // 2))
    return ordered[visible].copy(), ordered[eligible & ~visible].copy()


def build(ratings):
    assignment = partition(ratings)
    sets = [set(assignment[group]) for group in GROUPS]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i + 1, 3))
    assert set.union(*sets) == set(ratings.userId)

    parts = {}
    for group, users in assignment.items():
        full = ratings.loc[ratings.userId.isin(users)]
        profiles, targets = mask(full)
        assert set(profiles.userId) == set(targets.userId)
        assert not profiles.merge(targets, on=["userId", "movieId"]).shape[0]
        eligible = full[full.userId.isin(profiles.userId)]
        assert len(profiles) + len(targets) == len(eligible)
        parts[group] = (full, profiles, targets)
    return assignment, parts


def main():
    if not SRC.is_file():
        raise FileNotFoundError("Expected data/ml-32m/ratings.csv")
    ratings = pd.read_csv(SRC)
    assignment, parts = build(ratings)

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 2,
        "dataset": "ml-32m",
        "seed": SEED,
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "user_assignment": assignment,
        "minimum_visible_ratings": MIN_HISTORY,
        "mask": "earliest floor(n/2); timestamp ties ordered by movieId; offline preference prediction",
    }
    manifest_path = OUT / "split_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Frozen 32M v2 manifest differs; do not overwrite")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    train = parts["train"][0]
    train.to_csv(OUT / "train_comparison.csv", index=False)
    summary = {}
    for group, (full, profiles, targets) in parts.items():
        profiles.to_csv(OUT / f"{group}_profiles.csv", index=False)
        targets.to_csv(OUT / f"{group}_targets.csv", index=False)
        summary[group] = {
            "users": len(assignment[group]),
            "eligible_customers": int(profiles.userId.nunique()),
            "ratings": len(full),
            "visible_ratings": len(profiles),
            "hidden_ratings": len(targets),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def self_test():
    rows = [(u, m, 4.0, m // 3) for u in range(1, 21) for m in range(1, 22)]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    assignment, parts = build(ratings)
    assert assignment == partition(ratings.sample(frac=1, random_state=99))
    train = parts["train"][0]
    for group, (full, profiles, targets) in parts.items():
        for user_id in profiles.userId.unique():
            comparison = train.loc[train.userId != user_id]
            profile = profiles.loc[profiles.userId == user_id]
            assert user_id not in set(comparison.userId)
            assert len(profile) == 10
    print("Synthetic 32M split checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else main()
