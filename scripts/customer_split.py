"""Getflix v2: user-disjoint offline preference prediction."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MIN_HISTORY = 10
GROUPS = ('train', 'validation', 'test')


def partition(ratings):
    if ratings.duplicated(['userId', 'movieId']).any() or ratings.isna().any().any():
        raise ValueError('Missing values or duplicate user/movie pairs')
    users = sorted(map(int, ratings.userId.unique()), key=lambda u: (hashlib.sha256(f'{SEED}:{u}'.encode()).hexdigest(), u))
    a, b = len(users)*70//100, len(users)*85//100
    return dict(zip(GROUPS, (users[:a], users[a:b], users[b:])))


def mask(frame):
    ordered = frame.sort_values(['userId', 'timestamp', 'movieId']).reset_index(drop=True)
    g = ordered.groupby('userId', sort=False)
    half = g.userId.transform('size') // 2
    eligible = half >= MIN_HISTORY
    visible = eligible & (g.cumcount() < half)
    return ordered[visible].copy(), ordered[eligible & ~visible].copy()


def customer_inputs(train, profiles, user_id):
    """Return only allowed model inputs; never accept a target table."""
    profile = profiles.loc[profiles.userId == user_id].copy()
    if len(profile) < MIN_HISTORY:
        raise ValueError('Customer lacks sufficient visible history')
    comparison = train.loc[train.userId != user_id].copy()
    return comparison, profile


def build(ratings):
    assignment = partition(ratings)
    sets = [set(assignment[g]) for g in GROUPS]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i+1, 3))
    assert set.union(*sets) == set(ratings.userId)
    parts = {}
    for group, users in assignment.items():
        full = ratings.loc[ratings.userId.isin(users)]
        profile, targets = mask(full)
        assert set(profile.userId) == set(targets.userId)
        assert not profile.merge(targets, on=['userId', 'movieId']).shape[0]
        eligible = full[full.userId.isin(profile.userId)]
        assert len(profile) + len(targets) == len(eligible)
        assert (profile.groupby('userId').size() == eligible.groupby('userId').size() // 2).all()
        assert (profile.groupby('userId').timestamp.max() <= targets.groupby('userId').timestamp.min()).all()
        parts[group] = (full, profile, targets)
    return assignment, parts


def main():
    src = ROOT / 'data' / 'ml-latest-small' / 'ratings.csv'
    out = ROOT / 'data' / 'derived_v2'
    ratings = pd.read_csv(src)
    if len(ratings) != 100836 or ratings.userId.nunique() != 610:
        raise ValueError('Unexpected MovieLens snapshot')
    assignment, parts = build(ratings)
    manifest = {'version': 2, 'seed': SEED, 'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
                'user_assignment': assignment, 'minimum_visible_ratings': MIN_HISTORY,
                'mask': 'earliest floor(n/2); timestamp ties ordered by movieId; offline preference prediction'}
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'split_manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Frozen v2 manifest differs; do not overwrite')
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    train = parts['train'][0]
    train.to_csv(out / 'train_comparison.csv', index=False)
    summary = {}
    for group, (full, profile, targets) in parts.items():
        profile.to_csv(out / f'{group}_profiles.csv', index=False)
        targets.to_csv(out / f'{group}_targets.csv', index=False)
        summary[group] = {'users': len(assignment[group]), 'eligible_customers': int(profile.userId.nunique()),
                          'ratings': len(full), 'visible_ratings': len(profile), 'hidden_ratings': len(targets)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def self_test():
    rows = [(u, m, 4.0, m//3) for u in range(1, 21) for m in range(1, 22)]
    ratings = pd.DataFrame(rows, columns=['userId', 'movieId', 'rating', 'timestamp'])
    assignment, parts = build(ratings)
    assert assignment == partition(ratings.sample(frac=1, random_state=99))
    train = parts['train'][0]
    for group, (full, profiles, targets) in parts.items():
        for u in profiles.userId.unique():
            comparison, profile = customer_inputs(train, profiles, u)
            assert u not in set(comparison.userId)
            assert len(profile) == 10
            assert len(targets[targets.userId == u]) == 11
            assert not profile.merge(targets, on=['userId', 'movieId']).shape[0]
            assert set(comparison.userId) == set(assignment['train']) - {u}
    print('Synthetic checks passed: disjoint users, stable assignments, masks, timestamps, and every rotation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test() if args.self_test else main()
