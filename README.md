# Getflix

**Can I predict which movie you'll love but have never heard of?**

An exploratory data science project about personalized movie discovery. Can a simple recommender identify less-popular movies a viewer is likely to rate highly, better than recommending the same highly rated movies to everyone?

## Data

Start with [MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/), published by GroupLens. The August 2018 snapshot includes 100,836 ratings, 9,742 movies and 610 users. Download and extract `ml-latest-small.zip` into `data/` so the files are at `data/ml-latest-small/ratings.csv` and `data/ml-latest-small/movies.csv`. Record the snapshot and file hashes before analysis. See [dataset terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html); attribution is required and commercial or revenue-bearing use requires permission. This is a noncommercial educational portfolio experiment; do not redistribute the data here.

## Define the question

- **Love:** a rating of at least 4.5 out of 5 (provisional, set before testing).
- **Hidden gem:** a film in the bottom half of training-period rating counts among movies with at least 5 training ratings (provisional). This measures low observed popularity, not actual audience awareness.
- **Personalized prediction:** estimate a viewer's affinity using only information available before the evaluation cutoff.

MovieLens does not record which movies people have heard of, and an unrated movie is not necessarily unwatched. The video should make this limitation explicit. A later small volunteer demo can ask people if they recognize recommendations; it cannot establish broad predictive accuracy.

## Milestones

1. Explore ratings, users, popularity, and sparsity in the starter notebook.
2. Freeze chronological train/validation/test cutoffs and the hidden-gem definition. Fit popularity and all model features using training data only; keep the final test untouched.
3. Compare a nonpersonalized baseline (smoothed average movie rating) with a simple personalized model (user-based collaborative filtering or item similarity). Use the same candidate eligibility and evaluation users for both.
4. On held-out ratings for eligible hidden gems, compare precision@5 among held-out rated candidates and report candidate coverage, number of eligible users, and rating-prediction error. This is a restricted offline test, not an estimate of accuracy over all unseen movies. Select tuning choices on validation only; evaluate once on test.
5. Build a demonstration: a viewer rates a handful of movies and gets five less-popular suggestions, with short explanations. Distinguish the demo from offline evaluation; ask about recognition separately.
6. Tell the story in a short video: question, method in plain language, measured result, example, caveat. Report negative results too.

## Start locally (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Before opening the notebook, run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py
```

This downloads the official archive if needed, checks the expected snapshot, records SHA-256 hashes and freezes global chronological splits (70/15/15 target, timestamp ties assigned to the later split). It writes a manifest, three local CSVs and training-only EDA statistics to `data/derived/`. No raw data or split files should be committed. Open `notebooks/01_explore.ipynb` to see training distributions. Known-user coverage is reported without inspecting held-out rating outcomes. No model has been trained.

## Repository layout

- `notebooks/01_explore.ipynb`: initial data inspection; no model training.
- `data/`: local data only, excluded from version control.
- `requirements.txt`: starter Python dependencies.

## Source attribution

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5(4). https://doi.org/10.1145/2827872
