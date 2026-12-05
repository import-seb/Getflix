# Getflix

**Can I predict which movie you'll love but have never heard of?**

An exploratory data science project about personalized movie discovery. Can a simple recommender identify less-popular movies a viewer is likely to rate highly, better than recommending the same highly rated movies to everyone?

## Data

Start with [MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/), published by GroupLens. The August 2018 snapshot includes 100,836 ratings, 9,742 movies and 610 users. Download and extract `ml-latest-small.zip` into `data/` so the files are at `data/ml-latest-small/ratings.csv` and `data/ml-latest-small/movies.csv`. Record the snapshot and file hashes before analysis. See [dataset terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html); attribution is required and commercial or revenue-bearing use requires permission. This is a noncommercial educational portfolio experiment; do not redistribute the data here.

## Define the question

- **Love:** a rating of at least 4.5 out of 5 (provisional, set before testing).
- **Hidden gem:** a film at or below the median of permitted comparison-group rating counts among movies with at least 5 training ratings (provisional). This measures low observed popularity, not actual audience awareness.
- **Personalized prediction:** estimate a viewer's affinity using permitted comparison ratings and the customer's visible profile (offline preference prediction).

MovieLens does not record which movies people have heard of, and an unrated movie is not necessarily unwatched. The video should make this limitation explicit. A later small volunteer demo can ask people if they recognize recommendations; it cannot establish broad predictive accuracy.

## Current evaluation design (v2)

The initial global chronological split is retained as v1. The active proposed modeling protocol is the [rotating customer/comparison approach](docs/evaluation-approach.md): user-disjoint groups, chronological within-user rating masking, and offline preference prediction. After running the original data download, run:

```powershell
python scripts/customer_split.py --self-test
python scripts/customer_split.py
```

Inspect `data/derived_v2/summary.json` without opening held-out target ratings. The v1 notebook, [01_v1_global_split_eda.ipynb](notebooks/01_v1_global_split_eda.ipynb), remains a historical diagnostic, not the active modeling split. Use [02_customer_comparison_feasibility.ipynb](notebooks/02_customer_comparison_feasibility.ipynb) to study overlap, hidden-movie coverage, and neighbor similarity in the active v2 design.

MovieLens 32M variants are also available for scale:

- [01_v1_global_split_eda_32m.ipynb](notebooks/01_v1_global_split_eda_32m.ipynb)
- [02_customer_comparison_feasibility_32m.ipynb](notebooks/02_customer_comparison_feasibility_32m.ipynb)

Build them with:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_data_32m.py
.\.venv\Scripts\python.exe scripts\customer_split_32m.py
```

## Initial 32M modeling

Open [03_initial_modeling_32m.ipynb](notebooks/03_initial_modeling_32m.ipynb) after the 32M v2 split exists.

The synthetic smoke test:

```powershell
.\.venv\Scripts\python.exe scripts\model_initial_32m.py --smoke
```

The real-data validation sample uses 500 validation customers and no test files:

```powershell
.\.venv\Scripts\python.exe scripts\model_initial_32m.py --customer-count 500 --workers 4
```

The full validation grid is available through Jupyter or the script defaults:

```powershell
.\.venv\Scripts\python.exe scripts\model_initial_32m.py --customer-count 30142 --workers 4
```

The script compares a smoothed movie-average baseline, Pearson user similarity, and Pearson with overlap-count shrinkage. Search values are neighbors 10/20/50/100, minimum overlap 3/5/10, and shrinkage 0/5/10/20. It reports precision@5, MAE, RMSE, customer/recommendation/candidate coverage, and execution time.

## Milestones

1. Explore ratings, users, popularity, and sparsity in the starter notebook.
2. Freeze v2 user assignments, customer masks and the hidden-gem definition. Fit popularity and all model features using training data only; keep the final test untouched.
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

This downloads the official archive if needed, checks the expected snapshot, records SHA-256 hashes and freezes global chronological splits (70/15/15 target, timestamp ties assigned to the later split). It writes a manifest, three local CSVs and training-only EDA statistics to `data/derived/`. No raw data or split files should be committed. Open `notebooks/01_v1_global_split_eda.ipynb` to see training distributions. Known-user coverage is reported without inspecting held-out rating outcomes. No model has been trained.

## Repository layout

- `notebooks/01_v1_global_split_eda.ipynb`: historical v1 global-split inspection; no model training.
- `notebooks/02_customer_comparison_feasibility.ipynb`: v2 customer/comparison overlap, hidden-movie coverage, and similarity diagnostics.
- `notebooks/01_v1_global_split_eda_32m.ipynb`: MovieLens 32M v1 historical split diagnostics.
- `notebooks/02_customer_comparison_feasibility_32m.ipynb`: scalable MovieLens 32M v2 overlap, coverage, and similarity diagnostics.
- `notebooks/03_initial_modeling_32m.ipynb`: validation-only initial baseline and collaborative-filtering models.
- `data/`: local data only, excluded from version control.
- `requirements.txt`: starter Python dependencies.

## Source attribution

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5(4). https://doi.org/10.1145/2827872
