"""Initial validation-only Getflix models for MovieLens 32M.

This script intentionally does not read test targets. It evaluates the frozen
training-comparison pool, validation profiles, and validation targets only.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived_32m" / "v2"
LOVE = 4.5
MIN_HISTORY = 10
BASELINE_SMOOTHING = 10.0


def hidden_gem_pool(comparison):
    """Build the minimum-5 pool from permitted training-comparison ratings."""
    counts = comparison.groupby("movieId").size()
    eligible = counts[counts >= 5]
    if eligible.empty:
        raise ValueError("No movies meet the minimum-5 hidden-gem rule")
    cutoff = float(eligible.median())
    movie_ids = eligible[eligible <= cutoff].index.astype(int).tolist()
    return movie_ids, cutoff


def load_sparse_comparison(comparison):
    """Return a sparse user x movie rating matrix plus index mappings."""
    user_ids = np.sort(comparison.userId.unique())
    movie_ids = np.sort(comparison.movieId.unique())
    user_to_index = {int(user_id): index for index, user_id in enumerate(user_ids)}
    movie_to_index = {int(movie_id): index for index, movie_id in enumerate(movie_ids)}
    rows = comparison.userId.map(user_to_index).to_numpy()
    columns = comparison.movieId.map(movie_to_index).to_numpy()
    matrix = csr_matrix(
        (comparison.rating.to_numpy(dtype=np.float64), (rows, columns)),
        shape=(len(user_ids), len(movie_ids)),
    )
    return matrix, user_ids, movie_ids, user_to_index, movie_to_index


def smoothed_movie_averages(comparison, smoothing):
    """Shrink every movie average toward the global training mean."""
    global_mean = float(comparison.rating.mean())
    stats = comparison.groupby("movieId").rating.agg(["sum", "count"])
    averages = (stats["sum"] + smoothing * global_mean) / (stats["count"] + smoothing)
    return averages.to_dict(), global_mean


def evaluate_customer(args):
    """Evaluate one validation customer; a joblib thread runs this function.

    Parallel mode: many customer calls run simultaneously while sharing the
    sparse comparison matrix. Sequential mode: these calls run one at a time.
    joblib collects their dictionaries and this outer script combines them.
    """
    (
        customer_id,
        profile,
        targets,
        comparison_matrix,
        user_ids,
        movie_ids,
        user_to_index,
        movie_to_index,
        hidden_ids,
        smoothed_averages,
        global_mean,
        neighbor_counts,
        minimum_overlaps,
        shrinkages,
    ) = args

    profile_movies = set(profile.movieId.astype(int))
    profile_ratings = pd.Series(
        profile.rating.to_numpy(dtype=np.float64),
        index=profile.movieId.astype(int),
    )
    profile_indicator = np.zeros(len(movie_ids), dtype=np.float64)
    profile_vector = np.zeros(len(movie_ids), dtype=np.float64)
    for movie_id, rating in profile_ratings.items():
        if int(movie_id) not in movie_to_index:
            continue
        column = movie_to_index[int(movie_id)]
        profile_indicator[column] = 1.0
        profile_vector[column] = float(rating)

    overlap = comparison_matrix.dot(profile_indicator)
    sum_xy = comparison_matrix.dot(profile_vector)
    sum_y = comparison_matrix.dot(profile_indicator)
    sum_y2 = comparison_matrix.multiply(comparison_matrix).dot(profile_indicator)
    sum_x = float(profile_vector.sum())
    sum_x2 = float(profile_vector.dot(profile_vector))

    pearson = np.full(comparison_matrix.shape[0], np.nan, dtype=np.float64)
    n = overlap
    numerator = n * sum_xy - sum_x * sum_y
    denominator_x = n * sum_x2 - sum_x * sum_x
    denominator_y = n * sum_y2 - sum_y * sum_y
    valid = (n >= 3) & (denominator_x > 0) & (denominator_y > 0)
    pearson[valid] = numerator[valid] / np.sqrt(
        denominator_x[valid] * denominator_y[valid]
    )
    pearson[~np.isfinite(pearson)] = np.nan

    candidate_columns = np.array(
        [movie_to_index[movie_id] for movie_id in hidden_ids if movie_id in movie_to_index],
        dtype=np.int64,
    )
    candidate_ids = np.array(
        [hidden_ids[index] for index in range(len(hidden_ids)) if hidden_ids[index] in movie_to_index],
        dtype=np.int64,
    )

    target_hidden = targets[
        targets.movieId.astype(int).isin(set(candidate_ids.astype(int)))
    ]
    target_love = dict(zip(target_hidden.movieId.astype(int), target_hidden.rating >= LOVE))

    def baseline_scores():
        scores = {
            int(movie_id): float(
                smoothed_averages.get(int(movie_id), global_mean)
            )
            for movie_id in candidate_ids
        }
        for movie_id in candidate_ids:
            movie_id = int(movie_id)
            scores[movie_id] = float(smoothed_averages.get(movie_id, global_mean))
        return scores

    baseline = baseline_scores()
    customer_output = {"customerId": int(customer_id), "configurations": []}

    target_values = {
        int(movie_id): float(rating)
        for movie_id, rating in zip(target_hidden.movieId, target_hidden.rating)
    }
    baseline_top = sorted(baseline, key=baseline.get, reverse=True)[:5]
    baseline_hits = sum(target_love.get(movie_id, False) for movie_id in baseline_top)
    baseline_predictions = {
        int(movie_id): baseline[int(movie_id)]
        for movie_id in target_values
        if int(movie_id) in baseline
    }

    customer_output["configurations"].append({
        "model": "smoothed_baseline",
        "neighbors": None,
        "minimum_overlap": None,
        "shrinkage": 0,
        "precision_hits": baseline_hits,
        "precision_denominator": len(baseline_top),
        "target_predictions": baseline_predictions,
        "target_truth": target_values,
        "top_movies": baseline_top,
        "hidden_target_count": len(target_values),
        "eligible_neighbor_count": int(np.isfinite(pearson).sum()),
    })

    for minimum_overlap in minimum_overlaps:
        eligible_neighbors = (n >= minimum_overlap) & np.isfinite(pearson)
        eligible_indices = np.flatnonzero(eligible_neighbors)
        eligible_pearson = pearson[eligible_indices]
        eligible_overlap = n[eligible_indices]

        for neighbor_count in neighbor_counts:
            # Similarity rank is reused across shrinkage values for this overlap.
            ranking = np.lexsort((eligible_overlap, eligible_pearson))[::-1]
            ranking = ranking[:neighbor_count]
            neighbor_indices = eligible_indices[ranking]
            base_weights = eligible_pearson[ranking]

            for shrinkage in shrinkages:
                shrunk_weights = base_weights * eligible_overlap[ranking] / (
                    eligible_overlap[ranking] + shrinkage
                )

                scores = {}
                if len(neighbor_indices) and len(candidate_columns):
                    neighbor_matrix = comparison_matrix[neighbor_indices][:, candidate_columns].toarray()
                    present = neighbor_matrix > 0
                    for local_index, movie_id in enumerate(candidate_ids):
                        values = neighbor_matrix[:, local_index]
                        mask = present[:, local_index]
                        weights = shrunk_weights[mask]
                        ratings = values[mask]
                        denominator = float(np.abs(weights).sum())
                        if denominator > 0:
                            scores[int(movie_id)] = float(
                                np.dot(ratings, weights) / denominator
                            )
                        else:
                            scores[int(movie_id)] = float(
                                smoothed_averages.get(int(movie_id), global_mean)
                            )

                top_movies = sorted(scores, key=scores.get, reverse=True)[:5]
                hits = sum(target_love.get(movie_id, False) for movie_id in top_movies)
                predictions = {
                    movie_id: scores[movie_id]
                    for movie_id in target_values
                    if movie_id in scores
                }
                customer_output["configurations"].append({
                    "model": "pearson_shrunk" if shrinkage > 0 else "pearson",
                    "neighbors": neighbor_count,
                    "minimum_overlap": minimum_overlap,
                    "shrinkage": shrinkage,
                    "precision_hits": hits,
                    "precision_denominator": len(top_movies),
                    "target_predictions": predictions,
                    "target_truth": target_values,
                    "top_movies": top_movies,
                    "hidden_target_count": len(target_values),
                    "eligible_neighbor_count": int(len(neighbor_indices)),
                })
    return customer_output


def aggregate(customer_results, candidate_count, candidate_rated_count):
    """Combine customer-level metrics into comparable model summaries."""
    configuration_metrics = {}
    for customer in customer_results:
        for configuration in customer["configurations"]:
            key = (
                configuration["model"],
                configuration["neighbors"],
                configuration["minimum_overlap"],
                configuration["shrinkage"],
            )
            metrics = configuration_metrics.setdefault(key, {
                "precision_hits": 0,
                "precision_denominator": 0,
                "rating_errors": [],
                "customer_coverage": 0,
                "recommendation_coverage": 0,
                "hidden_target_counts": [],
                "eligible_neighbor_counts": [],
                "top_movie_sets": set(),
            })
            metrics["precision_hits"] += configuration["precision_hits"]
            metrics["precision_denominator"] += configuration["precision_denominator"]

            truth = configuration["target_truth"]
            predictions = configuration["target_predictions"]
            metrics["hidden_target_counts"].append(
                configuration["hidden_target_count"]
            )
            metrics["eligible_neighbor_counts"].append(
                configuration["eligible_neighbor_count"]
            )
            metrics["top_movie_sets"].add(
                tuple(sorted(configuration["top_movies"]))
            )
            if truth:
                metrics["customer_coverage"] += 1
            if predictions:
                metrics["recommendation_coverage"] += 1
            for movie_id, prediction in predictions.items():
                if movie_id in truth:
                    metrics["rating_errors"].append(
                        float(prediction) - float(truth[movie_id])
                    )

    rows = []
    customer_count = len(customer_results)
    for key, metrics in configuration_metrics.items():
        errors = np.asarray(metrics["rating_errors"], dtype=np.float64)
        rows.append({
            "model": key[0],
            "neighbors": key[1],
            "minimum_overlap": key[2],
            "shrinkage": key[3],
            "precision_at_5": (
                metrics["precision_hits"] / metrics["precision_denominator"]
                if metrics["precision_denominator"] else np.nan
            ),
            "rating_mae": float(np.abs(errors).mean()) if len(errors) else np.nan,
            "rating_rmse": float(np.sqrt(np.mean(errors * errors))) if len(errors) else np.nan,
            "prediction_count": int(len(errors)),
            "customer_coverage": metrics["customer_coverage"] / customer_count,
            "recommendation_coverage": metrics["recommendation_coverage"] / customer_count,
            "recommendation_candidate_coverage": (
                candidate_rated_count / candidate_count if candidate_count else 0.0
            ),
            "distinct_top_5_sets": len(metrics["top_movie_sets"]),
            "median_hidden_targets_per_customer": float(
                np.median(metrics["hidden_target_counts"])
            ),
            "pct_customers_with_hidden_target": float(
                np.mean(np.asarray(metrics["hidden_target_counts"]) > 0)
            ),
            "median_eligible_neighbors": float(
                np.median(metrics["eligible_neighbor_counts"])
            ),
        })
    return pd.DataFrame(rows).sort_values(
        ["precision_at_5", "rating_rmse"], ascending=[False, True]
    )


def smoke_test():
    """Small self-test that never opens validation or test targets."""
    import numpy as np
    comparison = pd.DataFrame([
        {"userId": user_id, "movieId": movie_id, "rating": 4.0 + (movie_id % 2)}
        for user_id in range(1, 6)
        for movie_id in (10, 11, 12)
    ])
    movie_ids, cutoff = hidden_gem_pool(comparison)
    matrix, _, _, _, _ = load_sparse_comparison(comparison)
    assert cutoff == 5.0
    assert movie_ids == [10, 11, 12]
    assert matrix.shape == (5, 3)
    print("Synthetic modeling smoke test passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--customer-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--neighbors", type=int, nargs="+", default=[10, 20, 50, 100])
    parser.add_argument("--minimum-overlap", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--shrinkage", type=float, nargs="+", default=[0, 5, 10, 20])
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
        return

    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    comparison = pd.read_csv(OUT / "train_comparison.csv")
    profiles = pd.read_csv(OUT / "validation_profiles.csv")
    targets = pd.read_csv(OUT / "validation_targets.csv")
    hidden_ids, cutoff = hidden_gem_pool(comparison)
    smoothed_averages, global_mean = smoothed_movie_averages(
        comparison, BASELINE_SMOOTHING
    )
    matrix, user_ids, movie_ids, user_to_index, movie_to_index = (
        load_sparse_comparison(comparison)
    )

    rng = np.random.default_rng(42)
    eligible_customers = np.sort(profiles.userId.unique())
    customer_count = min(args.customer_count, len(eligible_customers))
    selected_customers = rng.choice(
        eligible_customers, size=customer_count, replace=False
    )

    profile_by_customer = {
        int(user_id): frame
        for user_id, frame in profiles.groupby("userId")
    }
    target_by_customer = {
        int(user_id): frame
        for user_id, frame in targets.groupby("userId")
    }

    tasks = []
    for customer_id in selected_customers:
        customer_id = int(customer_id)
        tasks.append((
            customer_id,
            profile_by_customer[customer_id],
            target_by_customer[customer_id],
            matrix,
            user_ids,
            movie_ids,
            user_to_index,
            movie_to_index,
            hidden_ids,
            smoothed_averages,
            global_mean,
            args.neighbors,
            args.minimum_overlap,
            args.shrinkage,
        ))

    started = time.perf_counter()
    customer_results = joblib.Parallel(
        n_jobs=args.workers,
        backend="threading",
        prefer="threads",
    )(joblib.delayed(evaluate_customer)(task) for task in tasks)
    elapsed = time.perf_counter() - started

    candidate_rated_count = len(
        set(hidden_ids) & set(comparison.movieId.astype(int).unique())
    )
    metrics = aggregate(
        customer_results,
        candidate_count=len(hidden_ids),
        candidate_rated_count=candidate_rated_count,
    )

    # This first pass reports precision and prediction coverage. Rating truth
    # is merged once here; no test target is read.
    report = {
        "dataset": "ml-32m",
        "split": "v2 validation",
        "customer_count": customer_count,
        "worker_count": args.workers,
        "parallel_backend": "joblib threading",
        "execution_seconds": elapsed,
        "hidden_gem_pool": len(hidden_ids),
        "hidden_gem_cutoff": cutoff,
        "neighbor_search": args.neighbors,
        "minimum_overlap_search": args.minimum_overlap,
        "shrinkage_search": args.shrinkage,
        "candidate_coverage": candidate_rated_count / len(hidden_ids),
        "validation_customer_count": len(selected_customers),
        "metrics": metrics.where(pd.notna(metrics), None).to_dict(orient="records"),
    }

    out = ROOT / "data" / "derived_32m" / "modeling"
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_initial_results.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
