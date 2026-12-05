# Decision — v4: Recover obscure favorites with five recommendations

**Status:** Accepted design; implementation and results pending. Supersedes v3 masking and the personalized fallback approach. Keep v1–v3 as historical experiments.

## Objective

Given a customer's known movie preferences, can we recover at least one of their deliberately hidden, lesser-known favorite movies in five recommendations? A favorite is a rating of at least 4.0 stars. Obscurity refers to the number of ratings, not the average star rating.

## Popularity and masking

- Preserve MovieLens 32M and existing user-disjoint train/validation/test assignments, with rotating customer/comparison roles in training.
- Compute movie popularity from permitted comparison users only; exclude the current training customer entirely from their own comparison statistics.
- Compute the upper hidden-gem cutoff as the median rating count among movies with at least three comparison ratings. Allow all movies with one or more comparison ratings at or below that cutoff; three is used to calculate the upper threshold, not as a lower eligibility floor.
- For each customer, identify all movies rated 4.0 or higher. Order them by ascending comparison popularity, breaking ties by movie ID. Hide the least popular 40% (proposed deterministic rounding: floor(0.4 × favorite count)); retain the remaining favorites and every lower-rated movie in the visible profile. Do not hide 40% of all ratings.
- Movies without comparison ratings have count zero for masking but are not eligible recommendations. Only hidden favorites within the eligible pool can count as hits. Report customers with zero eligible hidden favorites, rather than secretly changing masks to guarantee a hit.

## Recommendations

Find similar comparison users from visible ratings alone. Gather eligible, non-visible movies those neighbors loved. Rank only this neighbor-supported subset and return up to five unique titles. No fallback to general movie averages in personalized recommendations. Keep a separate smoothed nonpersonalized baseline with the same popularity eligibility and visible-item exclusions.

A simple proposed evidence score is the similarity-weighted fraction of selected neighbors who rated a candidate at least 4.0, among selected neighbors who rated it at all; use positive similarity weights only, and report support counts. Resolve ties deterministically, preferring greater supporting evidence. This is a ranking confidence heuristic, not a calibrated probability; one perfect vote is not strong statistical evidence. The model need not score every catalog item or predict exact star ratings. Keep sparse operations and reuse similarity computations; no large grid or production architecture.

## Evaluation

- Primary: Hit Rate@5, the fraction of customers with at least one eligible hidden favorite recovered in up to five recommendations. Report conditional hit rate for customers with at least one eligible target and the all-customer observed hit rate, with denominators.
- Report the number of eligible customers, target count, candidate coverage (including whether any hidden favorite is supported by neighbors), fraction receiving five recommendations, and list-length distribution. Optionally report precision@5 with five fixed slots; absent slots do not count as successes. Do not treat unobserved ratings as confirmed dislikes.
- Compare models on identical masks and evaluation customers. Use the same 500 validation customers as before for a focused comparison, then decide whether further runs are useful. Do not generate test masks or inspect test outcomes before the method is frozen.
- Hidden movie identities, ratings, target eligibility and outcomes are evaluator-only. The recommender receives only comparison data, visible ratings and comparison-derived popularity eligibility.

## Interpretation and limitations

This is an outcome-conditioned offline favorite-recovery experiment, not unbiased prospective discovery. The mask deliberately selects positive outcomes and changes the visible information distribution. Report these conditions explicitly. A hidden favorite is a previously rated movie; low popularity is a proxy for unfamiliarity, not proof a customer has never heard of a film. The revised metrics cannot be directly compared with v3 as if the evaluation task were unchanged.

**Open implementation choices:** The floor rounding, movie-ID tie break, evidence heuristic and positive-weight restriction are proposed operational defaults; document and validate them before running. No model or data files are modified by this decision.
