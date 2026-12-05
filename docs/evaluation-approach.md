# Getflix — Customer / Comparison Evaluation

**Research question:** Can we predict which less-popular movie a person will love using the movie ratings of people with similar tastes?

## 1. Two roles

- **Customer:** the person whose preferences we want to predict.
- **Comparison group:** other users whose ratings provide evidence about shared tastes.

A customer provides some ratings (the visible profile). We hide the remaining ratings and predict them using the comparison group. The hidden ratings are ground truth, not model inputs.

## 2. Two independent levels of splitting

First partition users, not individual ratings, into mutually exclusive train, validation and test groups (proposed target: 70/15/15 by user, with a fixed seed). Freeze the user assignments before model development.

Then split each customer’s ratings into visible history and hidden prediction targets. For the initial experiment, use the earliest 50% as visible history and the remainder as targets; specify deterministic rounding and timestamp-tie handling before implementation. This is a simulation of a customer providing initial preferences, not necessarily the final onboarding design.

## 3. Rotate customer and comparison roles during training

Every eligible training user gets the opportunity to play customer. When one does, the remaining training users form the comparison group.

| Experiment | Customer | Comparison group |
|---|---|---|
| 1 | A | B, C, D |
| 2 | B | A, C, D |
| 3 | C | A, B, D |
| 4 | D | A, B, C |

For each rotation:

1. Temporarily mask the customer's hidden ratings.
2. Estimate similarities or learn a preference representation using only the comparison ratings and the customer's visible history.
3. Predict the hidden ratings.
4. Compare predictions against the hidden ground truth.
5. Repeat for the next customer.

A training user may contribute their ratings to other rotations, but no customer's hidden ratings may enter their own rotation's similarity calculations, fitted statistics, model, or candidate selection. Refit any affected components as needed. These rotations are development experiments, not an independent final performance estimate.

## 4. Validation and test

| Group | Purpose | Comparison data | Customer data |
|---|---|---|---|
| Train | Develop methods | Other training users | Visible history; hidden targets for development feedback |
| Validation | Select methods and hyperparameters | Training users only | Visible history; hidden targets for validation scoring |
| Test | Final independent assessment | Training users only | Visible history; hidden targets for final scoring only |

Validation and test users do not enter the comparison pool in the initial design. Freeze the selected method before opening test targets. Any preprocessing, popularity thresholds and model parameters used for evaluation must be derived from permitted comparison data, not hidden targets.

## 5. Why this design?

The original global chronological split left only 4.57% of test ratings belonging to users with training history. Rather than attempting personalization without any knowledge of a customer, this approach supplies a limited preference profile while retaining user-level independence for evaluation.

Two distinct questions are tested:

- Can the method generalize to a person it has never trained on?
- Can it predict that person's held-out preferences from a limited history?

## 6. Guardrails and open decisions

- Treat a missing rating as unknown, not dislike or proof that a movie is unwatched.
- Low rating count is a proxy for obscurity, not proof that a customer has never heard of a film.
- Keep the proposed 4.5-star love threshold and hidden-gem definition separate from model evaluation; compute popularity from permitted comparison data.
- Within-user chronology is not the same as global historical forecasting. Comparison users may have ratings later than a customer's profile cutoff; either restrict those ratings to the cutoff for a prospective evaluation or explicitly describe the experiment as offline preference prediction, not historical forecasting.
- Define minimum customer history, eligibility, coverage, scoring metrics, candidate handling, rounding, timestamp ties, and seed before running the revised experiment.
- Preserve the original split and its diagnostics as a record of the first design. Version the revised split rather than silently replacing it.

## 7. Implementation (v2)

Run `python scripts/customer_split.py --self-test` and then `python scripts/customer_split.py` after downloading MovieLens. The new files live in `data/derived_v2/`; v1 remains unchanged. User assignment uses SHA-256 ordering with seed 42 and floor boundaries at 70% and 85%. Customers need at least 10 visible ratings; the first floor(n/2) ratings sorted by timestamp then movieId are visible. Equal timestamps may straddle the mask, so this is offline preference prediction, not strictly prospective forecasting. Full training comparison ratings must be filtered through `customer_inputs` before fitting any rotation-specific features. Target CSVs are scoring-only. No models have been trained; synthetic split checks passed, real-data execution remains pending.

## 8. Revised decision: outcome-conditioned hidden-favorite recovery (32M)

**Decision (2026-12-04):** Deliberately ensure that a customer has at least one known loved hidden gem in the masked ratings, where possible. The purpose is to construct an evaluable discovery task rather than require a recommender to hit a known favorite that does not exist in the held-out records.

This supersedes the chronological 50/50 masking and 4.5-star relevance threshold for the revised experiment; the earlier protocol and results remain historical.

- Preserve the existing user-disjoint train/validation/test assignments.
- Rank each customer's rated movies by popularity measured solely in the permitted comparison group. Keep the most popular approximately 70% visible and the least popular approximately 30% hidden. Use deterministic rounding and tie handling.
- Define a loved movie as a rating of **4.0 stars or higher**. If the hidden portion has no loved eligible hidden gem but the visible portion contains one, swap a deterministically selected eligible favorite into the hidden portion and one hidden rating back into the visible portion, preserving the mask sizes. Keep all star-rating levels available for preference modeling; do not intentionally restrict targets to positive ratings only.
- Keep the minimum-five-rating hidden-gem floor and comparison-derived median popularity cutoff. Do not use the customer's own ratings to compute comparison statistics in a training rotation.
- Rank the entire eligible hidden-gem catalog excluding visible-profile movies, not a shortlist of hidden targets. The masking/evaluation process may know the held-out outcomes, but the recommender must not receive hidden movie identities, ratings, or per-customer eligibility labels.
- Use Hit Rate@3, @5 and @10 as primary metrics: at least one observed loved hidden gem in the top K. Report the number and fraction of eligible customers, conditional hit rates among them, and all-customer observed hit rates separately. Keep precision and rating errors as secondary metrics with explicit denominators.
- Apply the same masks, candidate pools and scoring protocol to every model. Freeze the masking algorithm before final testing; construct test masks only in an isolated evaluation step after model selection. Do not inspect test outcomes during development.

**Why this is scientifically acceptable:** Outcome-conditioned masking is a legitimate offline experiment if disclosed. It ensures that an observable relevant item exists without directly supplying the answer to the recommender. However, selecting masks using ratings changes the visible information and target distribution, and can indirectly create exploitable signals; it is not an unbiased estimate of real-world discovery or ordinary chronological prediction. It also conditions the primary result on customers with at least one known eligible favorite. Unrated movies remain unknown, not confirmed failures. The large catalog alone does not remove these limitations.

**Interpretation:** Getflix measures whether known preferences can recover deliberately withheld obscure favorites. It does not establish that a person has never heard of a recommendation or that they would love a genuinely unseen film.

**Modeling sequence:** First compare the smoothed baseline, ordinary Pearson and Pearson with shrinkage under the revised evaluation. Defer IDF/popularity-weighted Pearson until after this comparison so the effects of the evaluation change and the similarity change can be distinguished.

**Status:** Decision recorded; implementation and revised results are not asserted by this document update.
