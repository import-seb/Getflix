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
