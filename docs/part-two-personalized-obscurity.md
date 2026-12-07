# Getflix Part Two — Personalized obscurity

Status: deferred research idea, not an implementation decision for Part One.

Part One defines obscurity globally using comparison-user rating counts. Part Two could instead ask what is unfamiliar or outside the usual viewing habits of a particular customer.

Examples proposed by Sebastian:
- A viewer who primarily watches obscure films may discover a globally popular movie outside their usual viewing habits.
- A viewer who primarily watches action movies may discover a romantic comedy outside their usual genre preferences.

Potential experiment: distinguish global popularity from personal novelty, using only visible customer history and comparison data to estimate personal exposure or genre familiarity. Evaluate personal novelty together with predicted enjoyment; being outside someone's usual tastes does not automatically make a movie desirable or unknown to them. Ratings alone cannot establish awareness or exposure, so actual unfamiliarity would require separate feedback.

Keep the current v4 masks, eligibility, and metrics unchanged for Part One unless a separately documented decision changes them. A possible Part One follow-up is to study customers with demonstrated interest in globally obscure movies, using visible-profile evidence for cohort eligibility and reporting cohort size and coverage. No threshold has been selected. Do not use held-out test outcomes to select a cohort or tune methods.
