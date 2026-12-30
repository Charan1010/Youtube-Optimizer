# YouTube Environment Optimizer — experiment roadmap

**Goal:** use genuine public-video observations to predict performance, then choose feasible publication settings for a given channel. Tao is the first case study; the architecture is reusable for other topics. This is not reverse engineering YouTube's private ranking model.

## Phase 1 — Define the problem (complete)

| Category | Variables |
|---|---|
| Tunable inputs X | Title; description; tags and hashtags; thumbnail; duration; publish day/time; opening hook; pacing; time to meaningful demo; chapter structure |
| Context C | Subscriber count; evaluation age; topic and language; channel history when available |
| Dependent variables Y | Public views, likes, comments |
| Primary optimization objective | Maximize predicted views at a consistent evaluation horizon, holding context fixed (for Tao, approximately 35 subscribers, AI engineering and a technical walkthrough) |
| Secondary objectives | Likes and comments; later, watch time per impression from our own analytics |

Model weights are learned from observations, not set by the optimizer. A title embedding is a representation of an actual title, not an arbitrary number we can freely change.

## Phase 2 — Collect and audit real data (complete for V1)

- Official YouTube Data API v3; 64 searches across 16 topic groups, two date windows and two ordering methods.
- 2,680 unique candidate IDs → 1,442 eligible public videos of at least four minutes → 1,000 balanced records across 663 channels.
- The full eligible set covers 866 channels, including 217 videos from channels below 100 subscribers; 111 from channels with 20–100 subscribers.
- 24 metadata fields: title, description, tags, hashtags, thumbnail URL, video ID/URL, channel ID/name/subscriber count/size bucket, publication date, duration, views/likes/comments, age/age band, topic labels, search strata, language, provenance and snapshot time.
- Maintain the raw candidate set and balanced subset privately; do not commit API credentials or raw data into public Git.
- Missing private metrics (impressions, CTR, watch duration, retention) are not invented. The visual thumbnail, hook, pacing and time-to-demo features are not directly captured by this metadata; chapter markers can be inferred from description timestamps. Review quality and scope before adding them.

## Phase 3 — Feature engineering (V1 implemented)

1. Convert title and description into TF-IDF text features; use length and keyword-derived features.
2. Encode tags/hashtags as tokens and counts; parse chapter timestamp markers.
3. Encode duration and publication day/hour.
4. Introduce context variables: log subscriber count, log video age, topic and language.
5. If actual thumbnail images and video annotations are available through permitted methods, add image representations and reliable hook/pacing/demo timing labels. Keep missingness explicit.
6. Use views as the primary outcome: log(1 + views); likes and comments are outcomes, never pre-publication inputs.

## Phase 4 — Train predictive models (V1 complete, refinement underway)

Start with a simple baseline, not a complicated black box.

- **Model A** (context-only): Ridge regression using subscriber count, age, topic, language.
- **Model B** (metadata): same context plus controllable packaging features.
- Train on older videos; reserve the newest 20% and exclude their channels from training. Fit transformations on training data only.
- Initial result: train 999, holdout 289 (114 under 100 subscribers). Log-view R² 0.518 → 0.573; log MAE 1.827 → 1.700. Improvement is modest.
- For channels under 100 subscribers, R² remains negative (−0.407 → −0.381), so ranking settings for Tao is not yet reliable. Model error is substantial and outcomes are noisy.
- Next: evaluate suitable regularization/nonlinear and Bayesian approaches with group-aware internal validation; compare calibration and small-channel performance. No selecting by repeatedly peeking at the locked test set.

## Phase 5 — Validate before using the simulator (V2 complete; repeat after new sample)

- Compare holdout errors, error by subscriber bucket, calibration and learning curves.
- Initial metadata learning curve: with 245/531/730/999 training rows, holdout log R² was 0.422/0.472/0.509/0.573. More relevant data may help; sample representativeness and low-subscriber coverage matter more than blindly collecting 10,000 rows.
- Check feature leakage, missing data, and sensitivity to snapshot age and current subscriber count.
- Snapshot views at different ages are not true fixed-horizon labels; age conditioning is a proxy. Public data can reveal associations, not establish causal effects.
- **Go/no-go:** if the model does not add credible predictive value for Tao's context, do not label the predicted maximum as the best real-world configuration. Improve data or restrict recommendations to experiments.

## Phase 6 — Candidate simulation (first exploratory run complete)

Generate a finite feasible candidate space: real title options, description variants, relevant hashtags and tags, chapter presentation, upload timing, and valid thumbnail/edit options only where measured.

For each candidate x:

```text
Fix context c = actual channel size, topic, evaluation age.
Encode candidate x exactly as training data was encoded.
Predict performance and uncertainty: f(x,c).
Record candidate settings and predicted outcome.
```

Evaluate 2,000–10,000 distinct feasible combinations if enough are meaningful. No fake viewers, no fabricated CTR or simulated data presented as observations. The number of trials is not the number of model weights. If the search is small, enumerate it instead of padding it.

## Phase 7 — Bayesian optimization / TPE (after validation)

- Objective: maximize predicted performance conditional on fixed context, subject to honest content and user-defined constraints.
- Start with a handful of candidate trials; TPE divides evaluated settings into better and worse objective groups, estimates their parameter distributions, and proposes promising next settings.
- Compare TPE with uniform random search or exhaustive search under the same trial budget. A cheap small finite space can be enumerated directly; BO is useful when evaluations are expensive.
- Never tune subscriber count or the dependent variables themselves. Optimize actual copy/design settings; model weights belong to the predictive model.
- Report rankings and uncertainty, not a guarantee of more views. If validation is weak, run only an exploratory ranking labelled as such.

## Phase 8 — Real experiment and feedback loop (later)

1. Publish the selected authentic video/title/thumbnail.
2. Measure genuine views, impressions, CTR, watch time and engagement at fixed intervals using our own analytics.
3. If available, use YouTube's native title/thumbnail experiments; hold the other settings stable.
4. Update our estimates from actual outcomes, recalibrate for the channel, and choose the next feasible experiment.
5. Repeat until incremental improvements are no longer meaningful.

**Current position:** V2 completed and 3,024 actual candidate packages scored at fixed context. Small-channel temporal performance is still inadequate and models disagree on rankings. Bayesian optimization is on hold pending the dedicated under-100-subscriber collection and credible validation. See [V1/V2 results](results-v1.md). No predictive simulation has been represented as real YouTube results.
