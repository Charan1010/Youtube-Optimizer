# Experiment roadmap V2 — target-specific data and realistic scenarios

The original [experiment roadmap](experiment-roadmap.md) and the first [results](results-v1.md) remain unchanged. This is a separate experiment, following the V1 finding that broad AI-engineering data did not predict small-creator performance reliably.

## 1. Decide which path to use

| Situation | Appropriate path |
|---|---|
| Enough relevant real observations | Learn/evaluate a decision model directly from real data. Optimize actual feasible decisions; no synthetic training data is needed. |
| Sparse target data, reliable transferable model | Generate plausible target-context candidate settings, predict their outcomes and optimize the model estimates. |
| Sparse target data and unreliable prediction | Collect more representative real observations; retrain and validate. Simulation cannot create missing evidence. |

We started V2 on the third path. The objective remains predicted views at a fixed, relevant horizon, with channel context fixed during decision optimization. Real future watch-time metrics may become the objective when private channel analytics are available.

## 2. Dedicated small-channel data collection (complete)

- 24 additional searches and expansion of verified small-channel upload histories.
- 14,042 unique candidate IDs; 3,269 eligible videos from 308 channels, all below 100 subscribers.
- 1,000 balanced examples retained separately; the full eligible sample is used for modeling.
- 216 videos overlap the original benchmark; deduplicate by video ID, retain one observation per video for this analysis and preserve observed age/snapshot metadata.
- Combined dataset: **4,495 unique videos, 978 creators, 3,270 under 100 subscribers**, 1,615 from creators with 20–70 subscribers.
- Target-relevant slice: 589 videos from 20–70-subscriber channels with video age 7–45 days, versus 22 in V1.
- The new sample includes 767 videos from 112 creators not present in the original dataset.
- All candidates were AI/agent-title filtered; 3,085 explicitly match AI/LLM/RAG/MCP and related terms, 184 match agent-related text only. Topic labels on expanded videos are inherited from seed discovery and require screening. No claim that every video is an identical engineering walkthrough.

## 3. Retrain and test (complete)

Keep the same feature families so the comparison to V1 is meaningful: numerical context and duration, title/description/tag TF-IDF, hashtag and chapter counts, publication timing, topic/language categorical features. Image embeddings, actual hook/pacing annotations and private competitor retention metrics remain unobserved.

Two evaluation sets:
- **Fresh confirmatory holdout:** latest 154 videos (37 completely novel channels), all below 100 subscribers. 54 have 20–70 subscribers. 3,228 training rows; no overlapping channel IDs or video IDs.
- **Original V1 holdout (reused):** retains a benchmark comparison but is not an independent confirmatory result.

On the fresh cohort, the strongest hybrid text model achieved log-view R² **0.019 for under-100 channels**, and **0.135 for 20–70 subscribers**. Mean absolute log errors were 1.138 and 1.165 respectively. Empirical prediction interval radius is still roughly 9.38× on views+1. The target-specific signal is weak; a positive R² is not sufficient evidence of a better publishing decision.

## 4. Compare real historical settings first (complete)

For the strict matched context (20–70 subscribers, video age 7–45 days, duration approximately 600–1,800 seconds), the training set contains 143 real videos from 27 creators; only two media-topic records and no case-study labels. Median observed views: 18; interquartile range 9–39. This is descriptive, not a forecast for Tao.

This is the central reason not to treat the entire small-channel cohort as equally relevant. The matched observed distribution is the first diagnostic. A direct optimization based on sufficiently comparable actual outcomes would avoid synthetic rows; it is not supported strongly enough yet to identify a robust configuration.

## 5. Replace V1 grid with conditional scenario sampling (exploratory, complete)

V1 enumerated 3,024 combinations of fixed title, description, tag and hashtag options. That tests feasible menu choices, but does not model how packaging features occur together in the target environment.

V2 uses **conditional Monte Carlo / empirical joint resampling**:
1. Fix the context near the intended channel, video age and duration.
2. From real matching historical rows, sample with channel balancing and context weights. Sample the entire row together so title length, description length, tag count, hashtags and chapter count maintain their joint relationships.
3. Use sampled packaging characteristics to select plausible actual candidate options. Preserve the user's authentic title/description choices, required credit, links and chapters. Do not optimize arbitrary text vectors.
4. Evaluate candidate settings using the trained outcome models. Do not treat sampled or predicted outcomes as new measured training data.

5,000 draws → 2,413 distinct complete metadata packages. Effective sample size ≈48; this is a finite historical cohort, not a source of independent new observations. Model rank correlations remain weak (HGB vs ridge −0.074; HGB vs hybrid 0.139). Candidate score differences remain smaller than uncertainty.

**Decision:** this exploratory sampling does not enable credible TPE optimization. No new publishing policy or guaranteed maximum is claimed.

## 6. Next collection batch and decision gate

The next discovery batch has 12 new long-tail searches and can expand upload histories to three pages per creator. It preserves earlier archives. A target of 10,000 is a cap, not a promise; prioritize distinct creators and relevant topics. Deduplicate and screen the new sample, then reserve a fresh evaluation group, repeat the tests and determine if the direct real-data route is justified.

If supported, use observed outcomes to initialize a contextual surrogate, evaluate a small feasible set of real content choices, and use Bayesian optimization only when a larger search warrants it. Otherwise improve information: new independent creators, more relevant topics, reliable thumbnail/hook/pacing observations, and ultimately actual channel analytics.

No fake traffic, fabricated target labels, policy circumvention or raw dataset/credentials committed to public Git.

## Current status

Targeted data collected; V2 retraining and conditional sampling complete; validation still limits a trustworthy optimization. Additional discovery batch prepared separately.
