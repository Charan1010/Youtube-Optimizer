# YouTube Environment Optimizer

> **Data-use checkpoint:** Further third-party API collection and derived analytics are paused pending confirmation of the approved use case. The [V4 offline implementation](docs/experiment-v4-features.md) is available for permitted datasets; no new model score is claimed. Review [YouTube's developer policies](https://developers.google.com/youtube/terms/developer-policies-guide) before using the collection or modeling commands below.

A reusable research project for evidence-based YouTube publishing decisions. The initial benchmark is AI-engineering videos. No fake engagement, automatic commenting, or policy evasion.

## Pipeline
1. Collect public metadata using the official YouTube Data API.
2. Audit sample coverage, missing values and provenance.
3. Encode real candidate titles, descriptions, hashtags and other observable packaging features.
4. Compare context-only and packaging models on unseen channels and newer videos.
5. Only after validation, optimize feasible candidate settings (not arbitrary text/image vectors).
6. Test using real channel analytics, and update the model.

```bash
python src/collect_youtube_metadata.py --target 1000
python src/train_baseline.py --data data/candidate_metadata.csv
python -m unittest discover -s tests
```

Data and API keys are not committed. Set the API key securely in YOUTUBE_API_KEY only when collecting; model training does not need any credential.

## Validation and candidate simulation

```bash
python src/validate_model.py --data data/candidate_metadata.csv
python src/score_candidate_metadata.py --data data/candidate_metadata.csv
# Other videos: pass --candidate-config path/to/your_config.json and context flags
python src/collect_small_channels.py --seed data/candidate_metadata.csv --max-subs 100 --target 1000
```

V2 evaluates six predictors on a temporal, channel-disjoint holdout; includes repeated grouped splits and empirical uncertainty checks. It evaluates feasible combinations of actual titles, description openings, tags and hashtags at fixed context. It does not simulate fake users or forecast private analytics. See [initial results](docs/results-v1.md) and [experiment roadmap](docs/experiment-roadmap.md).

## Status
- Benchmark collection and V2 validation complete; candidate evaluations exploratory because the small-creator cohort does not generalize reliably.
- Targeted small-channel collector tested offline; pending collection with authorized API access.
- Next: additional small-creator observations, thumbnail visual features, observed hook/pacing annotations, optimization with uncertainty and real experiments. The public dataset has thumbnail URLs, not image embeddings; hook, pacing and time to demo are not observed yet. Chapter markers are inferred from description timestamps.
- See docs/modeling.md for the experimental design.

