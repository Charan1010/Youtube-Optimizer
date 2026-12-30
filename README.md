# YouTube Environment Optimizer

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

## Status
- V0: official metadata collector and initial predictive baseline.
- Next: candidate ranking, thumbnail visual features, observed hook/pacing annotations, optimization with uncertainty and real experiments. The public dataset has thumbnail URLs, not image embeddings; hook, pacing and time to demo are not observed yet. Chapter markers are inferred from description timestamps.
- See docs/modeling.md for the experimental design.

