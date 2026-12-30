# V4 feature engineering — implementation checkpoint

This document is separate from the original roadmap and the V2 experiment. No new R² result is claimed.

## Prepared components

- Local MiniLM semantic encoder (384-dimensional embeddings; pinned compatible tokenizer and verified public model weights; model artifacts are not committed).
- Richer title/description/tag word and character features, lexical styling, topic representations, feature reduction and context interactions.
- Eleven predeclared model configurations and train-only chronological/channel-disjoint inner evaluation, with outer test explicitly reused.
- Provider-neutral LLM content-feature interface with nine versioned features, consistent rubric, confidence and unknown indicators. See [LLM features](llm-content-features.md). Only synthetic fixtures are currently enabled for that interface.
- 21 offline tests passed.

## Data-use checkpoint

The V4 code is generic, not a live service and not an automated collector. Actual new feature generation, embedding of collected competitor records, and V4 training were paused before producing new results. For YouTube API-derived data, verify documented permission for the applicable analytics use case before processing. The CLI confirmation is a guard, not authorization in itself. Do not extract protected or restricted audiovisual content or bypass access/rate limits.

See [YouTube developer policy guide](https://developers.google.com/youtube/terms/developer-policies-guide) and [additional derived metrics policy](https://developers.google.com/youtube/terms/derived-metrics-policy). The official captions API requires permission to edit a video's caption tracks. No raw data, credentials, model weights, competitor thumbnails, videos or transcripts are included in the repository.

## Next decisions

1. Confirm the approved data and analytical scope.
2. Use a permitted dataset or independently supplied authorized data for V4.
3. Fit transforms on training folds only; choose the model on internal folds; report the reused holdout and then a genuinely fresh holdout.
4. Compare lexical, semantic, contextual and optional LLM feature blocks before choosing an ensemble. Do not incorporate actual outcomes into inputs.
5. Only optimize settings when predictive quality is adequate.
