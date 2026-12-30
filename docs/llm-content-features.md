# V4: structured LLM content features (synthetic-only implementation)

The optional content feature adapter separates **what the content communicates**
from its eventual outcomes. It complements numeric metadata, word/character
n-grams and pretrained embeddings; it is not a predictor or a substitute for
actual viewer feedback.

## Versioned feature contract

Every annotation is a fixed category or score, together with 0–3 annotation
confidence. Unknown is explicit; unobservable ordinal scores are null, not zero.

| Feature | Meaning | Output |
|---|---|---|
| Hook type | Communicative framing visible in supplied text | Question, outcome, challenge, story, comparison, claim, explanation, none, unknown |
| Hook clarity | Specificity and intelligibility of the opening promise | 0–4 or null |
| Technical depth | How deeply the input describes concepts, implementation and tradeoffs | 0–4 or null |
| Intended skill level | Technical level targeted in the text, not personal demographics | Beginner, intermediate, advanced, mixed, unknown |
| Specificity | Named methods, scope and actual proposed artifact | 0–4 or null |
| Curiosity | Specific open question or useful tension in the text | 0–4 or null |
| Practical payoff | Stated reproducible learning or usable outcome | 0–4 or null |
| Presentation structure | Tutorial, demonstrated artifact, narrative, explanation, comparison | Tutorial, demo, story, explainer, comparison, mixed, unknown |
| Evidence claim | Whether text claims citation, measurement, demonstration or other support | Fixed categories including unknown; no external fact verification |

The full anchoring rubric and schema are in [src/llm_content_features.py](../src/llm_content_features.py).
The schema and rubric versions are `content-features-v1` and `content-rubric-v1`.
The adapter validates integer type/range, categorical values, exact fields,
unknown/confidence consistency, response size, and the requested input scope.
It rejects extra free text; no creator identity, performance target, or inferred
audience demographic is part of the output schema.

## Provider-neutral interface

The module does not configure or select an LLM, make network requests, or read
credentials. A future approved adapter can implement the single `FeatureProvider.generate`
protocol method, receiving the bounded redacted text JSON, versioned rubric and
strict response schema. **Only synthetic fixtures are enabled in this version.**
The real-data scope is deliberately fail-closed even if a caller asserts approval.

Example using a test fixture provider, not a live model:

```python
from llm_content_features import ContentInput, extract_features, numerical_features

content = ContentInput(
    title="Build a task planner",
    description="An illustrative synthetic walkthrough of queue orchestration.",
    source_scope="synthetic_fixture",
    privacy_reviewed=True,
)
structured = extract_features(content, fixture_provider)
numeric = numerical_features(structured)
```

A privacy-reviewed text input is mandatory. Pass only title/description and
optionally an explicitly approved excerpt; never pass whole metadata records.
This interface defensively rejects common links, email/handles, IDs, engagement
counts, and explicit demographic-field patterns. That is not a comprehensive
PII detector: the caller must manually remove creator names, sensitive personal
details, protected traits, outcome claims and identifiers before any permitted
extraction. The rubric also tells the model not to infer them. Do not treat title
and description as observations of actual first-seconds audiovisual behavior,
full-video pacing, or claim accuracy; an authorized excerpt covers only that
excerpt. Confidence is a rubric annotation, not probability of real outcomes.

## Future approved integration and validation

`numerical_features` returns a stable vector of one-hot category values, bounded
ordinal scores, confidence values, explicit unknown-value flags, and excerpt-scope
indicator. It can form an optional V4 ablation block only after the data rights
and allowed processing scope have been reviewed. Do not place target outcomes,
video/channel identities, links or provider response text in the model inputs.
Use the same model identifier, schema and rubric for a full annotation batch;
version annotated features and keep any necessary local record-join key separate
from predictive columns. Validate blinded annotations, check repeated-run agreement,
compare an LLM-feature block with existing lexical/embedding blocks using inner
temporal + channel-disjoint folds, and evaluate a genuinely unseen cohort.
Do not use previously observed test outcomes to modify the feature rubric.

No actual LLM-based features, cross-channel derived metrics, third-party content,
or model results are produced by this implementation. All tests use deterministic
synthetic fixtures; API-data analysis remains paused pending approved scope.
