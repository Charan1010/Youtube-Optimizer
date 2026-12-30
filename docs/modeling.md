# Modeling and optimization protocol

## X: tunable candidate inputs
Title (TF-IDF or embedding plus lengths), description (vector plus lengths), tags and hashtags (tokens and counts), thumbnail (actual image vector/features once collected), duration, publication day/time, hook, pacing, time to meaningful demo, chapter structure. Never pretend unobserved video-level characteristics are observed.

## C: fixed context
Channel subscriber count, video age/evaluation horizon, topic, language, channel history if collected. Subscriber count is current snapshot rather than historical count; it is not a decision variable.

## Y: outcomes
Views primary, likes and comments secondary. All are contemporaneous public observations, not pre-publication inputs. No public competitor impressions/CTR/retention. Avoid leakage from outcomes, IDs, links, or channel name. Watch time per impression from own analytics is an eventual objective.

## Baseline and validation
Predict log(1+views) using context-only Ridge, then context plus metadata features. Hold out newest 20% by publication date; remove their channels from training. Internal tuning must respect channels. Report out-of-sample log error and small-channel results, not just training fit. Compare learning-curve sizes. Evaluate topic and creator-size coverage and missingness. Snapshot outcomes are not fixed-horizon ground truth; age conditioning is an approximation. Observational performance is not causal.

## Optimization
Select actual feasible titles/descriptions/thumbnails, keep channel size and topic fixed, choose an evaluation horizon. Search with TPE or enumeration and validate with measured real-world trials. If metadata does not improve held-out performance, report that; do not optimize noise. Preserve uncertainty and avoid extrapolation beyond support. Do not use fake traffic or bypass platform controls. Raw data is kept outside Git and refreshed/deleted in accordance with API policy.

