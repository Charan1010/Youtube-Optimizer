# Initial benchmark and simulation results

## Dataset
1,442 eligible videos, 866 creators (1,000 balanced records, 663 creators). Training: 999 older records; temporal holdout: 289 newer records on channels excluded from training. 114 of the holdout videos have creators below 100 subscribers. All views are snapshot counts, not measured fixed-horizon views.

## Temporal holdout: log(1 + views)

| Model | All channels R² | Under 100 subscribers R² | Under 100 MAE (log) |
|---|---:|---:|---:|
| Small-channel median | -0.084 | -0.845 | 1.526 |
| Ridge context | 0.518 | -0.407 | 1.340 |
| Ridge metadata | 0.573 | -0.381 | 1.285 |
| Nonlinear context | 0.597 | -0.174 | 1.164 |
| Nonlinear metadata | 0.570 | -0.314 | 1.296 |
| Hybrid text residual | 0.584 | -0.256 | 1.257 |

Every small-channel temporal R² is negative. The best model for this cohort is nonlinear context-only, not a title/description model. Group-only splits look better, but that does not resolve temporal distribution shift. Approximate nominal 90% conformal intervals cover only 78–85% of held-out small-account outcomes; multiplicative radii are large (~7.9–12.4 on views+1).

## Exploratory simulation
3,024 distinct feasible metadata packages, from 28 titles × 6 description openings × 6 tag sets × 3 hashtag sets. Fixed context: hypothetical 35 subscribers, 30-day age, case study, actual long-cut duration 928.433 s, hypothetical publication time. Descriptions retain chapter timestamps, public links, project credit and generated content disclosure. This is **not** a real publication experiment.

Three fitted candidate scorers disagree: rank correlation ridge vs nonlinear is approximately zero; ridge vs hybrid 0.4105; nonlinear vs hybrid 0.7288. Differences in candidate scores are smaller than observed validation uncertainty. There is no credible optimum. The candidate table is exploratory and remains outside Git.

## Decision
Do not recommend Bayesian optimization of candidate rankings yet. A weak predictor can produce a mathematically optimized but practically meaningless answer.

Small-account support is thin: 84 relevant records from channels with 20–70 subscribers, only 22 of those at 7–45 days age, and zero from the media topic. Collect additional diverse channels under 100 subscribers and their relevant uploads, deduplicate against the first benchmark, and use new channel-disjoint chronological holdouts. Add observed thumbnail, pacing, hook and first-demo features only when supported by authorized data.

No competitor impressions, CTR or retention available; no fake engagement, causal claim or guaranteed views uplift. Results use real public metadata; raw records, generated score tables, credential secrets and fitted models remain outside the public repository.
