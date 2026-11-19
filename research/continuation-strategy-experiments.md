# Continuation strategy evaluation

Updated November 19, 2026. This study adds two history-only allocation rules to the original first-mix replay environment. Current results are indexed in [EXPERIMENT_REGISTRY.md](EXPERIMENT_REGISTRY.md); execution procedures are in [workflow.md](workflow.md).

## Question and controls

Does observed prefix truncation help predict the probability of gaining a mixed group within an existing count/outcome state, and does blending prompt-specific and pooled token costs improve allocation?

| Arm | Probability | Cost | Role |
| --- | --- | --- | --- |
| `pooled_cost` | Original state table | State-pooled next-chunk cost | Primary reference |
| `token_cost` | Same table | Four times observed mean answer length | Original prompt-specific cost rule |
| `shrinkage_cost` | Same table | Equal blend of prompt-specific and pooled cost | Cost intervention |
| `prefix_probability` | Smoothed prefix-truncation estimate | Same pooled cost | Probability intervention |
| Cutoff 4/8/12/16 | Original cutoff policy | Actual token debits | Simple controls |

The prefix feature is high truncation when at least half of revealed answers reach the generation cap. A supported cell needs six distinct fitting prompts, or a larger support minimum specified by the plan. Its probability is `(mix_count + 6 * pooled_probability) / (observations + 6)`. Unsupported cells use the pooled estimate. Unsupported continuation states remain ineligible.

All arms sample independent answers in chunks of four, close a group at its first mixed reward outcome and cap at 16 answers. Every generated token is charged, including discarded uniform groups. The selector reads only observed history. Undispatched answers, evaluation labels and targeted review corrections do not enter its features.

## Evaluation design

`analyze_replay_strategies.py` uses five prompt-disjoint folds with seed 307. All 16 answers for a prompt stay in one fold. Probability/cost estimates and simple-control selection use the other four folds only. Paired order seeds are 53, 59, 61, 67 and 71. Repeated orders reuse prompts and are sensitivity checks, not independent experiments.

Report same-state selection changes separately from whole-trajectory divergence. Report mixed groups per 1,000 generated tokens, realized spend, unused budget, support and equal-prompt Brier. A verifier-status `incorrect` negative is not independently adjudicated mathematical contrast. Inspect the common token-reservation, window and run-budget constraints before interpreting quality differences.

## Current findings

The November 19 Colab recorded-label run gave pooled, shrinkage and prefix-probability yield of 0.7711 groups per 1,000 simulated tokens. Token cost was 0.7746; the small difference is sensitive to targeted scorer corrections. On the historical A100 cache, pooled, token cost and shrinkage were all 0.6442; prefix probability was 0.6360. These are development results with known label errors, not an established method ranking.

The [cross-cache record](cross-cache-replay-results.md) supplies complete input identities, repeated-run accounting and the subsequent batch-first comparison. Both caches have the same 60 development prompts and are not independent final evaluation sets. No adaptive-versus-fixed-8 learning improvement has been established.

## Reproduce

From the repository root, pass a complete existing raw response file explicitly:

```bash
python3 -B analyze_replay_strategies.py \
  --rollouts PATH_TO_RUN/rollouts.jsonl \
  --output-dir artifacts/replay-strategies.NEW
```

The current loader accepts only the calibration-only development plan for this command. Output directories are create-only. Reports contain configurations, source/input hashes, fitting manifests, comparisons and traces. The synthetic smoke checks mechanical behavior and must not be reported as model performance:

```bash
python3 -B research/synthetic_replay_smoke.py
```

`replay_strategies.py` also exposes calibration/evaluation commands for an explicitly supplied prompt-disjoint plan. Keep the original reserved final split unopened until the method and confirmation protocol are frozen.

## Verification and source history

The original prototype had 43 passing tests; prompt-disjoint evaluation expanded that historical suite to 50. These are records of their execution environments. Current validation counts are recorded with each subsequent change; skipped dependency checks are not passes.

The implementation started from baseline `4bd0327`. The first Colab source snapshot identifies `8787df205a7dbf86bacee3764da61ac748170512`, with notebook packaging in `45a6012`. Archived runs used `candidate_replay.py` and `candidate_development.py`; their current names are `replay_strategies.py` and `analyze_replay_strategies.py`. Historical source digests identify the executed version and are not replaced by current hashes.

The optional selector hook in `replay_feasibility.py` retains the original behavior when no selector is supplied. Tests cover baseline parity, observed-history isolation, support fallback, split separation, accounting and create-only outputs.
