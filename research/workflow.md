# Experiment workflow

This is the shared procedure for rollout-allocation research. Current protocols/results are in [experiments.md](experiments.md); literature and next hypotheses are in [new-allocation-methods.md](new-allocation-methods.md). The original README, project context and November 7 review retain their baseline content.

## Parallel workstreams

Allocation research and measurement development proceed in parallel. Literature review and bounded prototypes do not wait for an existing method to succeed. Each executed experiment needs its own written hypothesis, matched controls and advancement criterion.

| Workstream | Work and evidence |
| --- | --- |
| Allocation | Investigate one mechanism, implement it and its controls; verify observed-history-only decisions and token accounting. |
| Measurement | Validate inputs, inspect scoring failures, compare decisions and explain uncertainty. |
| Learning | Integrate the selected allocator with GRPO; measure actual accuracy against training compute on reserved questions. |

## Repository responsibilities

| Location | Responsibility |
| --- | --- |
| Root modules / JSON plans | Generation, scoring, training, shared replay entry points and frozen study settings. |
| `methods/` | Allocation rules separated from data access. |
| `tests/` | Mathematical, leakage, accounting, compatibility and packaging checks. |
| `scripts/` | Colab execution and notebook builders. |
| `research/` | These three guides, compact result/review data and analysis scripts. |
| `artifacts/` | Ignored inputs and generated reports, traces, notebooks and logs. |

| Component | Entry point |
| --- | --- |
| Original pooled/token-cost replay | `replay_feasibility.py` |
| Prefix probability / shrinkage cost | `replay_strategies.py` |
| Prompt-disjoint first-mix evaluation | `analyze_replay_strategies.py` |
| Batch uncertainty / matched evaluator | `methods/batch_uncertainty.py`, `batch_allocation_replay.py` |
| Partial-label batch scenarios | `research/run_batch_screen.py` |
| Per-question cross-cache diagnosis | `research/diagnose_batch_replays.py` |
| Actual fixed-8 learning | `fixed8.py`, `smoke_fixed8.py`, `pilot_fixed8.py` |

## 1. Specify the experiment

Append an entry to [experiments.md](experiments.md) before execution: identifier, hypothesis, changed component, controls, data/scorer hashes, fitting/evaluation manifests, seeds, primary metric, compute ceiling, actual-spend tolerance and advancement criterion. Afterwards append all checkpoints, failure analysis and the advance/revise/stop decision.

A continuation generates four new independent answers to the same question; it does not extend a truncated answer. First-mix replay closes mixed groups; batch-first replay keeps them eligible. Controls must share the same environment. Prediction Brier, mixed-group yield and actual learning accuracy are different endpoints.

## 2. Verify the inputs

Raw caches are external artifacts. An original run directory contains `rollouts.jsonl` and `config.json`. Each question needs 16 indexed answers with consistent reward/status and token fields. Loaders reject missing/duplicate indices and inconsistent records. [results.json](results.json) identifies both validated caches; do not merge their response files.

The batch sensitivity runner accepts original files directly. Its fallback requires `metadata.jsonl` plus matching `audit-export.json`. [scorer_review.json](scorer_review.json) belongs only to the Colab cache; cache and answer hashes prevent applying its corrections to different response texts. Raw text is required for answer review.

Keep fitting/evaluation questions separate and all answers for a question together. New responses on already-inspected questions are a development sensitivity, not an independent final test.

## 3. Verify the implementation

Use Python 3.10 or newer. The complete suite was verified on Python 3.13 with the pinned verifier:

```bash
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  python -B -m unittest discover -s tests -v
python3 -B research/synthetic_replay_smoke.py
```

Report skipped tests separately. Synthetic output validates mechanics and is not measured model performance. Check hidden-future isolation, fitting separation, baseline parity, immutable inputs and accounting.

## 4. Run matched CPU replay

Use a new output directory per run and execute separately for each cache:

```bash
python3 -B analyze_replay_strategies.py \
  --rollouts PATH_TO_RUN/rollouts.jsonl \
  --output-dir artifacts/replay-strategies.NEW
python3 -B batch_allocation_replay.py \
  --rollouts PATH_TO_RUN/rollouts.jsonl \
  --output-dir artifacts/batch-NEW
python3 -B research/run_batch_screen.py \
  --run-dir PATH_TO_COLAB_RUN \
  --output-dir artifacts/batch-sensitivity-NEW
```

Evaluators write `summary.md`, `comparison.csv` and `report.json`. Inspect same-state choices, every declared token checkpoint, realized spend, support and scoring sensitivity. Repeated order seeds reuse questions and are not independent experiments. A cached fixed-8 reference is not a trained fixed-8 model.

For per-question diagnosis, create `historical-a100/` and `colab-l4/` under a comparison root. Each contains `rollouts.jsonl` and its batch output at `batch-reproduction/report.json`:

```bash
python3 -B research/diagnose_batch_replays.py \
  --root PATH_TO_COMPARISON_ROOT \
  --output artifacts/batch-diagnosis-NEW
```

Generate a code-only notebook on demand. It reads an existing cache in the target runtime, verifies its hash/reference behavior and runs source separately from an existing checkout:

```bash
python3 -B scripts/build_batch_screen_notebook.py \
  --report PATH_TO_BATCH_REPORT/report.json \
  --rollouts artifacts/EXISTING_RUN/rollouts.jsonl \
  --output artifacts/batch-reproduction.ipynb
```

Optional diagnostics use the same original run directory. The headroom script uses future information only as an explicitly labeled oracle; label sensitivity requires the matching review file:

```bash
python3 -B research/analyze_saved_headroom.py \
  --run-dir PATH_TO_RUN --output artifacts/headroom-NEW.json
python3 -B research/replay_review_sensitivity.py \
  --run-dir PATH_TO_COLAB_RUN --review research/scorer_review.json \
  --output artifacts/first-mix-sensitivity-NEW.json
```

## 5. Diagnose and decide

| Finding | Decision |
| --- | --- |
| Data, label or accounting mismatch | Fix/version the measurement; rerun every affected arm. |
| Allocation unchanged | Inspect score margins/support; revise or stop the mechanism. |
| Benefits reverse across caches, budgets or labels | Keep exploratory; formulate a specific next hypothesis. |
| Useful mechanism and credible learning-value hypothesis | Freeze a bounded training comparison and its endpoint. |

This procedure does not block parallel research. A proxy improvement is supporting evidence, not proof of better learning; a weak proxy does not establish that every training-time adaptation is ineffective.

## 6. Test learning and confirm

The adaptive-versus-fixed-8 training runner is not yet implemented. It needs variable-size groups, within-group advantages, explicit prompt/completion loss weighting, checkpoint persistence and accuracy evaluation. Verify parity with fixed-8 on identical eight-answer inputs.

Each arm collects subsequent answers from its own changing policy. Match initialization, scorer, optimizer, data and cumulative-token checkpoints. Log discarded/optimized tokens, update count, time and memory. Use a non-ceiling development evaluation; freeze the method before evaluating questions unused in development.

## What belongs in Git

Commit reviewable source/tests, these guides, small reproducibility inputs and compact numerical summaries. Keep raw caches, full action traces, generated CSV/JSON reports, source-packed cells/notebooks and session logs under ignored `artifacts/` or a separate shared artifact location. Record hashes and reproduction commands. File extension alone does not determine repository suitability.
