# Experiment workflow

Updated November 19, 2026. This document defines the shared procedure for designing, implementing, evaluating and reporting rollout-allocation experiments. The root README retains the original baseline instructions. The [registry](EXPERIMENT_REGISTRY.md) records prior attempts; the [method index](METHOD_INDEX.md) maps them to code.

**Goal:** improve held-out math accuracy at matched training compute versus actual fixed-8 GRPO. We first screen allocation mechanisms on CPU, then train a selected method. A good replay result earns a training experiment; training accuracy is the final quality endpoint.

## Parallel research and evaluation

Method research, implementation and measurement work proceed in parallel. Literature review and bounded prototypes do not need to wait for an existing method to produce a positive result. Each executed experiment records its own hypothesis and settings before looking at its results.

| Workstream | Ongoing work | Connection to evaluation |
| --- | --- | --- |
| Allocation research | Review mechanisms, specify one change, implement a bounded prototype and matched controls. | Use the same replay/accounting harness for comparable methods. |
| Measurement and diagnosis | Verify inputs and labels, inspect decisions and failure cases, improve reproducible reporting. | Supply a common scoring contract and explain uncertainty in the comparisons. |
| Learning integration | Support variable group sizes, fixed loss weighting, checkpoint persistence and accuracy evaluation. | Verify mechanics before a bounded pilot; reserve independent questions for confirmation. |

The numbered procedure below applies to each experiment. It is not a queue that blocks other workstreams. Define advancement criteria for the particular hypothesis; a prediction proxy does not substitute for actual learning value.

## Core concepts and code responsibilities

A **prompt** is one math problem. A **rollout** is one independent sampled answer. A **group** contains answers to that same problem. With binary rewards, `[0,0,0,0]` is uniform and has zero reward-derived relative advantages; `[0,0,1,0]` is mixed and supplies a reward contrast. A continuation samples four new independent answers to that prompt. It does not resume a truncated answer.

| Component | Decision / responsibility | Code |
| --- | --- | --- |
| Pooled scheduler | Rank next-chunk mix probability divided by pooled token cost. | `replay_feasibility.py` |
| Token-cost scheduler | Keep the same probability; use four times observed mean answer length as cost. | `replay_feasibility.py` |
| Shrinkage cost | Blend prompt-specific and pooled costs equally. | `replay_strategies.py` |
| Prefix probability | Use supported observed-truncation strata to adjust mix probability. | `replay_strategies.py` |
| Development evaluation | Fit only on other prompts; compare decisions, quality and cost; export reports. | `analyze_replay_strategies.py` |
| Batch uncertainty | Allocate extras by expected posterior-variance reduction per token, including already-mixed groups. | `methods/batch_uncertainty.py`, `batch_allocation_replay.py` |
| Actual fixed-8 training | Generate eight answers per prompt, compute relative advantages and run optimizer updates. | `fixed8.py`, `smoke_fixed8.py`, `pilot_fixed8.py` |

For a concrete score example, a fresh action with mix probability 0.6 and cost 1,000 scores 0.0006. A continuation with probability 0.4 and cost 500 scores 0.0008 and ranks first. A better length prediction matters only if it changes the ranking.

The batch allocator starts with `Beta(1,1)` and updates to `Beta(successes+1, failures+1)`. Four observed successes give a posterior mean of `5/6`, leaving uncertainty. Reducing this uncertainty helps estimate reward probability; actual GRPO learning still needs optimizer updates and accuracy evaluation.

## 1. Define one experiment before running it

Create `research/experiments/DEV-003-<name>.md` using the template at the end. DEV-003 has not been assigned a method or run. State one hypothesis, the changed component, matched controls, primary metric, compute ceiling, and an advancement criterion. Record the owner and freeze the design before inspecting new results.

For example, “reduce uncertainty about success probability” and “collect more mixed groups” are different objectives. Choose the objective first, then choose its comparison environment:

| Environment | Actions and stopping rule | Matched comparison |
| --- | --- | --- |
| Existing first-mix replay | Offer fresh prompts and uniform groups; generate four answers; close a group at its first mix; cap at 16. | Pooled, token-cost, prefix-probability, shrinkage-cost, and cutoff controls on the same offered-action rules. |
| Batch-first replay | Probe every prompt with four answers; keep mixed groups eligible; allocate extras up to 12 answers. | Uncertainty, no-cost ablation, round-robin, random, and cached fixed-8 reference. Answers 12–15 are hidden prediction targets. |
| Online training | Each arm generates answers from its own changing policy and performs GRPO updates. | Actual fixed-8 versus the selected adaptive trainer under the same data/scorer/compute contract. |

Use controls in the same environment. A change from first-mix to batch-first also changes eligible actions and stopping rules, so its isolated effect needs matched controls.

**Output:** a written experiment design, named comparison arms, fixed data/seeds, and a decision criterion. If any of these is unspecified, finish the design before spending on collection.

## 2. Identify the input data

The source clone contains code, manifests and selected evidence. Complete raw caches and model checkpoints are separate experiment artifacts; record their storage locations and hashes with each run.

| Input | Used for | Required contents / availability |
| --- | --- | --- |
| `calibration_study.json` | Existing development manifest | Tracked; 60 Algebra prompts, generation settings and prior development gates. |
| `rollouts.jsonl` | Replay plus full answer review | External run artifact; 16 indexed answers per prompt, token counts, rewards, status/truncation, raw text and token IDs. |
| `metadata.jsonl` | CPU scheduling/prediction replay | Derived external artifact; same 960 indexed token/reward/status records. It cannot support a full-text answer audit. |
| `audit-export.json` plus targeted review | Existing partial-label sensitivities | Tracked judgments must match the raw-cache digest. A validated export is needed only when using derived metadata instead of the original response file. |
| `research/evidence/` | Inspect previously saved findings | Tracked summaries, targeted texts and compressed traces; not a replacement for the complete input cache. |

Historical cache `replay.VgSpgmeu` and November 19 cache `replay.colab-20261119T172930Z` are separate datasets. Record which one is used. The latter's original raw SHA-256 is `bcf1b38b760950f137d137349bbf679b87269a2266859a7244526e78677191e4`; derived metadata has its own digest.

Before replay, verify the manifest and input file with the existing loader. From the repository root, set the path to an available raw or metadata file:

```bash
rollouts_path="artifacts/replay.colab-20261119T172930Z/metadata.jsonl"
python3 -B - "$rollouts_path" <<'CHECK'
import sys
from pathlib import Path
from replay_strategies import load_rows
from replay_feasibility import load_plan
plan = load_plan(Path('calibration_study.json'))
cache, rows, coverage, digest = load_rows(
    Path(sys.argv[1]), plan['calibration'], plan['max_new_tokens'])
print('Prompts:', len(cache), 'Answers:', sum(map(len, rows.values())))
print('Input SHA-256:', digest)
CHECK
```

`research/run_batch_screen.py` accepts `rollouts.jsonl` plus `config.json` directly. Its fallback accepts `metadata.jsonl` plus `audit-export.json`. Both paths reject a review from another cache; do not transfer answer-specific corrections between the two response files.

The loader rejects missing/duplicate indices, unexpected prompt IDs, invalid token lengths and inconsistent reward/status fields. Also record the model, scorer, source hashes, generation settings and original raw-cache provenance. Check every fitting/evaluation manifest for shared IDs and normalized problem text.

**Output:** a validated input path and provenance record. If the cache is absent, obtain the existing artifact or explicitly design a new collection. Running a report command does not recreate missing data.

## 3. Implement and verify the mechanism

Put the allocation rule in a separate module and reuse the matched evaluator and token accountant. Selection reads observed prefixes only. Fit probabilities/costs on fitting prompts; keep future rewards, lengths, diagnostic targets and audit corrections out of dispatch features.

Run the pinned suite:

```bash
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  python -B -m unittest discover -s tests -v
```

Check the failure modes that can invalidate a comparison: hidden-future leakage, fitting/evaluation overlap, changed baseline behavior, incorrect reservation/debit, and inconsistent controls. The existing batch objective also has an independent exact Beta-binomial calculation test. Log skipped tests separately from passed tests.

The synthetic replay smoke checks mechanical behavior without GPU/data collection:

```bash
python3 -B research/synthetic_replay_smoke.py
```

**Output:** source revision, passing relevant checks, and one trace explaining why the candidate chooses a different action. Synthetic behavior validates code; empirical benefit is assessed in the next step.

## 4. Run development replay and make a decision

Choose one command matching the experiment. Set `rollouts_path` as above and use a new output directory for every run. Both primary commands below use the calibration-only manifest and CPU replay.

**Existing first-mix comparisons:**

```bash
python3 -B analyze_replay_strategies.py \
  --rollouts "$rollouts_path" \
  --output-dir artifacts/replay-strategies.DEV-003-first-mix-001
```

**Batch-first comparisons:**

```bash
python3 -B batch_allocation_replay.py \
  --rollouts "$rollouts_path" \
  --output-dir artifacts/batch-DEV-003-001
```

These commands execute the currently implemented rules. A new strategy must first be integrated into the matching evaluator and its arm list. Directory names alone do not create a new method.

Each command writes `report.json` (configuration, fits and traces), `comparison.csv` (per-fold/order/arm rows), and `summary.md` (readable results). Inspect the summary first, compare its rows with the CSV, and use JSON traces to explain changed decisions.

| Check | What to report and how to interpret it |
| --- | --- |
| Decisions | Same-state changes: compare candidate and baseline on the same offered actions. Whole-trajectory differences answer a separate question. |
| Collection quality | `1000 * mixed_groups / generated_tokens`; includes discarded tokens. A mixed group has both binary rewards. Its negatives may still be extraction failures. |
| Prediction | Brier is mean `(predicted_probability - reward)^2`, averaged equally by prompt; lower is better. Legacy candidates predict next-chunk mix, whereas the batch screen predicts hidden answer rewards. Their Brier scores have different targets. |
| Cost | Actual generated tokens, unused ceiling, reservations, generation time and any estimator/recheck overhead. Equal token ceilings can still produce unequal actual spend. |
| Robustness | All declared token checkpoints; comparison against both matched controls; scorer sensitivity and prompt coverage. |
| Dependence | Five order seeds reuse the same prompts. Keep whole prompts together in folds and uncertainty analyses. These are not five independent training runs. |

Audit credited and zero-reward answers. Separate actual wrong answers, unfinished answers, missed correct answers and wrong-task extractions. Version any scorer revision, preserve original labels, and replay all comparable arms under the same revision. Keep targeted preliminary corrections as labeled sensitivities until the scoring contract and judgments are team-checked.

| Finding | Next action |
| --- | --- |
| Accounting, data or scoring invalidates the comparison | Fix/version it and rerun affected arms. |
| Candidate makes no different decisions | Inspect support/fallback and score margins; revise the mechanism or stop it. |
| Decisions change but the declared metric does not improve | Revise or stop; retain the negative result. |
| Gain depends on one checkpoint, label scenario or unequal spend | Keep it exploratory and resolve that specific dependency before promotion. |
| Candidate clears the predeclared useful-effect and accounting criteria | Freeze it for a bounded online comparison. |

**Output:** results for every arm/checkpoint and an explicit advance/revise/stop/inconclusive decision. DEV-001 tied pooled for the added rules; DEV-002 changed allocation but has weak, checkpoint-sensitive prediction results. Neither currently establishes a training improvement.

## 5. Test actual GRPO learning

This integration is still required. `pilot_fixed8.py` already trains fixed groups of eight and evaluates before/after in memory. There is no adaptive-versus-fixed-8 online runner, saved-checkpoint comparison workflow or informative non-ceiling evaluation implemented for the selected adaptive method.

| Implementation task | Acceptance evidence |
| --- | --- |
| Generate variable-size groups and connect the allocator | Each selected chunk is generated by the current arm's policy; provenance and actual tokens are logged. |
| Compute advantages within each group's own size | Uniform rewards yield zero reward advantage; identical eight-answer inputs reproduce fixed-8 behavior. |
| Fix the loss weighting | State whether prompts or completions receive equal weight. Update `update_policy`'s fixed `len(groups) * 8` denominator consistently; verify parity on fixed-size data. |
| Save model/optimizer state and evaluate checkpoints | Restore a saved checkpoint and repeat the same evaluation without training again. Distinguish metric snapshots from model checkpoints. |
| Run matched baseline/candidate pilots | Same initialization, population, scorer, optimizer contract, evaluation and declared compute checkpoints; each policy collects its own subsequent responses. |

Choose development evaluation prompts where the baseline is below ceiling. Record accuracy at fixed cumulative training-token checkpoints, plus generated/optimized tokens, update count, generation/update wall time and memory. Charge discarded generation and additional predictor/recheck work. Pair training seeds and use multiple training runs when feasible.

**Output:** real held-out/development accuracy versus compute for the trained policies. Cached `fixed8_reference`, cutoff-8 replay and lower Brier remain supporting diagnostics; actual optimizer updates and accuracy measurements answer the learning question.

## 6. Confirm, record and share

Freeze one method, scorer, confirmation manifest, seeds and compute checkpoints before opening independent confirmation data. If results drive another revision, log that revision and reserve new confirmation data. Preserve the original reserved replay split until its protocol is explicitly selected.

For every attempt, append results and a next decision to its experiment file, update the [registry](EXPERIMENT_REGISTRY.md), and link the detailed evidence. Save code/scorer/input hashes, all planned checkpoints and raw-artifact locations. Keep historical results intact. Obtain team review.

Commit reviewed code, experiment design and durable summaries on the experiment branch. Publish that branch when ready and use pull-request review to update `main`. Use the local Git commands below when the intended changes are ready. This publishes the experiment branch in the shared repository; merging it into `main` is a separate step.

```bash
git status --short --branch
git diff
# Stage the particular code / new documentation files reviewed for this commit.
git add research/workflow.md
git commit -m "Add a concrete experiment workflow guide"
git push -u origin HEAD
```

## Shared progress reporting

Update [EXPERIMENT_REGISTRY.md](EXPERIMENT_REGISTRY.md) after each substantive experiment. Record the experimental stage rather than a general label such as “done.” Use `designed`, `implemented`, `screened`, `online-tested`, `confirmed`, or `stopped`; record independent review separately.

A status entry must identify the question, method, matched controls, data/runtime, observed result, limitations, evidence and next decision. A completed implementation and a measured improvement are separate outcomes. Authors/contributors may be attributed by name; explanations should describe the project and evidence rather than a contributor’s personal workspace or chat history.

**Example — DEV-002 (recorded result)**

| Field | Project record |
| --- | --- |
| Stage | Development replay screen completed; online training not started. |
| Method and controls | Batch-first Beta-Bernoulli uncertainty allocation; round-robin, random, no-cost ablation and cached fixed-8 reference. |
| Data and execution | Existing 60-prompt, 960-answer Qwen2.5-Math-1.5B cache collected on Colab L4; primary CPU replay reproduced in that runtime. |
| Observation | Final hidden-target Brier: 0.214466 for uncertainty versus 0.215503 for round-robin. The method is worse at the 50% token checkpoint; 20/25 paired rows meet the recorded budget-comparability rule. |
| Evidence limit | Prediction diagnostics on reused development data. No demonstrated GRPO accuracy improvement or system speedup. |
| Review and next decision | Team adjudication of scoring remains pending. Evaluate the training-value hypothesis before a larger online study. |
| Evidence | [Protocol and results](batch-allocation-results.md); raw-cache/source hashes and traces are linked there. |

A proposal belongs in its design section; an executed result belongs in its results section. Record failed and tied outcomes with the same fields. Keep temporary machine setup, authentication problems and conversation history out of research conclusions.

## Experiment record template

Copy into `research/experiments/DEV-003-<name>.md` and fill the design first.

```markdown
# DEV-003: <one concrete hypothesis>
Date / owner / predecessor:
Stage: designed / implemented / screened / online-tested / confirmed / stopped

## Design
Failure being addressed and proposed mechanism:
Changed component and comparison environment:
Baseline / candidate / matched controls:
Primary metric, compute checkpoints and advancement/stop criterion:
Token/wall-time ceilings and overhead accounting:
Model / scorer / generation settings:
Fitting / development / confirmation manifests and seed roles:

## Verification and execution
Source commit + local patch, source/scorer/input hashes:
Exact command and new output directory:
Tests passed / skipped; leakage and baseline-parity checks:
Hardware, raw-artifact locations, actual generated/optimized tokens and time:

## Results and decision
Every arm and declared checkpoint:
Same-state changes, budget comparability, scoring sensitivity:
Training accuracy if optimizer updates were run:
Supported conclusion and unresolved limitations:
Advance / revise / stop / inconclusive; concrete next action:
Registry/evidence links; local commit / remote branch / PR status:
```
