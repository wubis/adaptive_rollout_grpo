# DEV-008: scoring audit and a longer fixed-eight reference

## Decision and scope

DEV-007 established a working shared learner, not an adaptive allocation improvement. Its fixed-4/8/16 endpoints were 34/34/35 of 64; both alternatives failed the frozen accuracy/token gates. Preserve those results and the default scorer. The next question is whether reliable rewards and a longer common learning trajectory provide a usable starting point for testing marginal learning value.

[dev008_readiness.json](dev008_readiness.json) freezes the diagnostic selection rule and warm-up design. The checkpointing runner is now implemented and CPU-tested. A staged, non-independent preliminary review found missed correct answers, so scoring readiness remains unresolved and no GPU learning has run. The later adaptive comparison is a proposal requiring its own protocol.

## A. Gold-blind diagnostic review of DEV-007

Use only the pinned DEV-007 v2 archive: its initial and three terminal evaluations contain 256 views on 64 development questions. Select all recorded unparseable views, all four views of any question with a reward disagreement between checkpoints, and all four views of sixteen uniformly sampled questions (seed 8813). Deduplicate exact same-question completion/truncation views, retaining every source mapping privately. Shuffle opaque cases with seed 8821. No answer text is used to tune this rule. The targeted and random strata overlap; their union is not a population error-rate estimate.

Review stage 1 exposes the problem, completion and truncation flag only. It hides gold, per-view scorer labels, checkpoint identity, prompt IDs and selection reasons. The reviewer extracts a complete original-task answer or explicitly records unfinished/no/ambiguous answer, without completing missing arithmetic. Lock every extraction judgment before exposing references. Stage 2 shows gold and the locked extraction, but continues to hide recorded scores. Lock correctness judgments and bind them to the extraction lock before computing a diagnostic report. Ambiguous references or extraction remain unresolved; parser failure cannot automatically become an incorrect human judgment.

Templates are blank. The exporter never generates annotations or certifies reviewer independence. Readiness requires explicit independent-human and blinding attestations for both stages; these are declarations recorded by the software. No messages or packets are sent to another person automatically. All response text, reviewer information, reference keys, locks and detailed reports stay under ignored `artifacts/`.

Require at least sixteen questions, thirty-two clear unique views and 90% clear coverage, with every view of a fixed-4/8 or fixed-16/8 reward-disagreement question resolved. Any clear false credit or missed correct answer holds readiness for a separately specified scorer correction/validation. Insufficient coverage or unresolved critical views is inconclusive; non-independent annotations are preliminary only. A clean, independently attested diagnostic permits review of the next protocol, not scorer adoption, historical relabeling or allocator promotion. No known DEV-007 count is overwritten.

The export/report budget is 600 CPU seconds, zero new model tokens and no GPU allocation. Input/archive/config/scorer hashes are checked, outputs are create-only and restricted to `artifacts/`. Gold release and reporting must reject missing or edited prior locks.

## B. Frozen twenty-update fixed-eight warm-up design

Use the same FP32 LoRA profile as DEV-007: pinned Qwen2.5-Math-1.5B revision, rank 8/alpha 16 q/v adapters, zero dropout, AdamW 1e-4, zero weight decay/KL and unchanged standardized GRPO loss. Each update has two questions with eight responses each. Generate in microbatches of four; greedy evaluation uses batches of four with masked left padding. Seeds are 83 for initialization and 3109 for sampling.

Select forty fresh training questions (Levels 3/4/5: 10/15/15) and sixty-four fresh development evaluation questions (16/24/24), using seed 5713. Exclude all previous assigned IDs/text, including both DEV-007 manifests. Freeze IDs, text/gold hashes and config/source identities before generation. Do not inspect or use reserved final data, replace baseline-ceiling questions, or reuse these questions as later independent confirmation.

Record the learning curve at steps 0, 10 and 20; step 20 is the sole primary endpoint. Persist adapter, optimizer and RNG checkpoints at those steps. The maximum generation is **196,608 tokens**: 122,880 worst-case training plus 73,728 evaluation. This is a separately proposed warm-up budget, larger than DEV-007's envelope; none is consumed during preparation. The supervised worker limit is **3,600 seconds**, including model loading. Actual training/evaluation/input/optimized tokens, time, memory, mixed groups, truncation and extraction coverage are separate metrics. Check live resources and representative throughput before running; an incomplete twenty-step trajectory stays inconclusive rather than receiving more time or a smaller target.

Require all twenty updates, all sixty-four paired evaluations and a nondegenerate initial endpoint. A positive development signal needs at least four extra correct questions at step 20 versus step 0 and one-sided exact paired p<=0.05. Step 10 is descriptive, not an alternate checkpoint to select. Supported failed margins stop this configuration; incomplete or zero/ceiling baselines are inconclusive. A positive signal remains held for independent scoring and seed replication. Twenty updates are a diagnostic horizon, not a guarantee of sufficient training or a published-method reproduction.

## C. Adaptive comparison after readiness

The proposed next contrast is uniform eight versus a controller that allocates (4,12), (8,8) or (12,4) to the same two questions under a common total response allowance. Choose counts from past information before generating either new training group. Keep both questions, retain uniform groups, and preserve equal question weight: average responses within question, then questions within update. Include all discarded probes, estimator passes and actual generation in resource accounting. A shuffled-utility control should distinguish meaningful ordering from merely variable counts.

First specify and validate the learning-signal proxy. Empirical scatter of per-completion gradients in the trainable LoRA coordinates is not automatically variance of the full GRPO gradient estimator: advantages share rewards and divide by their sample standard deviation. Gradient direction, group-size bias and history staleness matter as well as norm. Separate fitting and reference samples are required to test whether the statistic predicts marginal value per token. Do not rename the earlier Bernoulli posterior/Brier objective as gradient utility. The [source review](learning_utility_review.md) documents DUET/VIP and their estimator assumptions; a gradient/cost rule alone is already close prior art.

No adaptive GPU run is specified here. Its exact statistic, history window, cost model, numeric superiority/matched-spend gates, seed count and total budget need a new frozen protocol after the measurement prerequisites are satisfied. This avoids claiming a fully determined experiment while the observable statistic and its overhead remain unvalidated.

## Prepared materials and validation

The frozen selection gives **34 questions, 44 unique views and 136 checkpoint-view mappings**, including sixteen randomly sampled questions and all three primary comparison-disagreement questions. Exact duplicate answers across checkpoints share one judgment. The reviewer bundle contains only the blind JSON/Markdown packet, blank judgment template and instructions; reference keys and checkpoint mappings are separate.

A model-based preliminary review completed both stages: all 44 extraction judgments were locked before gold release; gold verdicts were then locked before recorded scores/checkpoints were revealed. The reviewer knew aggregate DEV-007 results and explicitly declared `non_independent`, with no independent-human attestation. Extraction found 37 complete answers, six unfinished derivations and one ambiguous cut-off answer list. Of 43 clear views, **12 complete correct answers had recorded reward zero**, all labeled unparseable; no clear false credits were found. Every primary-critical view was resolved. The 12 deduplicated cases map to 34 recorded views, not 34 independent errors. These targeted counts are provisional diagnostics, not a population error rate or a corrected learning result. The report decision is **`preliminary_only`**, and DEV-007's original scores and decisions remain unchanged.

Several missed answers are explicit conclusions followed by unfinished verification code or unrelated generated problems; others are complete unboxed conclusions or prose intervals. Truncation and extraction failure therefore cannot be interpreted as mathematical error. This review does not establish that either allocator improves learning. Independent review is still needed, and any scorer correction requires a new version and prompt-disjoint validation; this inspected packet cannot validate a correction developed from it. A separate blank independent-review export excludes these preliminary judgments and gold materials.

The [warm-up manifest](dev008_warmup_manifest.json) fixes forty training and sixty-four evaluation questions after 532 prior-ID exclusions, with disjoint normalized text. Its raw config is local under `artifacts/`; config SHA256 is `419c628d6d0cd3073e2e5f465c57638e4c129df55926165bc061b59d4f311c08`. The frozen design keeps `execution_ready=false`; separate execution plans bind readiness evidence without editing that design. Re-running the preparer reproduces this development selection; it is not a source of new confirmation data.

[warmup_fixed8.py](../warmup_fixed8.py) reuses the existing generator, scorer, advantages and updater. It evaluates and atomically checkpoints trainable weights, AdamW state, Python/Torch/CUDA RNG, logical progress and consumption at steps 0/10/20. Explicit clean pauses at 0/10 can resume; failed or interrupted workers cannot automatically retry, reset a token reservation or rewind elapsed time. Source/config identities, dependency versions and runtime profile are checked. A parent process enforces the cumulative 3,600-second allowance, including reloads; a live ledger ahead of a checkpoint is rejected. Clean continuation currently requires the original plan, the same runtime profile and its original 30-minute resource-evidence window. Long-delay or crash recovery is unsupported.

All **186 tests** pass, including eleven runner/packaging tests in addition to the earlier 175. Two CPU synthetic trajectories use the real loss and AdamW: uninterrupted 20 updates and pause-at-10/reload/continue match bitwise in parameters, optimizer state, RNG and response logs. Tests also cover checkpoint corruption, source/runtime drift, stale resource evidence, spend preservation on failure/timeout, fixed primary-endpoint gates and exact package contents. Public tests synthesize their own inputs and require no private response cache. This establishes CPU continuation parity, not GPU bitwise reproducibility or improved Qwen accuracy.

The explicit source bundle contains seventeen allowlisted files, including the untracked runner, checkpoint helper, tests and pinned LoRA requirements; archived bytes and hashes are verified after packaging. No notebook Run all is needed. Raw responses, reviewer declarations, checkpoints and execution bundles remain ignored local artifacts. No Qwen generation, experimental optimizer updates or GPU allocations were made for DEV-008. A live account/session query succeeded with zero active assignments; it is not a memory/throughput preflight. Readiness preparation correctly reports false because independent scorer checks and a compatible live preflight are absent.

The extracted source bundle passes all 26 included tests in isolation without the original working tree or private cache. Local provenance hashes: source bundle SHA256 `e80e61709646e8321724272afcc6ca06ae36913915044e6085bc7e49771ad5a9`; preliminary diagnostic report SHA256 `1e1983ccf5a42a813cceb9b24e4cf4aa58ad02d65c981d18d1b31d0960a17919`. These identify the inspected artifacts, not an independent audit pass.

The next decision is scorer validation before warm-up: obtain independent staged adjudication, freeze a separate correction/validation protocol if the misses are confirmed, and retain the existing scorer/results until it passes. Then bind live CUDA memory, representative throughput, available allowance and source hashes to a new execution plan. Do not lower the audit threshold, revise inspected answers after gold, or spend the warm-up budget merely to bypass this failure.

Prepare a source package and a readiness plan locally:

```bash
python -B scripts/package_warmup_fixed8.py artifacts/warmup-source-NEW.zip
python -B warmup_fixed8.py prepare \
  --config artifacts/dev008-warmup-config.json --audit artifacts/audit-NEW \
  --output artifacts/warmup-plan-NEW
```

The latter command records unmet gates; it does not start a worker. `--resources` can bind an independently obtained, current preflight report with CUDA availability, matching profile/source hashes, memory bytes, available compute units, observation time and a total-worker-time estimate. A genuinely ready plan can be packaged with `--plan`, installed using `requirements-warmup.txt`, and supervised with `warmup_fixed8.py run --plan ... --output artifacts/warmup-run-NEW`. These commands do not authorize a GPU run while scoring readiness is unresolved.

Reproduce packet preparation with a new output directory:

```bash
python -B research/audit_learning_scores.py prepare \
  --archive artifacts/dev007-final-results.zip --output artifacts/dev008-audit-NEW
```

An independent reviewer copies and completes the extraction template, explicitly locks it, and only then proceeds:

```bash
python -B research/audit_learning_scores.py lock-extraction \
  --output artifacts/dev008-audit-NEW --judgments artifacts/extraction-judgments.json
python -B research/audit_learning_scores.py reveal-gold --output artifacts/dev008-audit-NEW
python -B research/audit_learning_scores.py report \
  --output artifacts/dev008-audit-NEW --judgments artifacts/gold-judgments.json
```

Gold-stage judgments must be completed and locked before the last command. Templates remain draft until a reviewer supplies every required field; automated/non-independent review cannot pass the independent-readiness gate. Do not open sealed keys or prior per-view labels to fill blind judgments. Packet JSON, its human-readable rendering, prior locks and reference bindings are checked again before release/reporting. Raw packets, reviewer declarations and reports stay local.
