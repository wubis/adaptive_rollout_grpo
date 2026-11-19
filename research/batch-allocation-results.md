# Batch-first uncertainty allocation: implementation and first screen

Date: 2026-11-19. Branch: `emily/continuation-strategy-experiments`.

**Outcome:** implemented and tested locally and in the existing Colab runtime. The allocator changes decisions, but prediction gains are small and depend on the token checkpoint. This is not evidence of improved GRPO training or superiority over the original pooled/token-cost schedulers.

**Cross-cache follow-up:** The same allocator on the historical A100 response cache has final Brier 0.212891 versus round-robin 0.211444, reversing the sign of the Colab-cache advantage. Both caches use the same 60 questions. See [cross-cache replay results](cross-cache-replay-results.md) for all checkpoints, input identities and problem-level diagnosis.

## What was implemented

- [`methods/batch_uncertainty.py`](../methods/batch_uncertainty.py): immutable observed state, fixed Beta(1,1) posterior, expected posterior-variance reduction, and allocation rules.
- [`batch_allocation_replay.py`](../batch_allocation_replay.py): a batch-first environment with hidden future chunks, token reservations/debits, matched controls, fixed token checkpoints and prediction diagnostics.
- [`tests/test_batch_allocation.py`](../tests/test_batch_allocation.py): ten tests covering the mathematical objective, hidden-future isolation, fitting separation, shared initial probes, reproducibility and accounting.
- [`run_batch_screen.py`](run_batch_screen.py): recorded-label evaluation and two explicitly labeled partial-audit sensitivities, with original-cache provenance and review hashes.
- [`scripts/build_batch_screen_notebook.py`](../scripts/build_batch_screen_notebook.py): code-only notebook/cell packaging for a runtime that already has the raw cache.

The original `replay_feasibility.py`, pooled and token-cost algorithms are unchanged by this implementation. This is a separate environment and method module. It does not port full XRPO or claim to derive GRPO gradient variance; see [the research design](new-allocation-methods.md).

## Frozen first-screen protocol

Reuse the existing Qwen2.5-Math-1.5B, 60-prompt, 960-answer cache. The original run generated **254,673 tokens**. No new model answers or optimizer updates were produced for this screen.

| Setting | Value and reason |
| --- | --- |
| Initial probe | Four independent responses to every prompt in a selected evaluation batch. |
| Allocation target | Expected reduction in posterior uncertainty about a prompt's binary reward probability, divided by pooled expected chunk tokens. |
| Eligible groups | All groups, including already-mixed ones. Groups do not close at first mix. |
| Chunk size | Four additional independent answers to the same prompt, not suffix extension. |
| Allocation indices | 0–11; maximum 12 answers per prompt. |
| Diagnostic target indices | 12–15, hidden from every allocation rule and from cost fitting. |
| Prior | Fixed Beta(1,1), without parameter search. |
| Fit/evaluation split | Five prompt-disjoint folds; 48 fitting prompts and 12 evaluation prompts each; fold seed 307. |
| Cost fitting | Mean next-chunk token cost by start index 4 or 8 across all fitting prompts, including mixed groups. No evaluation costs or labels enter the fit. This is a stage-pooled estimator for the new environment, not the legacy uniform-only estimator. |
| Hard budget | `evaluation_prompt_count * 8 * 384` = **36,864 tokens per fold/order**. Selected before reading evaluation outcomes or lengths. |
| Reservation | Require 1,536 available tokens before dispatching any chunk; debit actual generated tokens. Entire initial probe must fit at worst-case cost before any reveal. |
| Optional dispatch | One chunk at a time, with feedback after each chunk. |
| Order seeds | 53, 59, 61, 67, 71; sensitivity repetitions on the same prompts, not independent replications. |
| Token checkpoints | 50%, 75%, 100% of the predeclared hard budget; use the last completed state at or below each threshold. |

Two deliberate differences from the initial proposal: hold out four answers by reducing the first screen's allocation cap from 16 to 12, and evaluate one whole batch without the legacy 6,144-token window or fresh-prompt offer stream. The larger budget guarantees the common initial probes and allows a complete cached fixed-8 reference. These settings are shared across the new comparison arms; they make old mixed-group yield numbers unsuitable as matched baselines.

The posterior has `a=successes+1`, `b=failures+1`, `s=a+b`. Its variance is `ab/[s²(s+1)]`; the expected reduction after four observations is that variance times `4/(s+4)`. A test checks the expression against an independent exact Beta-binomial enumeration. This estimates uncertainty about reward probability, not mathematical truth or policy-gradient quality.

## Arms

| Arm | Extra-chunk choice |
| --- | --- |
| `uncertainty` | Largest expected posterior-variance reduction per stage-pooled expected token. |
| `uncertainty_no_cost` | Same utility without cost division; an ablation. |
| `round_robin` | Fewest observed answers first, with ties resolved by prompt order. |
| `random` | Seeded random eligible prompt. |
| `fixed8_reference` | Round-robin until every group has eight answers, then stop. Cached generation reference only, not actual fixed-8 GRPO training. |

Every arm pays for the same initial probes. Hidden target answers are scored only after replay; no target reward is available to dispatch. The existing-cache target is a development diagnostic, not the project's reserved held-out split.

## Recorded-label results

Brier is the squared error of the posterior mean against each hidden binary reward, averaged equally by prompt. Lower is better. It measures prediction of the current verifier's rewards, which include known errors.

| Arm | Simulated token debit across repeated orders | Final hidden-target Brier | Median paired Brier gain over round-robin | Budget-comparable pairs |
| --- | ---: | ---: | ---: | ---: |
| Uncertainty | 898,971 | 0.214466 | +0.000544 | 20/25 |
| Uncertainty without cost | 898,971 | 0.214466 | +0.000544 | 20/25 |
| Round-robin | 895,583 | 0.215503 | 0 | 25/25 |
| Random | 898,614 | 0.215675 | 0 | 22/25 |
| Cached fixed-8 reference | 631,945 | 0.219333 | -0.005204 | 0/25 |

These token totals are repeated replay accounting, **not additional GPU generation**. Comparability requires both unused budgets below one reserved chunk and an actual-spend gap of at most 768 tokens. The uncertainty arm spends about 0.38% more than round-robin in aggregate. The cached fixed-8 reference spends substantially less, so its final Brier cannot support an equal-compute superiority claim.

All 25 uncertainty trajectories differ from round-robin. On the candidate's own observed states, **359 of 560 extra dispatches** select a different prompt than round-robin would select. **475 of 560** extra chunks go to already-mixed groups. These are repeated-order counts. They establish a changed mechanism, not learning value. Against round-robin, final Brier is lower in 16 rows, higher in six, and tied in three; the rows are dependent. Mean paired gain among the 20 budget-comparable rows is only **0.000422**.

The cost-normalized and no-cost variants have identical complete action traces in this screen. Thus this experiment does not establish a benefit from token-cost normalization; the observed change comes from the uncertainty allocation rule and changed environment.

### All predeclared checkpoints

| Budget ceiling | Uncertainty Brier | Round-robin Brier | Random Brier |
| --- | ---: | ---: | ---: |
| 50% | 0.226689 | **0.221548** | 0.222595 |
| 75% | **0.217027** | 0.218000 | 0.220877 |
| 100% | **0.214466** | 0.215503 | 0.215675 |

Actual spend at a checkpoint can differ because only complete chunks are counted. These are ceiling-matched curves, not an assertion of exact equal realized tokens. The worse early result prevents a broad compute-efficiency claim from the final checkpoint alone.

## Partial-audit sensitivities

Apply the previously documented 17 clear preliminarily reviewed corrections, then separately assume the two unresolved cases are correct. Refit/replay all arms with identical parameters, folds, order seeds and budget rules. These are partial-label scenarios, not a new automated scorer or a clean-cache result. Only the recorded-label scenario was reproduced in Colab; both sensitivities ran locally.

| Scenario | Final uncertainty Brier | Final round-robin Brier | Final random Brier |
| --- | ---: | ---: | ---: |
| Recorded labels | 0.214466 | 0.215503 | 0.215675 |
| 17 clear corrections | 0.214301 | 0.214737 | 0.214427 |
| 17 corrections + 2 unresolved assumed correct | 0.213964 | 0.214907 | 0.214597 |

After the 17 clear corrections, the final uncertainty advantage over random is only about **0.000127** Brier. At the 75% checkpoint, uncertainty becomes **worse** than round-robin: **0.217708 versus 0.216973**. All scenarios remain worse than round-robin at the 50% checkpoint. The endpoint and budget sensitivity reinforce that these are weak, exploratory findings.

## Verification and reproducibility

The local full suite passed **60 tests**, including ten new allocator tests. In the existing Colab notebook, the ten new tests passed and the primary run reproduced all 125 arm runs (5 folds × 5 orders × 5 arms). An assertion checked identical primary configuration, summaries, comparison rows and per-chunk action traces against the local run.

- Original cache SHA-256: `bcf1b38b760950f137d137349bbf679b87269a2266859a7244526e78677191e4`.
- Behavioral reproduction SHA-256: `b35c16ddc17809f8a002ec955ca3f2866d011caae6535b57e0bfd1e30fd2a10b`.
- [Colab result, cell 9](https://colab.research.google.com/drive/1WZl4MoVcQx3MQDIrAcPXuMpYHUpBSSWN#scrollTo=_-R3gYatWBcB): displays `BATCH_REPRODUCTION_OK`.
- [Scenario summaries, comparison rows and provenance](evidence/2026-11-19-batch-allocation-scenarios.json).
- Full gzip-compressed JSON traces: [recorded labels](evidence/2026-11-19-batch-recorded.json.gz), [clear corrections](evidence/2026-11-19-batch-clear_corrections_only.json.gz), [unresolved-correct sensitivity](evidence/2026-11-19-batch-unresolved_assumed_correct.json.gz).
- [Colab verification record](evidence/2026-11-19-batch-colab-verification.json) and [code-only reproduction cell](evidence/2026-11-19-batch-code-only-cell.py).

CPU reproduction using the original `rollouts.jsonl` plus `config.json`, or validated derived metadata plus its audit export:

```bash
python3 -B research/run_batch_screen.py \
  --run-dir artifacts/replay.colab-20261119T172930Z \
  --output-dir artifacts/batch-uncertainty-NEW
```

Primary screen from either the full original response file or validated derived metadata:

```bash
python3 -B batch_allocation_replay.py \
  --rollouts artifacts/replay.colab-20261119T172930Z/metadata.jsonl \
  --output-dir artifacts/batch-primary-NEW
```

Raw response caches are external artifacts and are not included in a source clone. The code-only reproduction notebook reads an explicitly configured existing cache path, verifies its digest, and runs its source snapshot in a separate directory. See [cross-cache reproduction](cross-cache-replay-results.md) for the two validated inputs and latest results.

## Interpretation and next experiment

The first prototype addresses the old problem of unchanged scheduling: allocation now responds to observed outcomes. However, its prediction objective has not demonstrated a robust advantage across budget checkpoints, and uncertainty reduction is not a validated surrogate for GRPO learning. Do not report this as a successful RL algorithm or compare its proxy gain with the legacy first-mix yield as if the objectives were identical.

Keep this as a working method and matched-control harness. Before a larger GPU study, test whether the allocation objective predicts useful updates on a non-ceiling development task. A small online comparison would need variable-size GRPO groups, an explicit prompt/completion loss-weighting convention, one frozen scorer across arms, matched cumulative-token accounting and held-out accuracy. Static versus dynamic capability weighting is a separate candidate/ablation; it has not been implemented here. Neither CoBA-RL nor ARRoL was ported in this iteration.
