# Rollout-allocation experiments

Updated November 19, 2026. This is the shared protocol, status and result record for the added methods. [workflow.md](workflow.md) covers reproduction and [new-allocation-methods.md](new-allocation-methods.md) covers research directions. [results.json](results.json) stores compact numerical summaries and input identities.

**Conclusion:** the added methods have not established a robust collection-yield, prediction or GRPO learning improvement. Batch uncertainty changes allocation, but its final prediction advantage reverses between two response caches on the same 60 questions.

## Study status

| ID | Execution | Finding / next decision |
| --- | --- | --- |
| HIST-001 | Original pooled versus prompt-specific continuation-cost study completed. | Original report found no changed dispatches or yield gain; its baseline documents are preserved. |
| DEV-001 | Prefix probability and shrinkage cost evaluated with prompt-disjoint development replay. | No established advantage; small differences depend on cache and scoring. |
| AUDIT-001 | Targeted preliminary review of 84 Colab answers and partial-label sensitivities completed. | 17 clear missed answers; two unresolved endpoint cases. Independent team adjudication pending. |
| DEV-002 | Batch uncertainty and matched controls evaluated on both caches. | Allocation changes, but prediction benefits reverse sign. No adaptive training run. |
| DEV-003 | Not assigned or run. | Specify one mechanism, controls, metric and advancement criterion. Research and measurement proceed in parallel. |

## Inputs and shared settings

| Input | Historical A100 | Colab L4 |
| --- | --- | --- |
| Run | `replay.VgSpgmeu` | `replay.colab-20261119T172930Z` |
| Questions / available answers | 60 / 960 | 60 / 960 |
| Logged generated tokens | 261,309 | 254,673 |
| Recorded credited answers | 471 | 473 |
| Raw SHA-256 | `a4efe6183b39f5cef45edd3cda39f55b1e3c5d6cbb8776bc9b0bdf5990ee02ea` | `bcf1b38b760950f137d137349bbf679b87269a2266859a7244526e78677191e4` |

Both raw files passed the loader and match their collection hashes. Their configuration JSON is identical: pinned Qwen2.5-Math-1.5B, the same Algebra questions/gold answers, generation settings, prompt-level seeds and 384-token cap. All 960 response texts differ. Hardware differs, but this comparison does not isolate hardware as the cause.

The same previously inspected development questions are reused, so these are not independent final evaluation sets. Historical interrupted-run accounting has a separate conservative charge bound; logged available-response tokens are not the full charged upper bound. Recorded verifier labels, including known errors, are retained unless a scenario explicitly applies partial corrections.

## DEV-001: first-mix rules

The original environment offers fresh questions and uniform-reward continuations in chunks of four, closes groups at first mix and caps at 16 answers. Every generated token is charged, including discarded uniform groups.

Pooled and token-cost arms share state-level mix probabilities; token cost uses four times the question's observed mean answer length. Shrinkage blends prompt-specific and pooled cost equally. Prefix probability conditions on observed truncation: high truncation means at least half the prefix hits the cap. A cell needs six distinct fitting questions, or the plan's larger minimum, and uses `(mix_count + 6 * pooled_probability) / (observations + 6)`. Unsupported cells fall back to pooled estimates; unsupported continuation states stay ineligible.

Five prompt-disjoint folds use seed 307. Fits and cutoff-control selection exclude the evaluation fold. Paired order seeds are 53, 59, 61, 67 and 71. All answers for a question stay together; repeated orders are sensitivities, not independent replications. Cutoff 4/8/12/16 arms are simple controls.

| Arm | Historical groups / 1,000 tokens | Colab groups / 1,000 tokens |
| --- | ---: | ---: |
| `pooled_cost` | 0.6442 | 0.7711 |
| `token_cost` | 0.6442 | 0.7746 |
| `shrinkage_cost` | 0.6442 | 0.7711 |
| `prefix_probability` | 0.6360 | 0.7711 |

Median paired gain over pooled is zero for these arms in both caches. Some realized-spend comparisons fail. The small Colab token-cost difference changes under scoring corrections; it is not an established winner. Same-state choice changes and whole-trajectory divergence are different diagnostics.

## DEV-002: batch-first uncertainty

Probe all evaluation questions with four answers, keep mixed groups eligible, then allocate extras up to 12 answers. Indices 12–15 remain hidden as prediction targets. Rank extras by expected reduction in `Beta(successes+1, failures+1)` posterior variance per pooled next-chunk cost. This estimates uncertainty about recorded reward probability, not GRPO gradient variance or actual learning value.

Use the same five folds/orders. Costs are fitted on other questions, including mixed groups. Every arm pays for common probes, reserves 1,536 tokens per optional chunk and debits actual tokens. Each fold/order has a ceiling of `evaluation_question_count * 8 * 384` tokens. Changed offer/stopping rules mean legacy first-mix yield is not a matched batch baseline.

| Cache | Arm | Final Brier ↓ | Repeated replay tokens |
| --- | --- | ---: | ---: |
| Historical | `uncertainty` | 0.212891 | 898,112 |
| Historical | `round_robin` | 0.211444 | 897,567 |
| Historical | `random` | 0.214327 | 897,977 |
| Colab | `uncertainty` | 0.214466 | 898,971 |
| Colab | `round_robin` | 0.215503 | 895,583 |
| Colab | `random` | 0.215675 | 898,614 |

The no-cost uncertainty ablation produces identical action traces within each cache. Only 20/25 uncertainty pairs meet the descriptive realized-spend comparison rule in each cache. The cached fixed-8 reference spends substantially less and is not an equal-spend training baseline. Repeated replay tokens are simulated accounting, not additional GPU generation.

### All declared token checkpoints

| Cache | Ceiling | Uncertainty Brier | Round-robin Brier | Random Brier |
| --- | ---: | ---: | ---: | ---: |
| Historical | 50% | 0.211200 | 0.212241 | 0.217308 |
| Historical | 75% | 0.214486 | 0.212648 | 0.216639 |
| Historical | 100% | 0.212891 | 0.211444 | 0.214327 |
| Colab | 50% | 0.226689 | 0.221548 | 0.222595 |
| Colab | 75% | 0.217027 | 0.218000 | 0.220877 |
| Colab | 100% | 0.214466 | 0.215503 | 0.215675 |

Brier is equal-question squared prediction error against four hidden recorded rewards. It is not independent correctness adjudication or trained-model accuracy. A common ceiling does not imply equal realized spend.

### Allocation and question-level diagnosis

| Cache | Improved / worsened / tied questions | Same-state extra choices differing from round-robin |
| --- | --- | ---: |
| Historical | 18 / 28 / 14 | 348 / 526 |
| Colab | 19 / 19 / 22 | 359 / 560 |

Question contributions average repeated orders and reconcile with aggregate Brier at every checkpoint. Counts are descriptive, not independent tests.

At order seed 53, historical question `164` has eight initial failures followed by two successes in the next four. Uncertainty stops at eight (posterior mean 0.1); round-robin reaches 12 (mean 0.214286). The hidden four rewards contain two successes: a concrete missed-later-success case.

For Colab question `198`, uncertainty stops at eight (7 successes, mean 0.8); round-robin reaches 12 (9 successes, mean 0.714286). All four hidden rewards are credited, so fewer observations score better on this small target. These post-hoc examples explain mechanisms; they are not prespecified efficacy endpoints or estimates of true success probability.

## AUDIT-001: scoring reliability

The targeted review covers 84 answers in 20 Colab groups. It identifies 17 clear missed correct answers and two policy-sensitive cases: `198`, index 2 (unclosed math delimiter after the correct number), and `332`, index 2 (correct sum followed by an unrequested squaring step). Independent team adjudication remains pending; targeted sampling does not estimate the cache-wide error rate.

[scorer_review.json](scorer_review.json) retains answer hashes, recorded/reviewed rewards, rationales and unresolved cases. Raw answer text remains in the external cache. Runners verify cache and answer hashes before changing labels in memory. Historical responses need their own review; Colab corrections cannot transfer to different response texts.

| Colab label scenario | Changed labels | Uncertainty Brier | Round-robin Brier | Random Brier |
| --- | ---: | ---: | ---: | ---: |
| `recorded` | 0 | 0.214466 | 0.215503 | 0.215675 |
| `clear_corrections_only` | 17 | 0.214301 | 0.214737 | 0.214427 |
| `unresolved_assumed_correct` | 19 | 0.213964 | 0.214907 | 0.214597 |

With clear corrections, uncertainty is worse at the 75% checkpoint (0.217708 versus round-robin 0.216973). These are partial-label sensitivities, not a clean cache or new automated scorer. A single correction in question `537`, index 5, reverses the small first-mix token-cost advantage. Do not tune on inspected cases and call the result independent confirmation.

The Colab continuation-cost oracle gives 0.781822 versus pooled 0.771098 groups per 1,000 tokens, about 1.39% aggregate headroom in that diagnostic. It uses future costs, is not deployable and is not an upper bound on all allocators. Compact oracle summaries are in [results.json](results.json).

## Verification and remaining work

The prior source revision passed 69 tests on Python 3.13 with Math-Verify 0.9.0 / ANTLR 4.13.2 and zero skips. Portable code-only replay reproduced 125 arm runs for each cache; all three Colab label scenarios reproduced saved action/metric signatures. The compact result file records those signatures. After repository curation, all 69 tests passed again with zero skips. Batch label scenarios, first-mix label sensitivities and oracle headroom results were reproduced unchanged.

No new responses, optimizer updates or GPU work were performed for cross-cache analysis. Adaptive variable-size training, explicit loss weighting, checkpoint persistence and a non-ceiling accuracy endpoint remain integration tasks. Keep original reserved final questions unopened until the method and confirmation protocol are frozen.

## Next experiment record

For DEV-003, append the hypothesis, changed component, prior-art distinction, matched controls, input/scorer hashes, split/seed roles, compute ceiling, primary endpoint, advancement criterion and exact command before execution. Afterwards append all checkpoints, failures and the next decision. Full traces, generated notebooks/cells and CSV exports belong under ignored `artifacts/`, not in the source tree.
