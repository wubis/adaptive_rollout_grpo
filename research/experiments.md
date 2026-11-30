# Rollout-allocation experiments

Updated November 29, 2026. This is the shared protocol, status and result record for the added methods. [workflow.md](workflow.md) covers reproduction and [new-allocation-methods.md](new-allocation-methods.md) covers research directions. [results.json](results.json) stores earlier compact numerical summaries; [DEV-003 results](dev003_status_contrast_results.json) records the latest screen.

**Conclusion:** the added methods have not established a robust collection-yield, prediction or GRPO learning improvement. Batch uncertainty changes allocation, but its final prediction advantage reverses between two response caches on the same 60 questions.

## Study status

| ID | Execution | Finding / next decision |
| --- | --- | --- |
| HIST-001 | Original pooled versus prompt-specific continuation-cost study completed. | Original report found no changed dispatches or yield gain; its baseline documents are preserved. |
| DEV-001 | Prefix probability and shrinkage cost evaluated with prompt-disjoint development replay. | No established advantage; small differences depend on cache and scoring. |
| AUDIT-001 | Targeted preliminary review of 84 Colab answers and partial-label sensitivities completed. | 17 clear missed answers; two unresolved endpoint cases. Independent team adjudication pending. |
| DEV-002 | Batch uncertainty and matched controls evaluated on both caches. | Allocation changes, but prediction benefits reverse sign. No adaptive training run. |
| DEV-003 | Implemented and screened November 29; stopped. | Status-aware acquisition changes choices but parsed-contrast gain versus pooled reverses (+4.93% / -6.34%). Both caches fail the frozen margin. |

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

For each new experiment, append the hypothesis, changed component, prior-art distinction, matched controls, input/scorer hashes, split/seed roles, compute ceiling, primary endpoint, advancement criterion and exact command before execution. Afterwards append all checkpoints, failures and the next decision. Full traces, generated notebooks/cells and CSV exports belong under ignored `artifacts/`, not in the source tree.

## DEV-003: status-aware predictive contrast

### Pre-execution protocol — November 29, 2026

**Hypothesis.** Treating parseable-incorrect and unparseable outcomes separately changes allocation toward more groups with a credited answer and a parseable incorrect answer per generated token. This targets structured reward/extraction failures, rather than the continuation-length predictor or DEV-002's probability-estimation uncertainty. Parsed contrast remains a proxy; this study cannot establish downstream learning benefit.

**Candidate.** Fixed Dirichlet `(1, 1/2, 1/2)` over correct/incorrect/unparseable; exact next-four predictive contrast probability divided by cross-fitted pooled token cost. No tuning or additional variants after reading results.

**Matched arms.** `status_aware`, `binary_posterior` (collapse incorrect/unparseable; exact Beta(1,1)), historical `pooled_cost`, `defer_unparseable` (binary-posterior score but defer continuations with an observed unparseable output), and cutoff 4/8/12/16. Select the best cutoff using fitting questions' parsed-contrast yield, never evaluation outcomes. All share raw binary first-mix closure, chunks of four, cap 16, width two, cost-fit support six and inherited pooling. Retain rejected/uniform token costs. Cutoff controls retain their stated count eligibility.

**Inputs/splits.** Reuse the two separately hashed 60-question caches above; raw copies live at `artifacts/inputs/{historical-a100,colab-l4}/`. Config SHA-256 for both: `eac084b5e49c56923b47ab1274afbf10a4c34a6796f2334fba27307cb6e5a1b9`. Five whole-question folds, seed 307; fit costs and select controls on the other 48 questions. Orders 53/59/61/67/71. Both caches contain the same already-inspected questions, so neither is independent confirmation. Reserved replay and MATH-500 data remain unopened.

**Budget.** CPU-only; zero new model tokens, zero optimizer updates, no Colab provisioning. Per evaluation fold, full ceiling is `floor(32768 * 12/60) = 6553` simulated generated tokens; checkpoints 50/75/100% use ceilings 3276/4915/6553. Window cap is `min(6144, run_ceiling)`; each four-answer action reserves 1536 and debits actual tokens. Report actual spend, stream exhaustion and all checkpoints. Comparable means each arm leaves at most 1535 tokens and the pair differs by at most 768 tokens. Stop the local screen if it exceeds ten minutes.

**Endpoints.** Primary: parsed-contrast groups per 1000 actual tokens. Secondary: raw mixed-group yield, unparseable-only contrasts, initially-all-fail coverage, unique changed same-state decisions, actual-spend gaps and number of comparable pairs. No Brier or held-out learning-accuracy inference.

**Scorer validation alongside allocation.** Validate all raw/cache/config identities and the 84-answer review's answer hashes. Keep recorded rewards/statuses for fitting and dispatch. Only after a trajectory is fixed, evaluate its retained groups under recorded labels, the 17 preliminary clear corrections and the optimistic unresolved-case scenario. Report surviving contrasts, erased mixed groups and review coverage. No review label enters selection, no automated scorer is silently revised, and partial assistant review is not independent adjudication.

**Advance/stop rules.** To justify fresh development collection, require at full budget: at least 10% parsed-contrast yield improvement over both pooled and fitting-selected cutoff in each cache; at least three distinct changed decision signatures in each cache; at least 20/25 budget-comparable pairs against each comparator; no raw mixed-yield loss exceeding 10% against the selected cutoff; and no reversal of the candidate's gain against either comparator in Colab's partial-review scenarios. A pass only advances to fresh measurement, not a learning claim. No change, a sign reversal or a failed margin stops this fixed rule; inadequate budget comparability makes the efficacy result inconclusive. Keep any subsequent mechanism change in a new protocol.

**Commands fixed before execution:**

```bash
python3.13 -B -m unittest discover -s tests -p 'test_status_contrast.py' -v
python3.13 -B research/run_status_contrast.py \
  --input-root artifacts/inputs \
  --protocol research/dev003_status_contrast.json \
  --output-dir artifacts/dev003-status-contrast-v1
```

### Executed results and decision

The commands above ran with Python 3.13 from the repository root. Source/protocol/review hashes were frozen in `artifacts/dev003-status-contrast-v1/protocol.json`; the complete screen took 0.89 seconds, generated zero new model tokens and made zero optimizer updates. It saved 600 evaluation trajectories per cache (8 arms × 5 folds × 5 orders × 3 ceilings), plus separate fitting-only control selection. The compact [result record](dev003_status_contrast_results.json) contains the hashes, gate results, all-arm endpoint values and checkpoint summaries.

Full-ceiling totals below repeat development questions across five order seeds; counts are not independent observations.

| Cache | Arm | Actual replay tokens | Parsed-contrast groups / 1000 tokens | Raw mixed groups / 1000 tokens |
| --- | --- | ---: | ---: | ---: |
| Historical | Pooled | 138164 | 0.398078 | 0.644162 |
| Historical | Binary posterior | 138622 | 0.403976 | 0.620392 |
| Historical | Status-aware | 138858 | 0.417693 | 0.590531 |
| Historical | Fitting-selected cutoff | 138389 | 0.404656 | 0.621437 |
| Colab | Pooled | 140060 | 0.499786 | 0.771098 |
| Colab | Binary posterior | 140060 | 0.499786 | 0.771098 |
| Colab | Status-aware | 138866 | 0.468077 | 0.698515 |
| Colab | Fitting-selected cutoff | 139197 | 0.466964 | 0.718406 |

The deferral rule equals binary-posterior/fresh-only behavior in both caches. Endpoint values for cutoff 4/8/12/16 remain in the compact record. Fitting selected cutoffs `[8,8,4,4,8]` for historical folds and `[4,8,8,8,4]` for Colab; these differ despite the same question manifests.

| Cache | Token ceiling | Status-aware parsed yield | Pooled parsed yield | Selected-control parsed yield | Gain vs pooled |
| --- | --- | ---: | ---: | ---: | ---: |
| Historical | 50% | 0.372471 | 0.347403 | 0.370233 | +7.22% |
| Historical | 75% | 0.405869 | 0.396906 | 0.390723 | +2.26% |
| Historical | 100% | 0.417693 | 0.398078 | 0.404656 | +4.93% |
| Colab | 50% | 0.521775 | 0.539224 | 0.505861 | -3.24% |
| Colab | 75% | 0.434769 | 0.486855 | 0.419004 | -10.70% |
| Colab | 100% | 0.468077 | 0.499786 | 0.466964 | -6.34% |

**Gate: stop the fixed rule on both caches.** There are 34/12 distinct changed decision signatures against pooled on historical/Colab data. Comparable endpoint pairs are 24/25 against pooled and 25/25 against selected cutoffs in each cache. The required +10% margin fails against both comparators in both caches. The gain relative to selected controls is only +3.22% historical and +0.24% Colab; the apparently positive latter comparison does not override the stronger pooled result.

**Mechanism diagnosis.** On historical data, pooled spends 14593 tokens on 17 all-correct continuation actions. Status-aware instead spends 13114 on 11 all-fail continuation actions and retains four initially all-fail group-occurrences. On Colab data, pooled probes 136 fresh questions across repeated orders and takes no continuation; status-aware probes 120, spends 15250 tokens on 13 all-fail continuation actions, and retains three initially all-fail group-occurrences. Recovering some late successes displaces other fresh probes. The tradeoff does not consistently improve even the stated proxy, and none of these numbers establishes a learning effect.

**Scorer validation.** The loader validated both 960-row raw files; the 84 Colab review entries passed cache/answer identity checks. On the fixed endpoint trajectories, applying only the 17 clear preliminary corrections changes retained mixed group-occurrences from 108 to 91 for pooled and 97 to 82 for status-aware. Treating the two unresolved cases as correct changes them to 85 and 77. Parsed-contrast counts stay 70 and 65 respectively, so Colab's primary ranking remains unfavorable. These counts reuse questions/orders. Review covers 44/108 pooled and 38/97 status-aware retained group-occurrences completely; remaining labels are unadjudicated. This is a targeted partial-label sensitivity, not a validated new scorer or an error-prevalence estimate.

**Validation performed.** All nine new tests passed, including independent exhaustive Polya-urn probability checks, exact Beta collapse, guarded metadata access, token reservations and review isolation. The entire suite ran 78 tests: 62 passed, 16 were skipped because the pinned Math-Verify dependency is unavailable in this shell. This is not a new full pinned-dependency pass. Independent post-run checks reconciled every trajectory's action/group token totals, verified reservations and fold separation, and confirmed unchanged raw hashes. `git diff --check` passed. No source in the historical fixed-8 trainer, existing scorers or baseline replay was edited.

Before publication, the runner's source-HEAD provenance was made dynamic. A verification repeat preserved every fitting manifest, comparison, metric, gate and action-trace byte; it is a reproduction check, not another empirical experiment. The compact record retains both source identities. The Colab packaging tests also pass, including distinct archive names for distinct run identifiers.

**Publication review, November 29.** Reproduced DEV-003 on the same two hash-validated caches: all compact endpoint metrics, gates and complete action traces matched exactly, including +4.93% / -6.34% versus pooled. With Math-Verify 0.9.0 and ANTLR 4.13.2 installed in an isolated Python 3.13 environment, the current 109-test suite passed with zero skips. The synthetic replay smoke also passed; it is a mechanics check, not model evidence. The negative decision and frozen thresholds remain unchanged.
