# Rollout-allocation experiments

Updated December 9, 2026. This is the shared protocol, status and result record for the added methods. [workflow.md](workflow.md) covers reproduction and [new-allocation-methods.md](new-allocation-methods.md) covers research directions. [results.json](results.json) stores earlier compact numerical summaries; fixed-group controls are DEV-007, the longer fixed-eight discovery is [DEV-011](dev011_memory_repair.md), and its completed seed repetitions are [DEV-012](dev012_seed_replication.md).

**Conclusion:** the added methods have not established a robust collection-yield, prediction or GRPO learning improvement. Batch uncertainty changes allocation, but its final prediction advantage reverses between two response caches on the same 60 questions. The longer fixed-eight discovery run gained six recorded correct answers; both registered new seeds lost one, so its positive recorded signal did not replicate. DEV-015 completed a fresh on-policy comparison of a probe-reusing rule. The mean terminal differences were **+0.00 percentage points against fixed-8** and **+0.00 against randomized depth**. [Matched-budget learning results](dev015_learning_results.md)

## Study status

**DEV-018 completed:** [the progressive allocation comparison](dev018_results.md)
finished all three arms and six paired seeds. No qualifying improvement was
established. The 117,856 generated tokens, nineteen raw archives and 74 milestone
checkpoints were reconciled; the T4 was released. Keep Fixed8 as the reference,
without a claim of population dominance. Reserved final Algebra data were unused.

**DEV-017 continuation:** [reward-only allocators and CPU checks](dev017_allocation_design.md)
are implemented; [literature](dev017_literature_methods.md), [mathematical scope](dev017_mathematical_analysis.md)
and [DEV-016 handoff/comparison protocol](dev017_allocation_readiness.md) are available.
The user subsequently approved [the registered five-arm learning comparison](dev017_training_registration.md),
which completed all 15 trajectories on the qualified one-action arithmetic task.
No non-fixed arm met the registered improvement criterion; [actual learning results](dev017_allocation_results.md)
separate this outcome from CPU correctness and the earlier Algebra studies. The separate untracked local DEV-013
live-allocation proposal is preserved and is not the public DEV-013 predictor study.

| ID | Execution | Finding / next decision |
| --- | --- | --- |
| HIST-001 | Original pooled versus prompt-specific continuation-cost study completed. | Original report found no changed dispatches or yield gain; its baseline documents are preserved. |
| DEV-001 | Prefix probability and shrinkage cost evaluated with prompt-disjoint development replay. | No established advantage; small differences depend on cache and scoring. |
| AUDIT-001 | Targeted preliminary review of 84 Colab answers and partial-label sensitivities completed. | 17 clear missed answers; two unresolved endpoint cases. Independent team adjudication pending. |
| DEV-002 | Batch uncertainty and matched controls evaluated on both caches. | Allocation changes, but prediction benefits reverse sign. No adaptive training run. |
| DEV-003 | Implemented and screened November 29; stopped. | Status-aware acquisition changes choices but parsed-contrast gain versus pooled reverses (+4.93% / -6.34%). Both caches fail the frozen margin. |
| DEV-004 | Twenty fresh questions collected; inconclusive. | Only 3 eligible all-fail questions and 2 spend-comparable questions, below both support floors of 5. No method promotion or training comparison. |
| DEV-005 | Separate scorer candidate tested and rejected for adoption. | v2/v3 each have seven mismatches in 31 clear validation views. Historical/default scorers remain unchanged. |
| DEV-006 | Implemented and executed November 30; stopped. | All primary pairs reach the fixed target, but median token savings versus full-eight filtering are −0.68%/0% on A100/L4 and 0%/0% versus SARA step-two. No GPU training advancement. |
| DEV-007 | Shared learner extended and fixed-4/8/16 controls trained on T4; replacement candidates stopped. | One-seed LoRA pilot scores 34/34/35 of 64, versus 32 initially. Fixed-4/16 spend 7.14%/4.80% more training tokens than fixed-8 and fail the frozen improvement gates. |
| DEV-008 | Staged preliminary scoring review and checkpointing runner completed; no GPU run. | 12 missed correct answers in 43 clear, targeted unique views; non-independent diagnostic only. Independent review/scorer validation precede the frozen 20-update fixed-eight reference. |
| DEV-009 | Three GPU functional/resource screens executed; no main learning. | Update/generation checks passed, but forecast gates failed. Preserve the resource failures and charge 7,440 tokens / 298.95 seconds. |
| DEV-010 | Actual fixed-eight GPU learning attempted; interrupted at update eight. | Seven complete updates, initial recorded score 35/64; CUDA OOM in training log-softmax. No terminal comparison: inconclusive. Local telemetry survives, but the full raw archive/checkpoints were not recovered before the Colab assignment ended. |
| DEV-011 | Memory repair and all twenty fresh fixed-eight GPU updates completed. | Recorded 26→31→32/64 at steps 0/10/20; six wins, zero losses, p=0.015625. Single-run gate passes, but DEV-012 fails replication. At the close of DEV-011, independent scoring and a direct adaptive comparison were pending. 143,702 tokens / 2,693.50 seconds; all 21 recovery snapshots and full raw archive verified locally. |
| DEV-012 | Both twenty-update seed repetitions completed and raw results reconciled. | seed-97 26→25/64; seed-113 26→25/64. Registered both-seeds-pass rule not met; independent human scoring pending. 295,429 tokens / 5227.69 seconds combined. Same inspected split, not fresh-data confirmation; no adaptive promotion. |
| DEV-013 | Signed first-token gradient screen completed. | Rho 0.187, 95% interval −0.139 to 0.463. Worse than random and round-robin on paired gain/token. Stop. |
| DEV-014 | Original-model T4 fixed-8 smoke and all 16 full-gradient measurements completed. | Rho −0.234, 95% interval −0.694 to 0.262. Changed 2/8 decisions, below the required three. Lost to random and round-robin. Stop. |
| DEV-015 | All nine on-policy trajectories reached the registered terminal token window. | Adaptive minus fixed-8 +0.00 pp and minus randomized depth +0.00 pp. Favorable criterion missed. Close the planned exploration. |
| DEV-016 | One-action product-tens positive control qualified. | Repeated expected success improved from 12.72% to 38.58% / 35.72%. Establishes a responsive learner for allocation diagnostics, not Algebra reasoning improvement. |
| DEV-017 | All fifteen matched-token allocation trajectories completed. | Uniform/mixed/random/CoBA minus Fixed8: +1.778/−5.891/+1.173/−5.642 pp; no arm passes its registered criterion. [Results](dev017_allocation_results.md). |
| DEV-018 | All eighteen registered matched-token T4 trajectories completed; raw records verified. | Selective-third minus VIGOR +2.353pp, seed 95% CI −1.209..+5.915, p=0.1875: favorable gate missed. Minus Fixed8 −8.763pp descriptively; secondary test ineligible. [Results](dev018_results.md). |

Unit tests validate implementation mechanics, not strategy efficacy. DEV-001/002/003/006 are offline replay studies, not adaptive GPU training comparisons. DEV-004 collected GPU action outcomes without policy learning. DEV-005 is scorer validation. DEV-007 trained fixed group-size controls only; DEV-010 attempted a longer fixed-eight trajectory but did not finish. DEV-013 provides a frozen-policy research predictor. DEV-015 directly tests the three allocation sizes on fresh development questions. No added method has established a robust learning improvement.

A failed replay margin means failure of that collection/prediction proxy under
its frozen cache protocol. It does not establish failure of on-policy trained-model
accuracy. Resource forecasts and OOM are feasibility/infrastructure outcomes,
not method-efficacy estimates. Faithful GPU training comparisons of the replay
policies remain unexecuted and require an explicit bridge from their original
action space to the common learner. Merely generating a new cache or changing
group sizes is not a substitute for those comparisons.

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

**Validation.** Nine method tests cover exhaustive Polya-urn probabilities, exact Beta collapse, guarded metadata access, token reservations and review isolation. Post-run checks reconciled every trajectory's action/group token totals, reservations and fold separation, and confirmed unchanged raw hashes. Reproduction preserved all compact metrics, gates and complete action traces, including +4.93% / -6.34% versus pooled. The current 122-test suite passes with Math-Verify 0.9.0 / ANTLR 4.13.2 and zero skips. Synthetic replay validates mechanics only. Historical fixed-8 training, scorers and baseline replay are unchanged.

Before publication, the runner's source-HEAD provenance was made dynamic. A verification repeat preserved every fitting manifest, comparison, metric, gate and action-trace byte; it is a reproduction check, not another empirical experiment. The compact record retains both source identities. The Colab packaging tests also pass, including distinct archive names for distinct run identifiers.

## DEV-004: fresh suffix-recovery measurement — inconclusive

**Hypothesis and change.** For initially all-fail probes containing unfinished original-task responses at 384 tokens, completing existing answers recovers correct conclusions more efficiently than generating new short answers. The 384-token caches contain no suffixes, so they cannot answer this question. This changes the generation action, rather than retuning the failed DEV-003 prior. The study is a fixed-policy mechanism/feasibility diagnostic, not a trained adaptive-versus-fixed-8 comparison.

**Frozen protocol.** [dev004_suffix_recovery.json](dev004_suffix_recovery.json) records the settings and directional development gates before generation. The exact split is now fixed in [dev004_suffix_manifest.json](dev004_suffix_manifest.json), with the prepared config SHA256 `99e5f8b00905f278df3719238281971f366e67647e92519e4293808c1cbb435b`. Manifest order (Algebra training row IDs): `29, 1533, 211, 786, 372, 377, 927, 1224, 1617, 1480, 172, 846, 870, 367, 1505, 440, 248, 300, 1631, 145`. Preparation excluded 128 prior assignments and checked normalized-text exclusions. The runtime must reproduce this exact config and ordered split before collection; do not change source/config between preparation and analysis.

| Component | Predeclared setting |
| --- | --- |
| Data | Twenty fresh Algebra training questions, four per Level 1–5, from `EleutherAI/hendrycks_math` revision `33229490b016455e76e3bdf1a14249ce207bf8b6`. Parquet SHA256 `73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f`. |
| Split | Exclude all smoke, pilot, validation, calibration and reserved replay IDs and normalized texts; deduplicate normalized problem text and require parseable reference answers. Ascending source rows, split seed 1709; no fitting split or response-based prompt selection. |
| Policy | Qwen2.5-Math-1.5B revision `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2`, FP32/eager, temperature 1, top-p 1, top-k 0. Eight outputs per prompt; seed 2309 plus manifest position. |
| Physical collection | Eight streams capped at 1024 tokens for each question: at most 160 completions and 163840 generated tokens, including EOS. External 3600-second supervisor includes model loading and kills blocked inference. No optimizer updates. |
| Coupled short view | Decode the exact first 384 token IDs of each full stream, stopping at EOS; EOS exactly at 384 makes the short answer complete. Do not generate an independent short-cap batch or assume its RNG would match. |
| Common probes | First four short views. Eligibility is uniform recorded rewards and at least one truncated probe; the primary population additionally requires all four rewards zero. |
| Extension arm | Truncated probe indices in ascending order. Reserve 640 additional tokens before revealing each long view; debit its actual token length minus the already-paid short prefix. Replace the short view and stop at first mixed group. |
| Restart baseline | Short views at indices 4–7 in ascending order. Reserve 384 before each reveal; debit actual tokens, append the response and stop at first mixed group. |
| Common additional ceiling | 1536 tokens per eligible question in each arm. This can fit fewer extension actions. Report actual consumption and unused allowance separately. |
| Scorer | Unmodified `final-answer-v2` and Math-Verify 0.9.0 at both endpoints, with source identities frozen in config. A complete original-task answer may count even if generation later truncates. No reference-assisted delimiter repair. |

**Endpoints and matched sensitivity.** Primary: initially all-fail questions obtaining at least one correct answer, per 1000 additional actual tokens, on eligible question pairs whose realized extra-token difference is at most 384. Also report all eligible results, common probe costs, whole physical collection cost, per-question spend gaps/actions, short/long correctness and parseability, lost correctness, parsed contrasts and initially-all-correct groups separately. An all-correct group becoming mixed by losing a correct answer is not a recovery. The realized-spend subset is a development sensitivity, not randomized matching or independent efficacy confirmation. No Brier, pause/resume throughput, KV-cache savings or learning-accuracy claim is measured.

**Success and stopping criteria.** Require at least five eligible all-fail questions and at least five spend-comparable eligible all-fail questions. On the comparable subset require at least two more recovered questions and at least 10% relative recovery-per-additional-token gain over restart; if restart recovers zero, require at least two extension recoveries. Also require no greater than 10% recovery-yield loss on the entire eligible all-fail population. Adequate support with failed margins stops this fixed rule. Inadequate support is **inconclusive**, not evidence of no effect: do not add replacement questions or lower thresholds after observing responses. Any identity/accounting/CUDA/scoring failure stops collection; preserve partial outputs and the unknown in-flight reservation (at most 8192 tokens). Automatic resume/overwrite is disabled. The 20-question sample may miss the support floor; it is deliberately a bounded feasibility study.

**Concurrent scorer validation.** `research/audit_suffix_scoring.py` verifies collected scorer/config/raw/analysis identities, samples 12 pairs uniformly from the whole population before targeted sampling (two per stratum), and includes every common prefix and selected action on all eligible all-fail questions plus every reward reversal. Short and long packets are physically separate. Lock short-answer extraction judgments before opening long views/reference keys; report uncertainty and distinguish assistant annotation from independent adjudication. Packet export leaves `judgment_status=pending` and `can_advance=false`. A numeric pass returns `hold_for_scorer_audit`; it cannot promote a method or authorize training. Every gate-critical response must be reviewed before considering a new policy.

**Exact commands fixed before execution:**

```bash
python3.13 -B -m unittest discover -s tests -p 'test_suffix*.py' -v
python3.13 -B scripts/build_suffix_notebook.py artifacts/dev004-suffix-recovery-NEW.ipynb
```

The generated notebook embeds an explicit source list, including new/untracked method and audit modules, and checks every source hash before collection. It installs the existing pinned verifier/Transformers requirements plus PyArrow, records actual runtime package versions, verifies CUDA, downloads the hash-pinned Parquet, and executes the following sequence in a fresh source directory. First confirm live GPU type and account allowance; saved notebook GPU outputs are historical evidence only.

```bash
python3 -B suffix_recovery.py prepare \
  --source artifacts/inputs/algebra-train.parquet \
  --output-dir artifacts/suffix-dev004-RUN_ID
python3 -B suffix_recovery.py collect --output-dir artifacts/suffix-dev004-RUN_ID
python3 -B suffix_recovery.py analyze --output-dir artifacts/suffix-dev004-RUN_ID
python3 -B research/audit_suffix_scoring.py \
  --run-dir artifacts/suffix-dev004-RUN_ID \
  --output-dir artifacts/suffix-dev004-RUN_ID/scorer-audit \
  --seed 907 --per-stratum 2 --random-pairs 12
```

**Implementation validation.** Driver and audit tests cover exact paired prefixes/EOS, prior-data exclusion, history-only selection, reserve-before-reveal accounting, failed-scoring debit, supervisor timeout/archive, all-fail efficacy boundaries, all-correct degradation exclusion, source drift rejection, complete gate-critical audit coverage and separate short/long packets. Packaging checks exercise commands from a different working directory, reject config/protocol/split drift before generation and verify all fifteen embedded source files. The full 122-test suite passes with Math-Verify 0.9.0 / ANTLR 4.13.2 and zero skips. Preparation from the actual package reproduced the frozen config hash and twenty ordered prompt IDs. These checks validate implementation and reproducibility; model outcomes are reported separately below.

### Executed results and decision

The frozen twenty-question study completed on a Tesla T4 with **61,833 generated tokens** across 160 streams, versus the 163,840-token ceiling. The collector took **1,177.91 seconds**, including model loading, versus the 3,600-second ceiling; generation took 1,121.90 seconds. Runtime versions were PyTorch 2.14.1 / CUDA 13.0, Transformers 4.57.6 and Math-Verify 0.9.0. There were zero optimizer updates and no reserved final evaluation. The raw-cache SHA256 is `6ce793d303539dfcb1953d6930462d1d1d0a3ae859df2936168ca877ce180cb0`; the analysis SHA256 is `35d584f2ead3896ce931603944a710e5d60166ce4552c7f3860368895dc0b0ef`. Detailed result JSON, review annotations, raw responses and archives remain external artifacts.

| Initially all-fail population | Questions | Extension: recovered / extra tokens | Restart: recovered / extra tokens |
| --- | ---: | ---: | ---: |
| All eligible | 3 | 1 / 2294 | 0 / 3383 |
| Spend-comparable, primary | 2 | 1 / 2198 | 0 / 1981 |

The primary recovery yields are 0.454959 versus 0 per 1000 additional tokens. Both sample-support floors require five questions; neither is met. The candidate also recovers only one extra question, below the required two. **Decision: inconclusive; no advancement.** The zero-recovery baseline does not justify an infinite relative-gain claim. No questions were added and no threshold was changed after outcomes.

Actual spend matters: question `172` uses only 96 extension tokens versus 1402 restart tokens and is excluded by the frozen 384-token comparability gap. The two comparable questions use 2198 versus 1981 tokens in total. Across all five eligible uniform groups, extension/restart spend 3517/3924 extra tokens; two initially all-correct groups are reported separately and cannot contribute answer recovery. Physical collection costs include all eight long streams per question and are distinct from these projected policy debits.

Across all 160 paired responses, recorded correct counts rise from 70 to 80: eleven 0→1 changes and one 1→0 change. Short/long truncation counts are 59/14. These are fixed-policy, recorded-label observations, not trained accuracy or demonstrated pause/resume savings.

**Scorer audit.** All 320 view rewards/statuses reproduced under the pinned scorer, and local analysis reproduced the downloaded report byte-for-byte. Preliminary extraction review covered 48 pairs, including 12 uniformly sampled pairs and all 25 gate-critical pairs. Short judgments were locked before viewing suffixes or references; long judgments were also locked before reference comparison. Review identified six missed correct short views and six missed correct long views. The recorded reversal on question `870`, index 6, retains the correct original-task conclusion; the changed label is an extraction/task-boundary failure. Eight short and seven long extraction/scope judgments remain unresolved. These are assistant annotations with independent adjudication pending; targeted review does not estimate population error prevalence.

Applying only clear annotations to the fixed recorded actions changes all-eligible recovery counts to 2 versus 1, while the primary comparable counts remain 1 versus 0. Actions, costs, eligibility and stopping are not recomputed in this sensitivity. It supplies no additional sample support or basis for promotion.

**Next decision.** Keep DEV-004 inconclusive and close this bounded collection. Validate original-task answer extraction before a separately frozen larger efficacy study. Any new study needs its own fresh manifest and support/budget justification; it must not replenish this sample or relax its gates. The evidence does not justify an adaptive-versus-fixed-8 learning comparison yet.

## DEV-005: original-task scorer validation

### Pre-execution protocol — November 29, 2026

**Hypothesis and baseline.** A separate `final-answer-v3` can reduce original-task extraction errors relative to unmodified `final-answer-v2`, without creating additional false credits. Math-Verify equivalence stays unchanged. This checks scoring mechanics, not allocation efficacy or learning. The exact contract, input identities, split, budget and gates are frozen in [dev005_scorer_validation.json](dev005_scorer_validation.json) before candidate development or validation-response inspection.

**Contract.** Extract without access to gold. Respect the first new-task boundary, including an unmarked new exercise after an explicit original conclusion; do not reenter later. Accept complete requested-variable assignments, explicit quantity/unit conclusions and final simplify/expand expressions. Do not infer an unselected root or missing arithmetic. Preserve a complete answer through subsequent unfinished reasoning, but abstain on explicit unresolved retraction or conflicting final alternatives. Balanced boxes may survive an unfinished outer wrapper; incomplete payloads and bare truncated numbers do not. Tests include adversarial intermediate quantities, conflicting alternatives, outline/verification paragraphs and incomplete delimiters. Existing v2 and DEV-004 labels and decisions remain frozen.

**Split.** Fitting uses the already inspected DEV-004 48 pairs (18 questions), existing scorer tests and earlier diagnosed errors. Primary validation selects eight whole questions uniformly (seed 3089) from the 60-question calibration manifest after excluding all 20 old-review questions, the 18 DEV-004 review questions and diagnosed IDs 164/198/332/537. For each selected question, two indices are drawn without replacement (seed 3191 plus selection position), identically for both caches: 32 views on eight questions. Secondary long-response validation uses the two DEV-004 questions outside its review, IDs 377 and 1505, with fixed indices 1/6 and 2/7: four short and four long views. Exact IDs/indices are in the config. Calibration questions have been used in allocator replays; this is prompt-disjoint scorer development validation, not independent final confirmation. Reserved final data stays unopened.

**Blinding and freeze.** Freeze candidate/source/test hashes after fitting and before opening validation responses. Produce opaque shuffled packets without references, cache identities, prior scores or candidate outputs. Lock all primary and secondary-short extraction judgments before opening secondary-long views; lock long judgments before reference/prediction comparison. No tuning after validation inspection: a failure needs a separately specified version. Assistant annotations are preliminary, even when blinded; independent adjudication remains required. Keep all response packets, annotations and detailed generated results under ignored `artifacts/`.

**Budget and endpoints.** CPU only, zero new model tokens, zero optimizer updates, no GPU allocation. Stop evaluation after 600 seconds or any identity/freeze violation. Primary: clear-case semantic extraction errors (including false extractions and misses) and false credited answers relative to locked judgments. Report abstentions, ambiguous coverage, question counts and each cache separately; views share questions and are not independent observations. Secondary: identical metrics on the four short/four long views. Synthetic tests demonstrate mechanics only.

**Decision rules.** Require all relevant tests, at least eight primary questions and 24 unambiguous primary views, at least two fewer extraction errors across at least two questions, no new false credits, no extraction-error increase in either primary cache and no new false credits in secondary views. Insufficient clear coverage or too few baseline errors to meet the margins is inconclusive. Adequate coverage with failed margins rejects this candidate. A numerical pass still holds for independent adjudication; it cannot switch the default scorer, relabel DEV-004, promote suffix recovery or authorize training. Do not lower gates, replace questions or extend the sample after inspection.

**Commands fixed before execution:**

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_verifier*.py' -v
.venv/bin/python -B research/audit_scorer_v3.py prepare --output-dir artifacts/dev005-scorer-v3 \
  --suffix-run artifacts/dev004-colab-execution-20261129/suffix-dev004-20261130T025114Z
.venv/bin/python -B research/audit_scorer_v3.py evaluate --output-dir artifacts/dev005-scorer-v3
```

`prepare` seals the candidate and exports the packets; `evaluate` requires complete locked judgments and verifies the seals again. The command does not generate annotations or claim independent adjudication.

### Executed results and decision

The candidate was sealed as SHA256 `d7d44fb682d11a99017a754f59d00c60f31e07bc2826fa5593bc64db7b4a43d0` before opening validation responses. Primary and secondary-short annotations were locked before long views; all annotations were locked before reference/prediction comparison. They are assistant extraction judgments, with independent adjudication pending. One primary view has unresolved conflicting conclusions; the remaining 31 views cover all eight questions and exceed the frozen coverage floor. No validation-driven candidate changes were made.

**Decision: reject this candidate for adoption.** Primary canonical-answer extraction/normalization mismatches are **7/31 for v2 and 7/31 for v3**, with no improved primary questions. Historical/Colab counts are respectively 4/15 versus 4/15 and 3/16 versus 3/16. Both scorers miss six credited-correct answers and produce zero false credits on clear primary views. Coverage and baseline-error support are sufficient, but neither the two-error improvement nor the two-question margin is met. This is a failed development gate, not an inconclusive sample-support result or evidence of population-wide equivalence.

Secondary short and long mismatches each decrease from 2/4 to 1/4, with zero false credits and zero missed correct answers in either scorer. The gain is extraction of an explicitly stated **incorrect** polynomial. Its short/long views are identical after EOS, so these are not two independent improvements. The other mismatch is a prose-valued box requiring normalization. Two questions supply very limited long-response evidence and cannot override primary failure.

On already inspected fitting data, clear-case mismatches decreased from 12/40 to 3/40 short and 10/41 to 2/41 long; eight short/seven long judgments remain ambiguous. That fitting improvement did not transfer to the primary validation sample. Remaining validation failures include a later completed requested-variable equation not replacing an earlier box, direct conclusions for the requested expression/quantity, and normalization of prose or interval answers. Canonical comparison uses the unchanged Math-Verify parser, so its mismatch count includes normalization failures as well as answer selection. These diagnoses are now development information and cannot support another independent evaluation on these same questions.

Evaluation took **1.06 seconds** against the 600-second ceiling, excluding annotation and test time; actual new model tokens, optimizer updates and GPU allocations were all **zero**. All 137 tests passed with zero skips, including synthetic extraction contracts, packet blinding, complete judgment locks, identity checks and decision gates. Historical scorer/dependency and DEV-004 source hashes remain unchanged. The private evaluation summary SHA256 is `3879b2b91521bb692cfd014d89f7f0870177db94b8a22fa2d3e7da9cb757b161`; sealed provenance SHA256 is `eb737d09700aad15b20a237a760af5d06942f7ec165f4be407560959288e05c4`. Detailed responses, annotations and generated result JSON remain under ignored `artifacts/`.

**Next decision.** Preserve v3 as the rejected, reproducible candidate; keep v2 as the default and DEV-004 inconclusive. Seek independent adjudication of the locked cases and specify any broader requested-answer/normalization implementation as a new version with a new prompt-disjoint scorer-validation split. Do not patch this sealed candidate against its validation failures, enlarge DEV-004 retrospectively, or begin adaptive-versus-fixed-8 training on this evidence.

## DEV-006: budget-aware full-eight continuation — stopped

The [design](dev006_budgeted_allocation.md) and [fixed settings](dev006_budgeted_allocation.json) specify one lookahead candidate, full-eight filtering and SARA step-two controls, and a global-cost ablation. All target the same four mixed eight-answer groups; the candidate changes continuation/abandonment rather than committing smaller contrasts. Five question folds and five shared orders reuse the existing two calibration caches, with fitting isolated from evaluation questions. The primary endpoint combines target attainment with actual tokens to that target; a cheaper incomplete batch is not an improvement.

The CPU screen is limited to 600 seconds and generates zero new model tokens or optimizer updates. Source/test hashes and exact commands were sealed before execution. A sufficient-support pass needs at least 10% median paired token savings over both principal controls in each cache, no attainment loss, changed decisions and no partial-review ranking reversal. Even a pass would hold for scorer audit and physical GPU readiness. Full thresholds and inconclusive/stop rules are in the design.

**Executed result:** all 25 primary fold/order pairs reach the target for the candidate and each principal control in each cache. Median paired savings versus filtering are **−0.68% A100 / 0% L4**, and versus SARA **0% / 0%**. Actual repeated-order tokens are candidate **270,359/235,750**, filtering **250,156/228,707** and SARA **265,605/236,121**. Changed uniform states are only two/one, below the required three. **Stop this candidate on both caches.** Partial-review sensitivities preserve the unfavorable ranking; they are incomplete and not independent adjudication.

The 12,288 checkpoint has higher candidate target attainment (22/25 A100, 25/25 L4) than filtering (20/25, 24/25) or SARA (18/25, 23/25). At 8,192 the candidate's point-cost model instead stops without sampling, with zero targets attained. Neither observation overrides the predeclared primary result. The linked design records every checkpoint, actual consumption, ablation and diagnosis. No parameters or thresholds changed after outcomes.

The supervised run took **9.67 seconds**, peak worker RSS **95.83 MiB**, and generated **zero new model tokens, optimizer updates or GPU allocations**. All 151 tests pass. A separate reconciliation verified all 600 runs and 6,805 actions, reservations/debits, full-eight groups, fold separation and unchanged source/input identities. Summary SHA256 `7d77ef27d728a876cd8843f745eaa7d517423476c0495f8c779169a15cb43975`; detailed JSON/traces remain private artifacts. Preserve this negative result; do not launch a larger lookahead training run or repeatedly tune these inspected caches. The actual-learning stage still requires a new justified candidate, a fresh manifest and a separate resource/scoring freeze.

**Subsequent source review.** The [learning-utility review](learning_utility_review.md) checks primary papers and pinned public implementations. The selected next control is fixed-4/8/16 learning at matched cumulative compute, followed by gradient/cost allocation only after a common learner, non-ceiling development evaluation, resource preflight and scorer checks. This is a design direction, not another executed or approved-for-promotion method.

## DEV-007: shared-learner fixed-group learning controls

The [versioned protocol and full result](dev007_learning_controls.md) freeze the common FP32 LoRA profile, fresh development splits, budgets, support and improvement criteria before comparative generation. The first serial-evaluation attempt is retained as a resource abort before training; v2 excludes all its assigned questions and uses a separately preflighted, common greedy batch of four. No sample-support or accuracy threshold is lowered. Both attempts and preflights count toward the shared resource envelope.

The successful v2 execution initializes each arm identically and trains sixteen answers per update, grouped as 4/8/16. Each completes four updates, then evaluates the same 64 new development questions. Initial recorded accuracy is **32/64**. Fixed-4/8/16 finish at **34/34/35 of 64**, spending **18,315/17,095/17,915** generated and optimized training tokens. They see 16/eight/four training questions. A fixed eight-answer reference remains available with unchanged default behavior; a three-update CPU comparison with historical source matches loss, gradients, parameters and AdamW state bit for bit.

**Decision: stop both replacement candidates in this configuration.** Spend is comparable within the predeclared 10%, and all 64 pairs are available. Fixed-4 has one win/one loss against eight, p=0.75, zero net gain and 7.14% more training tokens. Sixteen has two wins/one loss, p=0.50, one net gain and 4.80% more tokens. Both fail the four-question gain, p<=0.025 and no-extra-token margins. Slightly lower measured training time does not override those gates. This is an adequate-support failed screen, not a universal group-size result. Independent scoring and seed replication remain absent.

V2 generates **119,654 tokens** (53,325 training, 66,329 evaluation), with 32,400 logical input tokens and **2,642.57 supervised seconds** against 2,700. Across preflights and the aborted attempt, known generation is **126,152**, conservatively at most **126,536**, and summed stage time is **3,037.36 seconds**, within the 163,840/3,600 envelope. All 160 tests and independent reconciliation/re-scoring of 448 responses pass. The downloaded result archive SHA256 is `c9f3955c1d91c374259f457f41ec8a1903e90d695af57ec7eef6069b05fd8401`. Source/config seals remain unchanged; detailed outputs and model adapters remain private artifacts. The runtime was released after preservation.

Keep fixed-eight as the reference and the count-parameterized generator/updater as infrastructure. Do not enlarge or retune this screen after outcomes. A longer shared warm-up and separately specified gradient-utility measurement, alongside independent scorer review, are prerequisites for a new adaptive learning experiment. The one-seed, four-update LoRA comparison does not establish superiority over the historical full-parameter model. No reserved final evaluation was performed.

## DEV-008: scoring readiness and longer fixed-eight reference

The [design](dev008_learning_signal.md) and [fixed settings](dev008_readiness.json) separate gold-blind diagnostic review of DEV-007 from a twenty-update warm-up design. Selection includes all unparseable views, reward-disagreement questions and sixteen randomly selected questions. Exact duplicate views reduce 136 source-view mappings to **44 unique views on 34 questions**. Gold and recorded scores are withheld in stages; templates are blank and no independent annotation is claimed. Reviewer information and response packets remain local artifacts. This targeted audit cannot estimate a population-wide scorer error rate or retroactively change DEV-007.

The [new manifest](dev008_warmup_manifest.json) fixes **40 training / 64 evaluation** questions after 532 exclusions. Warm-up endpoints are steps 0/10/20, with step 20 primary; the separately proposed envelope is 196,608 generated tokens and 3,600 supervised seconds. Qwen warm-up outcomes remain unknown. The runner now persists trainable weights, optimizer, RNG, progress and consumption; CPU 20-update versus pause-at-10/resume trajectories match bitwise using the existing loss. An explicit seventeen-file source package includes new untracked modules. All 186 tests pass. Source/data identities and live resource evidence remain required before supervised execution. The later 4/12 adaptive allocation contrast needs its own validated statistic, fitting/reference samples and frozen comparison protocol.

**Preliminary diagnostic.** All 44 extraction judgments were locked before gold release, then correctness verdicts before score/checkpoint reveal. A model review explicitly declared non-independence: 37 complete answers, six unfinished, one ambiguous; 43 clear views included **12 complete correct answers recorded as unparseable/zero**, and no clear false credits. The deduplicated misses map to 34 source views and are not independent observations. Decision: `preliminary_only`; these targeted counts are not a population error-rate estimate. Original DEV-007 scores/results and the default scorer are unchanged. Independent review uses a separate blank export. Any correction needs a new version and prompt-disjoint validation before the warm-up; no threshold was relaxed and no DEV-008 GPU/model-generation budget was consumed.

DEV-008 itself generated zero new model tokens, optimizer updates or GPU allocations. Its warm-up was not executed under that original readiness gate; DEV-009–012 are separately scoped diagnostics listed above. No historical scorer or learning result changed, and no allocator was promoted.

## DEV-013 · First-token gradient alignment

A fixed split allocated 12 prompts to fitting a reward direction, 12 to independent reference measurement, and 36 to decisions. The predictor changed eight of 18 paired choices. Its −0.035 × 10⁻⁸ aggregate projected gain per extra token trailed random (+0.672) and round-robin (+1.212) in the same units. In operational replay, 39,447 of 89,558 tokens paid for history. Fixed-8 needed 82,121 tokens on the same finite pool. The hardware smoke is separate. An FP16 local run stopped at the unchanged log-probability tolerance, and the registered FP32 repair completed one update. [Design](dev013_design.md) · [Results](dev013_results.json) · [Metal smoke](dev013_smoke_protocol.md)

## DEV-014 · Full-LoRA gradient disagreement

A fresh 24-response reference per prompt measured the change in squared error to the expected fixed-eight gradient. Of six conjunctive criteria, only online gradient-computation time passed (19.33 s, 6.13% of estimated extension sampling time). The candidate's aggregate MSE reduction per extra token was −6.519 × 10⁻⁶, versus −2.276 × 10⁻⁶ for random and +2.981 × 10⁻⁶ for round-robin. The verified terminal archive covered 592 responses and 160,046 new T4 completion tokens, including 1,865 optimized in the fixed-8 smoke. The T4 worker took 3,475.30 seconds and used 6.79 GiB peak PyTorch allocation. The account balance declined by 1.38 existing compute units and the runtime was released. Both frozen candidates failed, ending allocator development under the registered design. The direct learning endpoint was still open at the close of DEV-014. [Design](dev014_design.md) · [Verified results](dev014_results.json) · [Compute](dev014_compute.json) · [Final report](final_report.md)

## DEV-015 · Probe-reusing adaptive GRPO

This registered on-policy learning comparison uses the same two four-response probes in all three arms and includes all sixteen sampled responses in each prompt-balanced update. A randomized variable-depth control matches the adaptive rule’s activation condition. Fresh training and held-out development each contain 128 Algebra questions after excluding 741 historical identifiers and duplicate question texts. The final evaluation targets 90,000 actual generated training tokens per arm within 0.5%. The preflight passed on a T4. The stored design specifies three paired seeds, all token checkpoints, costs, uncertainty and the decision rule. [Registered design](dev015_design.md) · [Preflight measurements](dev015_preflight_results.json)

**Secondary implementation diagnostic.** After the first seed's fixed-8/adaptive runs showed the same terminal recorded score, we added a descriptive check of actual greedy token-sequence changes and the Frobenius norm of the effective LoRA weight change. It reads verified initial and terminal adapters on CPU and generates no responses. It does not alter any training, threshold or evaluation population. [Calculation](dev015_policy_sensitivity.py)

**Completed comparison.** At the 90,000-token target, adaptive minus fixed-8 averaged **+0.00 percentage points** in frozen-verifier accuracy. Adaptive minus randomized depth averaged **+0.00 points**. All three policies received identical terminal rewards question by question within each seed. The maximum within-seed terminal spend gap was 174 tokens (limit 450). All 808,623 generated training tokens entered the optimizer. The two earlier gradient screens retain their original decisions. [Learning curves and uncertainty](dev015_learning_results.md) · [Compute](dev015_compute.json) · [Final report](final_report.md)

**Subsequent scorer review.** The supplied locked model-review forms covered 58 unique DEV-015 cases and 36 DEV-013 cases. Counting the original DEV-015 draw multiplicities gives 56 agreements, 13 missed correct answers, one false credit and two unresolved views. Independent human adjudication remains open. The registered endpoint uses the frozen v2 scores. [Review findings](final_report.md#what-the-scorer-review-changes) · [Lock hashes and counts](dev013_dev015_scorer_review.json)
