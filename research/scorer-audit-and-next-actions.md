# Scorer audit, headroom checks, and next actions

Updated 2026-11-19. This note follows the [experiment log](experiment-log-and-research-roadmap.md).

## What the literature review actually established

The references below play distinct roles in allocation and measurement:

| Reference | Role | Implementation decision |
| --- | --- | --- |
| VIP | Success-probability prediction and variance-informed allocation | A source for a compact controller; no full VIP port is currently selected. |
| Knapsack RL | Joint value/cost allocation, beyond a one-chunk greedy choice | A possible later alternative if a constrained headroom check motivates it. |
| Math-Verify | Answer extraction, parsing and equivalence checking | A tool for evaluating a scorer revision; importing it alone is not a new allocation method. |

The earlier tested prototypes are `prefix_probability` and `shrinkage_cost`; both tied pooled scheduling. **Bounded selective rechecking of answer-selection ambiguity** is a Track A measurement candidate, not the entire algorithm research plan. Track B independently investigates new allocation objectives and controllers in [new-allocation-methods.md](new-allocation-methods.md). Its first batch-first uncertainty prototype, including already-mixed groups, is now implemented and its primary screen reproduced in Colab; see [batch-allocation-results.md](batch-allocation-results.md). It changes allocation but has small, budget-sensitive prediction results and no demonstrated training gain.

## What a scorer audit means

For a saved answer, inspect the original problem, the full generated text, the selected expression, its mathematical equivalence to the reference, truncation and task boundaries, and the recorded reward. Distinguish:

1. A correct answer to the original question that the extractor missed.
2. A completed but mathematically incorrect answer.
3. An incomplete answer with no resolved result.
4. An answer to a newly generated, unrelated question.
5. A false credit caused by selecting an intermediate expression or the wrong task's answer.

Review credited answers as well as negatives; an apparently mixed group can lose its contrast by correcting either side. Gold may be consulted for audit/equivalence, but must not be used to decide which expression the automated extractor selects. A targeted audit does not estimate population error prevalence. Preliminary judgments require independent team adjudication before they are treated as reference labels.

## Completed targeted review: the only changed decision

The run was exported through the existing Colab notebook: all 960 rows of token/reward metadata, the saved comparison report, and **84 full answers in 20 targeted groups**. Seventeen groups are pooled's unparseable-only-negative groups; the other three cover the changed decision. No additional model answers or optimizer updates were generated.

The first review covers all **16 answers** in these three groups:

| Prompt | Independently checked target | Recorded outcomes | Preliminary review outcome |
| --- | --- | --- | --- |
| `537`, indices 0–7 | `3*2 + 5*7 = 41` | Seven credited, one unparseable | All eight contain a correct original-task final answer. Index 5 is a missed correct answer. |
| `912`, indices 0–3 | `(-5-5)/(2-(-3)) = -2` | One incorrect, three credited | Recorded labels agree. Index 0 explicitly concludes 0, an arithmetic error. |
| `325`, indices 0–3 | `q=9r`, `s=6r`, `t=2s=12r`, so `t/q=4/3` | Two incorrect, one unparseable, one credited | Recorded labels agree. The unparseable answer is only an empty box, with no solution. |

For prompt `537`, index 5 begins:

> Since x diamond y = 3x + 5y, substituting x=2 and y=7 gives ... = 41. Therefore, 2 diamond 7 = 41.

It then starts a different differential-equation problem and is truncated during that unrelated work. The original-task answer is explicit and correct. The recorded scorer nevertheless selected no answer and assigned reward 0. The complete answer and original source fields are preserved in the targeted audit pack.

This is more specific evidence than merely observing `unparseable`: the sole mixed-group-producing negative in this changed continuation is an actual missed original-task answer under preliminary review. The group changes from `[1,1,1,1,1,0,1,1]` to eight successes at prefix length eight. Team confirmation remains pending; this is not a full independent grader audit.

## Completed review of all 84 targeted answers

After the initial 16-answer case review, the remaining 68 answers in all 17 pooled ambiguous groups were also inspected in full, including credited answers. This is now a completed **preliminary** review with independent team adjudication pending.

- **17 clear missed correct original-task answers** across the 84 targeted answers, including the changed-decision case.
- **Two policy-sensitive answers** are unresolved and excluded from clear-label correction: `198` index 2 writes the correct numeric result 48480 but ends with an unclosed math delimiter; `332` index 2 derives the correct sum 3/2 and then undertakes an unrequested squaring step. The completion and task-boundary contract needs to be fixed before resolving them.
- Among the 17 pooled unparseable-only-negative groups, **seven become uniformly correct**, **eight retain at least one genuinely incorrect or incomplete answer**, and **two depend on those unresolved endpoint policies**.
- No false credit was identified among these targeted credited answers under a final-answer-correctness audit. Several responses have flawed intermediate reasoning despite correct final answers; this review does not certify reasoning proofs or the unreviewed cache.

| Group outcome after clear preliminary corrections | Prompt suffixes |
| --- | --- |
| Uniformly correct | 1202, 542, 510, 610, 113, 692, 1385 |
| Mixed retained through an incorrect/incomplete answer | 137, 938, 408, 646, 718, 186, 1267, 272 |
| Policy-sensitive | 198, 332 |

Useful distinctions include `718` index 3, which explicitly gives the wrong smallest value 48 rather than 60; `272` index 0, which never fills its answer placeholder; and `610` index 2, which repeats the original question and later gives the correct boxed 21. A global “all unparseable answers are correct” rule would fail these cases.

These are targeted counts, not an error-rate estimate for 960 answers. They evaluate original-task final-answer semantics; an intentionally strict formatting reward would be a different target and must be reported separately.

## One-label sensitivity analysis

Original files/labels were left intact. A separate in-memory cache changes only `537`, completion index 5, from reward 0 to 1 and refits the same five-fold procedure. Every other unreviewed label is retained. This is post-hoc diagnostic sensitivity, not a replacement scorer or new confirmatory evaluation.

| Arm | Recorded groups | Recorded groups/1,000 tokens | One-label-corrected groups | One-label-corrected groups/1,000 tokens |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 108 | 0.771098 | 108 | 0.771098 |
| Token cost | 108 | 0.774577 | 107 | 0.767405 |
| Shrinkage cost | 108 | 0.771098 | 108 | 0.771098 |
| Prefix probability | 108 | 0.771098 | 108 | 0.771098 |

The original token-cost aggregate advantage was approximately +0.45%; this partial correction changes it to approximately **-0.48%** relative to pooled. Median paired gain stays zero. This demonstrates sensitivity to one answer-selection error, not a reliable estimate of the fully corrected ranking.

### Broader targeted-label sensitivity

The unchanged fold/seed/budget procedure was also refitted with the 17 clear corrections. A second scenario additionally treats the two unresolved answers as correct. All other labels remain recorded; these are **partially corrected development caches**, not independently adjudicated data.

| Label scenario | Uniform after four | Pooled yield | Token-cost yield | Shrinkage yield | Prefix-probability yield |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded labels | 15 | 0.771098 | 0.774577 | 0.771098 | 0.771098 |
| 17 clear corrections only | 22 | 0.645267 | 0.660808 | 0.660808 | 0.645267 |
| Also assume two unresolved answers correct | 24 | 0.617183 | 0.611986 | 0.632974 | 0.617183 |

Units are repeated mixed groups per 1,000 simulated tokens. Refitting the state estimates legitimately changes scheduling after label corrections; it is not a pure re-score of the original fixed traces. Token cost changes relative ordering across scenarios. Shrinkage is descriptively above pooled after targeted corrections, but all median paired gains remain zero, some budget comparability checks fail, the audit was targeted on original pooled groups, and unreviewed labels remain. Do not select a winner from this table or tune the method to these same cases. It shows why reward reliability is consequential to allocation.

## Completed headroom diagnostics

The saved pooled traces were reproduced exactly for all 25 fold/order pairs before these checks. Each feasible oracle uses the same simulator, frozen training-fold estimates, stream offer rule, width, reservation, window budget and run budget. All use hidden future metadata deliberately, so they are **not deployable methods**.

| Diagnostic | Future information allowed | Repeated groups | Tokens | Groups/1,000 tokens | Median paired gain | Comparable pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | None | 108 | 140,060 | 0.771098 | 0 | 25/25 |
| Continuation-cost oracle | Exact next-chunk continuation costs; fresh costs remain pooled | 110 | 140,697 | 0.781822 | 0 | 25/25 |
| All-action-cost oracle | Exact costs for all offered next chunks | 111 | 140,387 | 0.790672 | 0 | 23/25 |
| Immediate-outcome-and-cost heuristic | Exact next-chunk mixed/nonmixed outcome and cost | 116 | 140,203 | 0.827372 | +0.042785 | 23/25 |

Perfect continuation cost information improves aggregate raw yield by only about **1.39%** in this diagnostic and retains a zero median paired gain. This is a ceiling check on the existing one-chunk cost intervention, not an upper bound on every possible scheduler. The outcome oracle is a greedy heuristic and can miss delayed payoffs; it is not an optimal oracle.

A separate relaxed group-count upper bound chooses the cheapest first-mixing prefixes from the entire evaluation fold, subject only to the 6,553-token cap. It drops stream, width, window and worst-case reservation constraints and therefore is not necessarily achievable. Its raw group-count bound is **6, 7, 7, 7, 6** across folds. Allowing 8/12/16-answer first-mixing groups does **not** increase those counts over the fresh-only relaxation. This does not prove that continuation can never help under the real constraints; it shows why continuing solely to maximize raw group count may have little leverage on this population.

Together, these checks favor auditing the endpoint and testing a narrowly defined reliability intervention before building a more elaborate length predictor or importing a large allocator.

## Track A implementation sequence

This sequence covers scoring and reliability only. Track B literature review and prototype implementation can proceed in parallel; final method comparisons need one frozen scoring contract across all arms.

| Step | Concrete action | Output / advancement decision |
| --- | --- | --- |
| 1 | Team-check the completed 84-answer preliminary review and resolve the two final-answer policy cases. Keep true incorrect, incomplete, wrong-task and missed-correct categories distinct. | Team-checked judgments and frozen endpoint definitions; preliminary review and sensitivity are complete. |
| 2 | Write one bounded, gold-independent automated recheck rule for original-task answer selection; use separate development cases and retain negative cases. | A scorer revision with its own version; no changing the historical reward files. |
| 3 | Compare no recheck, equal-budget random recheck, and targeted recheck. Report both corrected negatives and newly introduced false credits. | Determine whether targeting actually improves label/group reliability per recheck cost. This can begin on CPU with saved answers. |
| 4 | Replay one selected reliability-aware rule with unchanged pooled scheduling as the main comparator. Treat oracle/human corrections as evaluation sensitivity only, not features available to the online scheduler. | Verify a useful mechanism, comparable accounting, and no unresolved ranking reversal. |
| 5 | If supported, freeze and collect a small fresh development/confirmation sample, then run the chosen comparison in Colab. | First independent evidence for the revised rule. Do not implement VIP, Knapsack and a verifier redesign simultaneously. |
| 6 | If the course requires improved training accuracy, validate an informative fixed-8 baseline and then perform a budget-matched online pair. | Actual accuracy versus compute evidence; replay results alone are insufficient. |

If rechecking rarely changes decisions or provides little reliable contrast, stop that measurement candidate. This does not block the separate allocation research track. A corrected verifier is a necessary measurement improvement; it is not automatically a nontrivial RL algorithmic contribution.

## Reproduction and evidence

- [Headroom and partial correction results](evidence/2026-11-19-headroom-and-partial-audit.json).
- [Targeted audit pack](evidence/2026-11-19-targeted-audit-pack.json): 20 groups and 84 full answers; all preliminarily reviewed.
- [Initial row review](evidence/2026-11-19-initial-scorer-review.json): the first-stage 16-answer changed-decision review.
- [Complete targeted review](evidence/2026-11-19-targeted-scorer-review.json): 84 judgments/rationales, 17 clear corrections and two unresolved answers.
- [Broader partial-label sensitivity](evidence/2026-11-19-targeted-review-sensitivity.json) and its [analysis script](replay_review_sensitivity.py).
- [Colab export cell](evidence/2026-11-19-audit-export-cell.py) to reproduce the metadata/report/targeted-text export from the existing dated runtime.
- [Analysis script](analyze_saved_headroom.py): CPU-only diagnostics; no model generation or training.

```bash
python3 -B research/analyze_saved_headroom.py \
  --run-dir artifacts/replay.colab-20261119T172930Z \
  --output artifacts/replay.colab-20261119T172930Z/headroom-and-partial-audit-NEW.json
```

The run directory needs the exported `audit-export.json` and `metadata.jsonl`. The latter is derived metadata, not a byte-for-byte copy of the original `rollouts.jsonl`. The original cache digest is retained for provenance. Results overlap prompts across order seeds and are exploratory. Independent team adjudication is still needed.

```bash
python3 -B research/replay_review_sensitivity.py \
  --run-dir artifacts/replay.colab-20261119T172930Z \
  --review research/evidence/2026-11-19-targeted-scorer-review.json \
  --output artifacts/replay.colab-20261119T172930Z/review-sensitivity-NEW.json
```
