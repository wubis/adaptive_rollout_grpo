# Adaptive rollout allocation: experiment log and research roadmap

Last updated: **2026-11-19 (America/New_York)**. Team: Justin Wang and Emily Kim.

This is a living research record, not a claim of a successful method. It separates repository-reported historical results, newly observed results, literature findings, and proposed experiments. The current evidence supports revising the hypothesis before scaling experiments.

**Follow-up:** the [scorer audit and next-action note](scorer-audit-and-next-actions.md) now records an 84-answer targeted preliminary review (17 clear missed answers, two policy-sensitive cases), one-label and broader partial-label sensitivities, and CPU headroom checks. The single changed-decision correction reverses the small token-cost advantage; broader partial corrections change the ordering again. These do not establish a clean-cache winner. VIP and Knapsack provide allocation references; Math-Verify supplies scoring infrastructure.

**Latest follow-up:** [Cross-cache reproduction](cross-cache-replay-results.md) evaluates both original response files. The uncertainty advantage reverses sign between caches; no robust prediction or training improvement is established.

## 1. Project objective and terminology

**Parallel algorithm track:** [new-allocation-methods.md](new-allocation-methods.md) reviews XRPO, CoBA-RL and ARRoL. The first batch-first uncertainty prototype is now implemented and its recorded-label screen reproduced in Colab; [batch-allocation-results.md](batch-allocation-results.md) records all budgets, comparisons and limitations. Final Brier is 0.214466 versus round-robin's 0.215503, but the candidate is worse at the 50% budget checkpoint; partial corrections also reverse the 75% comparison. This is a changed mechanism, not a training improvement. [METHOD_INDEX.md](METHOD_INDEX.md) maps original code, tested additions, proposed methods and sharing status.

**Long-term question:** Can adaptive rollout allocation improve held-out reasoning accuracy at the same training compute budget as a fixed-rollout GRPO baseline?

**Current, narrower question:** Under a frozen policy and generated-token budget, can a scheduler collect more useful reward-contrast groups by choosing between a fresh prompt and additional independent responses to an already sampled uniform-reward prompt?

GRPO compares rewards within a prompt group. Uniform binary rewards yield zero reward-derived relative advantages; a mixed group has both reward 0 and reward 1. This concerns the reward-derived policy-gradient term, not every possible auxiliary loss. Mixed-group yield is a collection proxy, not demonstrated learning gain. [R1]

| Term | Meaning in this repository |
| --- | --- |
| Fresh action | Generate four independent answers for a new prompt. |
| Continuation action | Generate four **new independent answers to the same prompt** after its observed answers were uniform. |
| Suffix extension | Resume an individual truncated answer from its saved prefix. This is a different action and has not been implemented or tested here. |
| Raw mixed group | At least one credited answer and one zero-reward answer under the recorded verifier. |
| Parseable-negative contrast | A raw mixed group containing a negative answer labeled `incorrect`, rather than all negatives being `unparseable`. This is still verifier metadata. |
| Unparseable-only negative group | A raw mixed group whose zero-reward answers are all labeled `unparseable`. |
| Fixed-8 training | Generate eight answers per prompt and perform an actual GRPO optimizer update. |
| Replay cutoff 8 | Generate in chunks, stop when mixed, or stop at eight. It can stop at four and is **not** the fixed-8 training baseline. |

All-correct-to-mixed and all-fail-to-mixed transitions can both supply legitimate reward contrast. Neither is automatically superior. Likewise, an unparseable answer may be an incorrect/incomplete solution, a formatting failure, or a missed correct answer. Its status alone does not establish a grader error or a worthless training sample.

## 2. What was reused, added, and actually executed

Repository: <https://github.com/wubis/adaptive_rollout_grpo>.

The development series starts from commit `4bd0327` on `emily/continuation-strategy-experiments`. Source revisions and archived evidence identify the implementation used for each experiment; remote publication is a separate repository operation.

| Component | Origin and role |
| --- | --- |
| `collect_replay.py`, `calibration_study.json`, `verifier_v2.py` | Existing repository collector, frozen generation plan, and historical scorer; reused for the new cache. |
| `replay_feasibility.py` | Existing scheduler, state estimates, reservation/debit accounting, and replay loop. An optional selector hook was added for new arms. |
| `replay_strategies.py` | Added probability/cost prototypes, contrast metadata, and same-state selection diagnostics. |
| `analyze_replay_strategies.py` | Added prompt-disjoint cross-fitting, training-only simple-control selection, probability checks, and JSON/CSV/Markdown reports. |
| `scripts/build_colab_notebook.py` | Added a standalone source-snapshot notebook that collects once and compares arms on the resulting cache. |
| Colab diagnostic cells 5–6 | Added after the completed run to summarize saved traces and inspect the single changed decision. No new generation or optimizer update. |

The notebook source snapshot identifies commit `8787df205a7dbf86bacee3764da61ac748170512`; the later notebook-packaging commit is `45a6012`. Those revisions and archived source hashes identify the code actually used by the recorded run. The modules were subsequently renamed from `candidate_replay.py` and `candidate_development.py` to `replay_strategies.py` and `analyze_replay_strategies.py`. Commands in this document use the current names; archived evidence retains the original names and hashes. A current source hash must not be substituted for the recorded runtime hash.

**Execution sequence:** generate 960 answers once → save a new cache → fit/evaluate the existing and added scheduler rules on that same cache → inspect saved diagnostics. Separate GPU generation for every scheduler was not required. Undispatched answers are hidden from each scheduler; they may be used afterward for explicitly labeled counterfactual diagnostics.

The original historical raw cache is not required for this new matched comparison because a replacement cache was collected. It is still needed to independently reconstruct the historical row-level results and audit. Same settings and seeds do not guarantee identical outputs across different hardware/runtime executions.

## 3. Methods under comparison

For a feasible action, the main scheduler ranks

\[
S(a)=\frac{\widehat{q}_{\mathrm{mix}}(a)}{\widehat C_{\mathrm{tokens}}(a)}.
\]

It values gaining one mixed group on the next chunk, closes groups at the first observed mix, and caps groups at 16. All dispatched tokens, including discarded uniform groups, are charged. Worst-case reservation precedes generation; actual tokens are debited afterward.

| Arm | Probability estimate | Next-chunk cost estimate | Status |
| --- | --- | --- | --- |
| `pooled_cost` | Existing empirical state table | Mean cost for the fitted state/pool | Existing reference |
| `token_cost` | Same table as pooled | Four times this prompt's observed mean answer length | Existing candidate |
| `shrinkage_cost` | Same table as pooled | 0.5 × prompt estimate + 0.5 × pooled cost | Added simple control; tested |
| `prefix_probability` | Truncation-conditioned probability, shrunk toward pooled | Same pooled cost | Added probability intervention; tested |
| Cutoffs 4/8/12/16 | Continue uniform groups up to the cutoff | Actual replay charges | Existing simple policies included as controls |

### Prefix-probability prototype

The feature is `high_truncation` when at least half of the **already observed** answers hit the cap; otherwise it is `low_truncation`. Within observed-count/outcome/feature strata, a supported cell uses

\[
\widehat q_{\mathrm{feature}}=
\frac{m+6\widehat q_{\mathrm{pooled}}}{N+6},
\]

where `m` counts next-chunk mixes and `N` is the number of calibration observations. At least six distinct training prompts are required; unsupported cells fall back to pooled probability. Existing state-level pooling/eligibility rules remain in force. The threshold, support floor, prior strength, and 50% cost weight were prototype constants, not tuned to these results.

This is a hypothesis about prediction from observed truncation metadata. It does not repair extraction errors, extend truncated answers, or demonstrate a new gradient-variance theorem. Neither added method changed the trainer loss or ran online learning.

## 4. Historical evidence from the shared repository

Source: the checked-out [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md), especially its completed 60-prompt calibration study. These figures are **repository-reported**, not newly recomputed from the original raw artifacts during this review.

| Historical measurement | Reported result |
| --- | --- |
| Cache | `artifacts/replay.VgSpgmeu/`; resumed after a prior runtime interruption |
| Answers / logged generation tokens | 960 / 261,309 |
| Conservative charge including potentially lost generation | At most 341,181 tokens |
| Uniform after four | 20/60: 9 all-fail, 11 all-correct |
| Later mixed / mixed on next chunk | 15/20 / 11/20 |
| Prompt-specific versus pooled length MAE | 218.67 versus 207.91 tokens; ratio 1.052 |
| Allocation changes | Zero fresh/continuation switches in 58 coavailable rounds counted across both trajectories and five orders |
| Yield gain over pooled | Exactly zero in every paired order |
| Yield gain over chosen simple control | Median +0.0175 groups/1,000 tokens, +2.77%; below frozen margins |
| Credited / parseable incorrect / unparseable | 471 / 208 / 281 |
| Truncated answers | 377/960 |
| Fresh audit | 34 stratified cases; a false credit and a missed correct answer remained |

The repository explains the no-change result with decision thresholds: after four failures, continuation needed a predicted chunk below about 538 tokens, while history-based predictions were 967–1,536. After four successes, the threshold was about 1,174 and predictions were 401–1,011, so both cost rules preferred continuation. These thresholds belong to that fitted historical study, not the new folds below.

A post-hoc correction of two known grader errors still produced zero decision/yield change. It was a partial sensitivity analysis, not a complete adjudication. Earlier fixed-8 pilot validation was already 8/8 before and after; it established execution feasibility, not an adaptive learning improvement.

## 5. Newly completed Colab experiment

### 5.1 Provenance and collection

Notebook: <https://colab.research.google.com/drive/1WZl4MoVcQx3MQDIrAcPXuMpYHUpBSSWN#scrollTo=bvk2ojOnzkcCdata_object>.

Runtime directory: `/content/adaptive_rollout_grpo/artifacts/replay.colab-20261119T172930Z`.

| Setting or measurement | Value |
| --- | --- |
| Policy | `Qwen/Qwen2.5-Math-1.5B` |
| Model revision | `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2` |
| Population | 60 MATH Algebra training prompts; 12 per difficulty level, Levels 1–5 |
| Dataset revision | `33229490b016455e76e3bdf1a14249ce207bf8b6` |
| Sampling | Temperature 1.0, top-p 1.0, top-k 0; 16 answers/prompt in two batches of eight |
| Per-answer cap / replay chunk | 384 new tokens / four independent answers |
| Precision / attention | FP32 / eager |
| Verifier | Existing `final-answer-v2`; known historical audit limitations remain relevant |
| Hardware | NVIDIA L4; requested A100 was unavailable |
| Packages | PyTorch 2.14.1+cu130; Transformers 4.57.6; Math-Verify 0.9.0; CUDA 13.0 |
| Actual cache generation | 960 answers, 254,673 generated tokens |
| Generation / driver time | 2,161.48 / 2,194.67 seconds, about 36.02 / 36.58 minutes |
| Peak allocated CUDA memory | 8,560,254,976 bytes, about 7.97 GiB |
| Collection limit | 368,640 generated tokens; 4,200 collection seconds |
| Cache SHA-256 | `bcf1b38b760950f137d137349bbf679b87269a2266859a7244526e78677191e4` |
| Resolved config SHA-256 reported by collection | `eac084b5e49c56923b47ab1274afbf10a4c34a6796f2334fba27307cb6e5a1b9` |

The full cache collection is a real development expense. The scheduler totals below are simulated charges for reused subsets; they are not additional GPU generation expenses or measured end-to-end speedups.

### 5.2 Evaluation procedure

- Five prompt-disjoint folds, shuffled with seed 307. Fit on 48 prompts and evaluate on 12; all 16 responses to a prompt stay together.
- Five prompt-order seeds: 53, 59, 61, 67, 71. This gives 25 fold/order comparisons per arm, not 25 independent model runs.
- Fit all probability/cost tables and select a designated simple cutoff using training folds only.
- Historical full replay budget: 32,768 tokens; evaluation-fold budget: `floor(32768 × 12/60) = 6553`; evaluation window: 6,144; width: two; reserve: 1,536 per action.
- Reuse the same cache, fold manifests, order, and budget procedure across arms. Read only dispatched metadata during scheduling.
- All reported runs stopped at `run_reservation`. The simple cutoff rows have some pairs outside inherited comparability tolerances; the aggregate table is descriptive.
- These prompts were used for project development. Cross-fitting is useful for diagnosing overfitting but is not fresh final confirmation. The reserved final replay split remains unopened.

### 5.3 Collection opportunity and answer status

| Measurement | New cache |
| --- | ---: |
| Credited answers | 473/960 (49.27%) |
| Parseable incorrect answers | 192/960 (20.00%) |
| Unparseable answers | 295/960 (30.73%) |
| Truncated answers, overlapping status categories | 351/960 (36.56%) |
| Unparseable and truncated | 170/960 |
| Unparseable and not truncated | 125/960 |
| Initially uniform | 15/60: 10 all-fail, 5 all-correct |
| Mixed by 4 / 8 / 12 / 16 | 45 / 54 / 55 / 57 of 60 |
| Initially uniform prompts that eventually mixed | 12/15 (80%) |

Continuation opportunities exist. Their existence alone does not show that continuing is better per token than probing another prompt: 45/60 prompts already mix in the first four samples.

### 5.4 Replay results

Group and token totals repeat evaluation prompts across orders. They must not be presented as unique examples or independent replications.

| Arm | Repeated mixed groups | Simulated generated tokens | Raw groups/1,000 tokens | Median paired gain vs pooled | Comparable pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 108 | 140,060 | 0.771098 | 0 | 25/25 |
| Token cost | 108 | 139,431 | 0.774577 | 0 | 25/25 |
| Shrinkage cost | 108 | 140,060 | 0.771098 | 0 | 25/25 |
| Prefix probability | 108 | 140,060 | 0.771098 | 0 | 25/25 |
| Cutoff 4 | 108 | 140,060 | 0.771098 | 0 | 25/25 |
| Cutoff 8 | 98 | 138,494 | 0.707612 | 0 | 23/25 |
| Cutoff 12 | 93 | 138,716 | 0.670435 | 0 | 24/25 |
| Cutoff 16 | 93 | 138,716 | 0.670435 | 0 | 24/25 |

Token cost has a small aggregate raw-yield increase, approximately **0.45%**, arising from one positive paired run and 24 ties. It does not increase aggregate mixed-group count and is not a robust efficacy result. The two added methods exactly tie pooled in both totals and trajectories.

Probability prediction uses equal weight per prompt. Pooled Brier: **0.2456090814**; candidate: **0.2467375536**, where lower is better. There are 26 evaluable uniform-prefix records from 15 prompts; only **2/26 records** use a feature-supported estimate. This is not a count of two distinct feature cells or two dispatch rounds.

### 5.5 Diagnosis A: did scheduling actually change?

Changes compare each method with pooled on the **same offered actions on that method's trajectory**, not just with a separate whole-run trajectory.

| Method | Dispatch rounds | Rounds offering both action types | Changed selected sets / type switches | Continuation actions actually dispatched |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 86 | Same trajectory as added arms | Reference | 0 |
| Token cost | 86 | 29 | 1 / 1 | 1 |
| Shrinkage cost | 86 | 31 | 0 / 0 | 0 |
| Prefix probability | 86 | 31 | 0 / 0 | 0 |

Zero unsupported offers were logged on these trajectories, so absence of continuation **eligibility** does not explain their fresh-only behavior. Feature-specific support is nevertheless sparse. Do not lower support thresholds just to manufacture a dispatch change.

**The single changed decision:** fold index 3, order seed 71. Pooled selected fresh prompts `math-algebra-train-325` and `math-algebra-train-912`. Token cost selected `math-algebra-train-537` at start index 4, plus fresh `325`.

Prompt `537` had four credited answers costing 652 tokens. Its fitted next-mix probability was 7/12, from the `4:pooled` fallback; fresh probability was 36/48. The fresh estimated chunk cost was 1,048.5625; pooled continuation cost was 1,132.4167. Continuation needed a predicted cost below **815.5486** to outrank fresh.

| Rule | Continuation cost estimate | Continuation score | Fresh score | Choice |
| --- | ---: | ---: | ---: | --- |
| Pooled | 1,132.4167 | 0.00051512 | 0.00071526 | Fresh |
| Token cost | 652 | 0.00089468 | 0.00071526 | Continue |
| 50% shrinkage | 892.2083 | 0.00065381 | 0.00071526 | Fresh |

The next four answers to `537` had rewards `[1,0,1,1]`; the sole negative was **truncated and unparseable**. This chunk cost 687 tokens. The displaced fresh `912` chunk cost 909 and had `[0,1,1,1]`, with a parseable incorrect negative. Both supplied one raw mixed group. The immediate substitution saved 222 tokens; the **full repeated-run aggregate** token difference is 629, which includes subsequent trajectory effects and must not be attributed solely to that chunk.

Thus, the one apparent raw efficiency improvement also illustrates the verifier-quality concern. It is not evidence that the substituted group has no learning value; its mathematical contrast has not been adjudicated.

### 5.6 Diagnosis B: what kinds of mixed groups were counted?

Unique groups below are deduplicated by `(prompt_id, accepted_prefix_length)` across orders. Different accepted prefix lengths for the same prompt remain different units. These union counts describe coverage and are not paired performance estimates.

| Arm | Unique accepted prompt-prefix groups | With a parseable incorrect negative | With unparseable-only negatives | With a truncated negative, overlapping |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 45 | 28 | 17 (37.78%) | 26 |
| Token cost | 46 | 28 | 18 (39.13%) | 27 |
| Shrinkage cost | 45 | 28 | 17 (37.78%) | 26 |
| Prefix probability | 45 | 28 | 17 (37.78%) | 26 |

Counting repeated accepted groups instead gives pooled **38/108** unparseable-only groups and token cost **39/108**. Their parseable-negative counts are 70 and 69, respectively. The descriptive parseable-negative yields are **0.499786** versus **0.494868** groups/1,000 tokens: the small raw-yield ranking does not survive even this metadata-based quality restriction.

**Interpretation:** these two diagnostics were worth doing, and they are now complete at the trace/metadata level. Independent answer-level and group-level adjudication remains open. Calling all 17 groups “parser-caused false mixed groups” would overstate the evidence.

## 6. Failure hypotheses and discriminating checks

| Hypothesis | Evidence now | Next check that could distinguish it |
| --- | --- | --- |
| Cost changes do not cross decision boundaries | Strong historical evidence; new run changes only once | Log score margins and counterfactual same-state choices for all offered actions. |
| Feature table fragments a small continuation population | Only 2/26 prediction records use feature-supported probabilities | Compare one prespecified partially pooled predictor with pooled, without a large feature/threshold sweep. |
| Fresh prompts are already competitive | 45/60 mix immediately; pooled behaves exactly like cutoff 4 | Same-budget oracle diagnostic to quantify remaining achievable headroom before another predictor. |
| Raw mixed-group yield rewards extraction artifacts | 17/45 pooled unique groups have only unparseable negatives; the sole switch has this property | Blindly adjudicate the complete changed groups and a documented sample of ambiguous groups, including credited answers. |
| Truncation changes the endpoint | 351 capped answers, including 170 unparseable | Separate incomplete reasoning from missed final answers. Existing logs cannot reveal a missing suffix. |
| Immediate mixed-group count is the wrong utility | A mixed group closes immediately regardless of balance, reliability, or downstream gradient | Compare raw, parseable-negative, and adjudicated endpoints first; any training-utility claim needs actual updates. |

An oracle may use hidden future answers only as a labeled retrospective bound. It must obey the same action/reservation/window constraints. Actual future costs create a cost-omniscient bound, not a realizable scheduler. A weak oracle bound is a reason to change the task/objective rather than train a larger predictor; a large bound does not establish learnability.

## 7. Research and code review

Sources checked on 2026-11-19. The descriptions below are deliberately brief; proposed adaptations are our interpretations, not results reported for this repository. External speedup claims concern their own models, budgets, implementations, and metrics.

| Reference | What it contributes | Relevance and practical boundary |
| --- | --- | --- |
| **[R1] DeepSeekMath** (2024), [paper](https://arxiv.org/abs/2402.03300) | Introduces GRPO and group-relative rewards. | Defines the objective whose learning outcomes must ultimately be evaluated. It does not establish that maximizing mixed-group counts optimizes accuracy. |
| **[R2] PODS: Not All Rollouts are Useful** (2025; examined v5, 2026), [paper](https://arxiv.org/abs/2504.13818), [code](https://github.com/YixuanEvenXu/pods) | Generates a rollout pool and down-samples the update subset using reward diversity. | Strong alternative if update time/memory is the bottleneck. Distinguish generated answers from optimized answers. It is not direct evidence for a generation-saving controller. |
| **[R3] VIP: Adaptive Rollout Allocation for Online RLVR** (ICLR 2026), [paper](https://arxiv.org/abs/2602.01601), [code](https://github.com/HieuNT91/VIP) | Predicts prompt success using recent history and allocates under a gradient-variance objective. | Closest theoretical anchor already named in the context. Its main analysis/experiments distinguish Dr. GRPO and RLOO; do not transfer a variance formula to our normalized GRPO loss without checking assumptions. |
| **[R4] DAPO** (2025), [paper](https://arxiv.org/abs/2503.14476), [project](https://dapo-sia.github.io/), [code](https://github.com/BytedTsinghua-SIA/DAPO) | Dynamic sampling filters uniform groups; also addresses overlong reward noise. | Supplies an important collection comparator. Include generation spent on filtered groups and separate dynamic sampling from its other algorithmic changes. |
| **[R5] Knapsack RL** (2025 preprint / ICML 2026), [proceedings](https://proceedings.mlr.press/v306/li26v.html), [code](https://github.com/liziniu/KnapsackRL) | Treats heterogeneous allocation as a value/cost optimization problem. | Motivates testing multiple-chunk commitment rather than only immediate yield. Its shipped allocator budgets sample counts; adapting it to actual token costs requires a distinct specification. |
| **[R6] DUET** (2026, examined v2), [paper](https://arxiv.org/abs/2605.08441), [code](https://github.com/Haoyu-Hu/DUET) | Jointly controls rollout allocation and within-response stopping. | Cost-weighted allocation and stopping are useful directions, but importing the full system is substantial scope expansion. Abort correction has assumptions; it does not automatically make our GRPO update unbiased. |
| **[R7] Understanding R1-Zero-Like Training / Dr. GRPO** (2025), [paper](https://arxiv.org/abs/2503.20783), [code](https://github.com/sail-sg/understand-r1-zero) | Examines template/base-model effects and length/std normalization. | Check templates and normalization before attributing longer outputs or measured gains to allocation. Switching the loss would be a separate experiment. |
| **[R8] Math-Verify**, [repository](https://github.com/huggingface/Math-Verify), [README](https://github.com/huggingface/Math-Verify/blob/main/README.md) | Documents extraction, symbolic conversion, comparison asymmetry, and normalization configuration. | Audit final-answer selection as well as equivalence checking. An import/library upgrade alone does not solve wrong-answer selection. Keep the current 0.9.0 scorer reproducible. |
| **[R9] AR3PO: Improving Sampling Efficiency through Adaptive Rollout and Response Reuse** (2025; examined v2, 2026), [paper](https://arxiv.org/abs/2509.25808) | Staged sampling and reuse of a previously correct response can provide signal when current samples all fail. | Useful broader alternative, but needs historical responses and a different training treatment. This frozen single-checkpoint cache cannot validate its online learning behavior. No author-linked public implementation was established in this review. |

### Concrete GitHub files examined

| Repository / file | Observation from source inspection | What to borrow or verify |
| --- | --- | --- |
| [VIP `bernoulli_allocation.py`](https://github.com/HieuNT91/VIP/blob/main/src/vip/allocation/bernoulli_allocation.py), blob `b504851e69c9848ef95637162ab517a34363e6ff` | Continuous constrained allocation plus integer rounding; multiple objective rules are available. | Match the chosen rule to the intended estimator and budget. README asks for about 15 warmup updates for paper reproduction. |
| [KnapsackRL `exploration_utils.py`](https://github.com/liziniu/KnapsackRL/blob/master/verl/trainer/ppo/exploration_utils.py) | DP allocates sample counts using success-rate-dependent value and exact total-count accounting. | Borrow the optimization structure after defining a token-aware value/cost model; do not call its count budget a token budget. |
| [DUET `duet_allocator.py`](https://github.com/Haoyu-Hu/DUET/blob/main/src/duet/duet_allocator.py), blob `4d69a2ce4fb1849f090b2a940865b303241b6313` | Implements count/length outputs and a multiplier search; the file retains a staged-implementation/stub warning. | Trace active trainer integration before assuming outputs control generation. README distinguishes current V1 from paper V0 reproduction; pin the intended branch. |
| [PODS README](https://github.com/YixuanEvenXu/pods/blob/main/README.md), blob `6112ef8ef7961a52ad95495562ad2968e6747af1` | Has a single-GPU route and separate train/evaluation configs, plus a multi-GPU OpenR1 route. | Inspect update-subset selection and measure update versus generation costs before a small adaptation. |
| [Math-Verify README](https://github.com/huggingface/Math-Verify/blob/main/README.md) | Separates answer extraction from equivalence; `verify(gold, prediction)` is intentionally asymmetric. | Freeze extraction priority/configuration and audit complete solutions, not only extracted strings. |

**Verification limits:** SARA (`2607.26253`) is cited in the existing project context. Its primary arXiv abstract/HTML could not be retrieved in this review, so prior context descriptions and secondary search hits were not used as verified evidence here. A VIGOR search lead (`2607.22002`) likewise lacked retrievable primary content. Obtain primary PDFs/code before making detailed novelty comparisons or importing either method. This is a retrieval limitation, not a claim that either work is invalid.

**Reading order:** Math-Verify and the changed groups → VIP → Knapsack RL → DAPO → PODS. Read DUET closely if within-answer stopping becomes the chosen research direction; read AR3PO if response reuse becomes feasible.

## 8. Candidate improvements and selection rules

These are proposals, not implemented improvements or guaranteed winners. Do not advance all of them together.

| Priority | Candidate | Minimal controlled comparison | Compute / scope | Advance only if |
| --- | --- | --- | --- | --- |
| 1 | **Reliable scoring and selective rechecking** | Freeze a revised extraction/recheck rule on separate development examples; compare no recheck, equal-cost random recheck, and metadata-targeted recheck. Retain all label changes and audit false credits. | Existing responses; CPU first. Charge any learned verifier calls and preprocessing time. | Gains survive independent group adjudication, and the rule does not inspect gold when selecting answers. |
| 2 | **A compact partially pooled success/mix predictor** | Replace hard feature cells with one prespecified shrinkage/Beta-binomial or regularized predictor; compare against the unchanged pooled estimator on prompt-disjoint folds. | Existing cache for initial diagnosis; fresh data for confirmation. | Better probability quality and useful same-state allocation changes, not just fitted feature coefficients. |
| 3 | **Multi-chunk value-aware allocation** | Compare greedy next-chunk scoring with a bounded lookahead/DP allocation over 4/8/12/16, using fitted probabilities and costs. Keep immediate mixed yield as the first common objective. | CPU replay prototype, then fresh confirmation. | A constrained oracle shows headroom, predictions are adequate, and gains remain at comparable budgets and reliable endpoints. |
| Conditional | **PODS-style update-subset selection** | For a fixed generated pool, compare random versus max-variance subsets under the same generation budget and optimized-token accounting. | Actual training required; a distinct bottleneck and contribution. | Profiling shows update cost matters and held-out accuracy versus total compute improves. |
| Later | **Fresh response versus suffix extension** | Random, uniform, and selective extension under equal token budgets; save policy/prefix/token provenance. | Requires new suffix collection and trainer masking review. | Truncation audit shows recoverable reasoning, rather than only answer-selection failures. |

### A useful small-data predictor, with explicit assumptions

For binary, reliable rewards and conditionally independent answers with prompt success probability `p`, put a training-fitted `Beta(alpha,beta)` prior on `p`. After `s` observed successes and `f` failures, use posterior `Beta(a,b)` with `a=alpha+s`, `b=beta+f`. For four new samples:

- An all-fail observed group becomes mixed with probability `1 - B(a,b+4)/B(a,b)`.
- An all-correct observed group becomes mixed with probability `1 - B(a+4,b)/B(a,b)`.
- A fresh group mixes with probability `1 - B(alpha+4,beta)/B(alpha,beta) - B(alpha,beta+4)/B(alpha,beta)`.

These are elementary posterior-predictive calculations, not a novelty claim or a VIP/SARA reproduction. A symmetric prior can still favor fresh actions after uniform observations, so Bayesian uncertainty alone need not change the ranking. Estimate prior parameters only from training folds, compare outcome-specific partial pooling carefully, and do not count unparseable answers as verified mathematical failures without specifying the reward target.

### Recommended decision now

1. Stop scaling the present length-only/shrinkage/truncation-table prototypes. The mechanisms were tested and their limits are informative negative results.
2. Preserve raw outputs and resolve the scorer uncertainty on complete selected groups. Start with the one changed decision and all 17 pooled ambiguous groups, reviewing credited answers too. Add a random component if estimating prevalence, since targeted review is biased.
3. Compute a constraint-matched oracle/headroom diagnostic before choosing a more complex scheduler. Reuse saved data; no new GPU collection is necessary for that check.
4. Choose **one** main route: reliable scoring plus a compact partially pooled controller if headroom remains; or PODS-style update selection if the course accepts a different compute-efficiency contribution and profiling supports it.
5. Freeze a fresh development confirmation protocol only after that choice. Keep the original final split unopened until methods and selection rules are fixed.

## 9. Evaluation requirements and remaining work

### Evidence levels

| Level | Required evidence | Current status |
| --- | --- | --- |
| Functional | Budget/reveal correctness, reproducible source/config, existing tests | Fifty local tests previously passed; source-hash parity checked. |
| Mechanism | Same-state choices, eligibility/support, score margins, group sources | Current two diagnostics completed; broader oracle/margins remain. |
| Collection efficacy | Fresh prompt-disjoint confirmation, comparable token use, reliable endpoint | Not established. |
| Learning efficacy | Matched online training, held-out accuracy at equal total compute, independent run seeds | Not run for these candidate arms. |

Keep both raw verifier-mixed yield and adjudicated mathematical contrast. Report parse rate, truncation, corrected rewards, false credits/misses, prompt difficulty/coverage, discarded tokens, optimized tokens, update frequency, GPU time, and peak memory. A parseable-only endpoint may disproportionately exclude harder/longer problems; use it as a diagnostic rather than silently changing the training objective.

Bootstrap or other uncertainty analysis must respect prompt-level dependence. Five order permutations are not five independent datasets or training runs. Across online arms, hold the initial checkpoint, prompt pool/order policy, verifier, loss, optimizer, evaluation prompts and decoding fixed, then report any unavoidable variable-group weighting differences.

Inherited length-estimator gates include MAE ratio ≤0.90, at least three distinct fresh/continuation switches, switch fraction ≥0.10, median yield margin ≥0.08 groups/1,000 tokens and relative margin ≥10%. These are historical protocol choices, not automatically calibrated thresholds for a new probability predictor. Prespecify justified new gates before fresh confirmation; do not tune them to make the completed run pass.

### Action register

| Item | Status | Deliverable |
| --- | --- | --- |
| Re-run existing and added schedulers on one newly collected cache | Complete, exploratory | Colab collection and cross-fitted report |
| Diagnose scheduling changes and group metadata | Complete | Archived diagnostic JSON and replay case above |
| Check primary papers and author repositories | Complete for R1–R9 at the stated depth | Research map and exact code pointers |
| Obtain historical raw cache/audit/provenance | Optional for new-run comparison; needed for historical reconstruction | Original run directory and audit files |
| Persist the full new raw cache outside the temporary runtime | Verify download | Original `replay.zip`, including raw completions and report |
| Adjudicate changed/ambiguous groups | All 84 targeted answers preliminarily reviewed; two policy cases and independent team adjudication pending | Row labels, rationale, reviewer disagreements, whole-group corrections |
| Headroom and all-action score-margin analysis | Three clairvoyant diagnostic rules and relaxed bounds complete; exhaustive feasible optimization and broader margins remain open | Same-budget headroom and boundary plots; see follow-up note |
| Select one next method and freeze its hypothesis | Open, team decision | One-page protocol with comparator, budget, split, and stop rule |
| Verify TA scope and actual deadline | Open | Whether replay evidence suffices and which anchor paper is approved |
| Fresh confirmation and, if required, online training | Not started | Reproducible results with appropriate uncertainty |
| Final report and presentation | Open | Figures, limitations, code revisions, reproducibility appendix |

Course requirements recorded in `PROJECT_CONTEXT.md` include a 5–6 page LaTeX paper summary and a 15-minute presentation plus 5-minute Q&A, and improvement/application with empirical evidence. Treat these as repository-recorded requirements until the team confirms them against the current rubric/TA guidance. Replay alone cannot substantiate improved training accuracy.

## 10. Artifacts, reproduction, and update template

The diagnostic record is [evidence/2026-11-19-colab-diagnostics.json](evidence/2026-11-19-colab-diagnostics.json). The archived Colab analysis cells are [evidence/2026-11-19-colab-diagnostic-cells.py](evidence/2026-11-19-colab-diagnostic-cells.py). They read the existing dated runtime directory and do not generate answers or train a model. The aggregate record was extracted from the live notebook output. The follow-up exported all 960 metadata records, the report, and 84 selected full answers; this was the data available during the initial analysis. Both complete raw caches were subsequently obtained and validated; see [cross-cache reproduction](cross-cache-replay-results.md).

For a new complete cache, reproduce the development comparison from the repository root with a fresh output directory:

```bash
python3 -B analyze_replay_strategies.py \
  --rollouts PATH_TO_NEW_CACHE/rollouts.jsonl \
  --output-dir artifacts/replay-strategies.development-NEW
```

`replay.zip` was created before the new diagnostic cells were added; its original contents should not be assumed to contain the later `diagnostics-summary.json`. The archived JSON here preserves those later outputs. Do not rerun the collection cell merely to regenerate a summary.

For each next experiment, append:

```markdown
### Experiment ID / date
- Hypothesis and mechanism:
- Change from reference; unchanged components:
- Source commit and file hashes:
- Model/checkpoint, verifier version and split/cache digests:
- Training/calibration/evaluation prompts and leakage checks:
- Seeds, generation cap, action set, token and GPU-time limits:
- Primary endpoint, comparator, uncertainty unit and stop rule:
- Prediction/support and same-state decision diagnostics:
- Raw, parseable-negative and adjudicated group results:
- Generated / discarded / optimized tokens; time and memory:
- Accuracy results, if actual learning was run:
- Interpretation, failed checks, known limitations and next decision:
- Links to raw artifacts and external references:
```

**Review status:** source interpretations, implementation and experimental conclusions require team review. Reading an external repository does not reproduce its published results.

[R1]: https://arxiv.org/abs/2402.03300
[R2]: https://arxiv.org/abs/2504.13818
[R3]: https://arxiv.org/abs/2602.01601
[R4]: https://arxiv.org/abs/2503.14476
[R5]: https://proceedings.mlr.press/v306/li26v.html
[R6]: https://arxiv.org/abs/2605.08441
[R7]: https://arxiv.org/abs/2503.20783
[R8]: https://github.com/huggingface/Math-Verify
[R9]: https://arxiv.org/abs/2509.25808
