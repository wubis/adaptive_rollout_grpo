# Allocation methods and next hypotheses

Updated November 30, 2026. Executed experiments are in [experiments.md](experiments.md); implementation and evaluation procedures are in [workflow.md](workflow.md). The [learning-utility source review](learning_utility_review.md) records the latest paper/code checks and the next learning controls.

## Research question

The original controller optimizes next-chunk mixed-group probability per token and closes a question at first mix. A better length estimate helps only if it changes ranking; the objective assigns no additional value to samples for an already-mixed group.

The alternative question is the marginal learning value of another sample. Reward variance, uncertainty about success probability and policy-gradient variance are different quantities. A proxy must ultimately be tested through learning outcomes. Allocation research and measurement work proceed in parallel; neither replaces the other.

## Relevant mechanisms

| Method | Mechanism | Adaptation and evidence needed |
| --- | --- | --- |
| [XRPO](https://proceedings.mlr.press/v306/bamba26b.html), [code](https://github.com/UIUC-MLSys/XRPO) | Uncertainty-driven allocation, plus separate seeding and advantage modifications. | Isolate allocation under the same loss/data. The current Bayesian prototype is an inspired adaptation, not full XRPO or a demonstrated GRPO variance optimum. |
| [CoBA-RL](https://arxiv.org/html/2602.03048v3), [code](https://github.com/Within-yao/CoBA-RL) | Capability-dependent preference and diminishing marginal value, allocated by a heap. | Compare static/dynamic weights. A fixed-policy cache cannot validate changing model capability. Token-cost normalization is an additional adaptation. |
| [ARRoL](https://aclanthology.org/2026.acl-long.632/), [code](https://github.com/Hsu1023/ARRoL) | Partial-generation quality prediction, pruning and re-batching. | Requires prefix features, predictor cost and generation/backend integration. Completed-answer metadata cannot reproduce pruning throughput or training effects. |

VIP and Knapsack RL remain references for variance-informed and value/cost allocation in the original context. Math-Verify supplies scoring infrastructure. Reading implementations does not reproduce their published results.

**DEV-017 implementation update, December 6:** the CoBA decision kernel and four
simple probe-reusing controls are now implemented behind a reward-only interface.
The current-probe CoBA input is an explicit adaptation, not the original history
estimator or a reproduction of its training results. See [method review](dev017_literature_methods.md),
[design](dev017_allocation_design.md) and [CPU readiness/handoff](dev017_allocation_readiness.md).
The earlier section B proposal below is retained as historical context. The
subsequently approved [15-trajectory arithmetic learning comparison](dev017_allocation_results.md)
completed at exactly matched training-token spend. No non-fixed arm met its
registered improvement criterion. This is a scoped one-action result, not a
general rejection of adaptive allocation. No new Bayesian/token-aware extension
is established.

## A. Batch-first uncertainty — implemented

Probe every question, retain mixed groups, then rank extras by expected posterior-variance reduction per pooled expected token. With `a=successes+1`, `b=failures+1`, `s=a+b`, variance is `ab/[s²(s+1)]`; expected reduction after `m` observations is variance times `m/(s+m)`.

This avoids treating 0/4 or 4/4 as certainty, but complementary outcomes have equal uncertainty. It does not directly optimize learning value or prefer difficult questions asymmetrically. The executed screen allocates up to 12 answers and hides four as prediction targets.

**Finding:** allocation changes, but the final prediction advantage reverses across caches and depends on budget/checkpoint and scoring scenarios. No robust improvement or online learning gain is established.

## B. Capability-weighted marginal allocation — proposed

CoBA-RL combines a saturation term with a capability-dependent Beta preference density:

`V(B,p) = (1-exp(-B*p*(1-p)/tau)) * Density(p; alpha_t, beta_t)`.

This was initially a proposal; DEV-017 now implements the decision-kernel port described above. A learning experiment must still freeze the observable capability estimate, its effect on priority and parameters before evaluation. Compare static versus dynamic weights, with round-robin/random controls in the same environment. Treat token-cost adaptation separately; it does not inherit an equal-cost greedy optimality claim.

A static cache can verify allocation mechanics and history isolation. Dynamic capability claims need checkpoints and actual training.

## C. Prefix pruning — deferred

The cache has completed answers and token IDs, not a trained partial-quality head or the inference state needed for faithful pruning. A future study must budget predictor training/inference, selection effects, generation throughput and accuracy. This is a larger change than completed-chunk allocation.

## Next decision

DEV-003 below implements one change from the diagnosis, with matched controls and a fixed protocol. Its failed screen should not be tuned repeatedly on the same 60 questions. Reserve new questions for the next mechanism and independent confirmation.

## November 29, 2026: DEV-003 selection before execution

The next bounded screen targets the documented amplification of unparseable negatives. It changes the acquisition objective, rather than fitting another length regressor or minimizing success-probability Brier.

| Candidate | Connection to observed failure | Decision for this screen |
| --- | --- | --- |
| Three-category posterior contrast probability | Binary rewards merge explicit wrong answers with extraction failures. Predict a next-chunk group containing a credited answer and a parseable incorrect answer. | Implement one fixed rule, with binary collapse as an ablation. This is a metadata proxy, not independently established mathematical contrast. |
| VIP-style allocation | Directly targets a gradient-variance surrogate; requires success prediction and a compatible estimator. | Useful next comparator for training. Do not call the existing Bayesian uncertainty rule VIP or transfer VIP's guarantees to standard-deviation-normalized GRPO. |
| PODS subset selection | Reduces update work after generation; could complement allocation. | Defer combination: it changes the update sample and normalization, confounding the first allocation-only screen. |
| Capability-weighted allocation / all-fail exploration | Could recover later-success questions ignored by immediate first-mix yield. | Keep as a next hypothesis; dynamic capability needs policy checkpoints. |
| Selectively extend truncated responses | Addresses missing final answers at the 384-token cap. | Existing caches contain no suffixes. Requires new GPU collection and a separate cap/extension control. |

**Primary-source verification, November 29, 2026.**

- [VIP v2](https://arxiv.org/html/2602.01601v2): *Adaptive Rollout Allocation for Online Reinforcement Learning with Verifiable Rewards*. The [official allocation module](https://github.com/HieuNT91/VIP/blob/main/src/vip/allocation/bernoulli_allocation.py), blob `b504851e69c9848ef95637162ab517a34363e6ff`, includes a `sum(p*(1-p)/n)` objective, constrained optimization and discrete marginal-gain rounding. Its default resource is a rollout count; per-token adaptation needs its own accounting.
- [DeepSeekMath v3](https://arxiv.org/html/2402.03300v3): *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. GRPO's within-group reward normalization motivates distinguishing reward contrast from additional learning value. Keep estimator/loss changes separate from allocation.
- [PODS v5](https://arxiv.org/html/2504.13818v5): *Not All Rollouts are Useful: Down-Sampling Rollouts in LLM Reinforcement Learning*. The [official trainer](https://github.com/YixuanEvenXu/pods/blob/main/trainer/maxvargrpo_trainer.py), blob `3e44cc70854c0ffd575420479efb7495c75dfdf4`, sorts generated rewards, selects a high-variance subset, and then recomputes its advantages. It addresses update compute, not automatically generation-token savings.
- [SARA v1](https://arxiv.org/html/2607.26253v1): *Early Verdicts, Better Budgets: Sequential Adaptive Rollout Allocation for Compute-Efficient RLVR*. The original arXiv search record confirms the title and binary Beta-posterior/sequential-allocation mechanism. Full-text retrieval was unavailable during this verification; its full derivations and any official implementation were not independently rechecked. The binary posterior arm below is an ablation, **not a reproduction of SARA**.
- [Math-Verify](https://github.com/huggingface/Math-Verify) is the equivalence infrastructure. A parser status is an observed category, not calibrated confidence or adjudicated truth.

**Selected mechanism.** Use a fixed Dirichlet prior `(correct, incorrect, unparseable) = (1, 1/2, 1/2)`. Its collapse to success/failure is exactly Beta(1,1), so the binary ablation shares total prior strength. Compute the exact posterior-predictive probability that the observed prefix plus four more answers contains both correct and parseable-incorrect categories. Divide by the same cross-fitted pooled chunk cost used by the controls. Preserve raw binary first-mix closure, eligibility, dispatch width, reservations and prompt cap across arms. This isolates ranking; it does not implement rechecking or change training rewards.

The prior and protocol are fixed before results. No claim of novelty or GRPO variance optimality follows from this construction. The full pre-execution record is DEV-003 in [experiments.md](experiments.md).

**Executed decision: stop this fixed rule.** Parsed-contrast yield versus pooled changes by +4.93% on the historical cache and -6.34% on the Colab cache, below the required consistent +10% margin. The rule shifts optional work toward initially all-fail questions, but that displacement helps one cache and hurts the other. The binary posterior coincides with fresh-only on both caches, so posterior smoothing alone also fails to deliver a distinct useful allocation here. See the complete matched results and all checkpoints in [experiments.md](experiments.md).

**Next hypothesis — suffix recovery, not another prior sweep.** Both the 384-token cap and the absence of suffix data limit what the existing cache can answer. A small fresh paired-cap measurement can test whether unfinished original answers acquire correct, explicit conclusions at a lower marginal cost than restarting. This was proposed in the November 7 review but has not been executed; it is distinct from the old 192-versus-384 smoke comparison. Before collecting, fix a new development manifest, the common scorer, token accounting and stopping criteria. No reserved final questions or existing inspected questions should be used for that measurement.

**DEV-004 implementation and selection.** The mechanism is now implemented in `suffix_recovery.py`; [the frozen protocol](dev004_suffix_recovery.json) specifies twenty fresh development questions, exact coupled 384/1024-token views, a common 1536-additional-token ceiling and fixed-order extension/restart controls. The selected study measures the value of completing unfinished reasoning; it does not claim a novel inference backend or reuse the existing length-prediction estimator. Broad combinations with VIP, capability weighting or pruning remain deferred until this mechanism is measured, so their effects do not confound the first comparison.

The primary endpoint counts correct-answer recovery only from all-fail probes. All-correct responses becoming wrong cannot qualify. Require five all-fail eligible and five spend-comparable questions, a two-question recovery advantage and a 10% token-yield margin, with no substantial all-eligible reversal. Twenty questions may not supply that support; report inconclusive without post-outcome replenishment. The accompanying audit verifies source/data identities, covers all gate-critical views and separates short judgments from suffixes. The twenty-question study is now complete: 61,833 generated tokens and 1,177.91 collector seconds. Only three eligible all-fail and two spend-comparable questions were observed, below both support floors of five. Recorded extension/restart recoveries are 1/0 on the comparable population, below the required two-question advantage. The result is **inconclusive**; neither thresholds nor sample size were changed after outcomes. Preliminary paired-answer review also found extraction failures, so no method promotion or training comparison is justified. The next decision is to validate original-task extraction before a separately frozen larger efficacy study; independent adjudication remains pending.

**DEV-005 scorer decision.** A separately frozen v3 improved inspected fitting cases but failed prompt-disjoint development validation: both v2 and v3 have seven canonical-answer mismatches in 31 clear primary views on eight questions. No new false credits were observed; the required two-error/two-question improvement was absent. The candidate is rejected for adoption, with v2/default labels unchanged. Secondary improvement only extracts an incorrect polynomial and does not establish better correctness measurement. Independent adjudication and a separately specified broader requested-answer/normalization version are next; the inspected validation questions are now development data. See the frozen protocol and negative result in [experiments.md](experiments.md). No new GPU work or training was performed.

**DEV-006 — implemented and stopped.** [Budget-aware full-eight continuation](dev006_budgeted_allocation.md) changes the stopping calculation while keeping the retained group size at eight. It compares a finite-budget/fresh-pool lookahead against full-eight filtering and an explicitly matched SARA step-two control, with a global-cost ablation. The motivating difference is future completion cost and the probability of finishing a fixed useful batch, rather than another prior or per-question length-regression sweep.

All primary pairs reach the target, but median paired savings against filtering are −0.68%/0% on A100/L4, and 0%/0% against SARA, below both 10% margins. The candidate stops. Its deterministic cost model also assigns zero target probability at the lowest budget and samples nothing, despite occasional control successes. Middle-budget attainment improves descriptively, but is not the primary result and cannot justify changing the gates. Actual accuracy-per-compute improvement remains unestablished.

**Next direction.** Stop enlarging this fixed rule or sweeping its hyperparameters on the same 60 questions. The next hypothesis must explicitly address stochastic costs, partial-batch learning value or changing-policy utility, alongside scoring reliability. High recorded full-eight mixing (51/60 A100, 54/60 L4) and many useful-looking abandoned prefixes limit transfer of early-abandonment gains to this population. A new proposal needs separate preregistration and development evidence. Baseline learner integration and independent scorer work can proceed separately; the failed candidate is not advanced to GPU training. Earlier negative and inconclusive studies remain retained.

**Source-review decision, November 30.** Establish fixed-4/8/16 learning controls at matched cumulative compute before another adaptive rule. DUET already supplies the close gradient-variance/cost allocation mechanism; VIP needs warm-up/history and a compatible estimator. The recent U-statistics group-size method directly motivates the missing breadth/depth controls, but its RLOO theorem does not cover the current standardized GRPO loss. First implement one explicit-weighting learner and baseline parity, then freeze a fresh, bounded non-ceiling development comparison. A later gradient/cost adaptation must beat the best fixed control, include estimation overhead and pass scorer checks. See [the reviewed sources and execution prerequisites](learning_utility_review.md); no new training protocol or resource allocation is implied by this decision.

**DEV-007 executed decision.** The [common-learner control study](dev007_learning_controls.md) now completes actual T4 training with a separately frozen FP32 LoRA baseline. Fixed-4/8/16 score 34/34/35 of 64 after four updates each; their training tokens are 18,315/17,095/17,915. The two alternatives pass support/spend-comparability checks but fail improvement margins. Keep eight as the reference; no adaptive rule is promoted. The extension preserves the default eight-answer update and enables requested counts. Before allocation, independently audit scoring and establish a longer common warm-up, then measure gradient utility on separate estimation/reference samples. This remains a new hypothesis, not a demonstrated improvement; these questions are now development data.

**DEV-008 diagnostic and implementation.** [Scoring readiness and a longer fixed-eight reference](dev008_learning_signal.md) have a frozen selection/design, a fresh 40/64 manifest and a tested checkpointing runner. A staged non-independent model review found twelve missed correct answers among 43 clear targeted views; the original independent-readiness gate remains unmet and historical results remain unchanged. Subsequent DEV-009–011 execution is separately scoped diagnostic training with known scorer limitations, not a passed DEV-008 gate. A projected-gradient scatter proxy is not automatically variance of the standardized GRPO estimator; its definition, history staleness, independent reference fidelity and computation cost need validation before an adaptive 4/12 comparison. That future contrast still requires its own protocol.

**DEV-011 completed reference.** A separately scoped [memory-repaired fixed-eight diagnostic](dev011_memory_repair.md) completed twenty GPU updates on a fresh 40/64 split, with recorded scores 26→31→32/64 and six wins/zero losses at the terminal endpoint (p=0.015625). All 21 recovery snapshots and the full response archive were retrieved and checked. The result supports a usable learning reference, held for independent scoring and replication; it does not establish an allocation improvement. The gradient-utility controller and its actual adaptive-versus-fixed learning contrast remain unimplemented and untested. Prior failed replay candidates remain stopped.

**Next live-comparison design.** DEV-001/002/003/006 tested fixed-policy replay endpoints; their proxy results do not establish failed adaptive learning. The historical decisions and frozen results remain unchanged. The closest faithful next live family is unfiltered fixed-eight, full-eight filtering, SARA step-two and budget lookahead. [The existing collector simulator](../methods/budgeted_allocation.py) accepts a `reveal` callback: a new bridge can generate the requested two/eight answers from each arm's current policy, retain completion objects and old log-probabilities, and train on the selected full-eight groups. This is design work only: no new comparison is frozen, executed or promoted here.

Before comparative outputs, freeze a fresh prompt-disjoint training/development manifest excluding all prior assignments and reserved final data, common learner/scorer/initialization settings, seeds, token/time ceilings, numerical support and accuracy/compute gates. Preserve the original target-four collection semantics if using four retained groups per update. Stress generation and a real checkpointed update with **four retained groups** and representative long inputs on the actual GPU; DEV-011 verified a two-group stress and does not establish this four-group resource fit. Check bridge action/accounting parity before live collection, keep bounded supervisors and verified snapshots, and charge every probe, discarded/uniform/unfinished response and estimation pass. Compare actual generated/input/optimized tokens and elapsed GPU time; a common ceiling alone is not matched actual spend.

The other missing learning comparisons need distinct integration work. DEV-001/003 require their existing first-mix closure, chunk/cap rules and matched pooled controls, with variable-size groups through [the common updater](../smoke_fixed8.py); [the current memory wrapper](../memory_checkpointing.py) still calls its default eight-answer path. DEV-002 requires [its probe-all, actual-token-budget, cap-twelve environment](../batch_allocation_replay.py) and random/round-robin controls. Replacing that action space with a fixed sixteen-response, two-question allocation can collapse to fixed-eight and would not faithfully test the original uncertainty rule. A gradient-utility controller remains a separate, undefined comparison.

Independent original-task scoring is required for mathematical-accuracy conclusions and method promotion. Separately scoped GPU diagnostics may measure recorded rewards with those limitations explicit while scoring work proceeds; they do not pass or relax DEV-008's original readiness gate. Register each new diagnostic before generation, report every arm and incomplete outcome, and retain the earlier negative and inconclusive studies.

**DEV-012 replication decision.** Both registered new fixed-eight seeds completed
twenty updates and changed 26→25/64, so the discovery run's 26→32 recorded gain
did not replicate. All checkpoints and raw outputs were recovered and reconciled;
the memory-safe infrastructure is usable. This is not a passed warm-up improvement
claim or evidence that an unexecuted adaptive allocator failed. Known scorer
limitations and the independent-review requirement remain unchanged. Do not
select the discovery seed as a winner or extend this completed repetition until
it becomes positive; any new live comparison follows its own registration.


**December 9 continuation — DEV-018.** The completed DEV-017 five-arm learning
comparison did not establish an allocation improvement on the qualified DEV-016
one-action task. Its mixed-priority arm used one pairwise decision, so it did not
test VIGOR's progressive two/four/eight/sixteen schedule. The [new frozen study](dev018_progressive_allocation.md)
compares that schedule with one selective extra probe for each initially uniform
group and Fixed8. It uses six paired seeds, a fresh disjoint manifest, exactly 64
training responses per update and unchanged learner/scorer. The primary contrast
is modification minus VIGOR; a hierarchical Fixed8 comparison follows only after
a primary pass. The completed comparison found selective-third minus VIGOR **+2.353pp**
(seed 95% CI **−1.209..+5.915**, p=0.1875), below the registered margin and
uncertainty gates. Its observed endpoint was below Fixed8. No method is promoted;
[the result record](dev018_results.md) distinguishes conditional question uncertainty
from training-seed evidence. Keep Fixed8 as the reference. The next step is a
separately labeled CPU mechanism audit of the retained records before defining a
new prospective hypothesis; do not add seeds to this completed study or reinterpret
its gate. No long-form improvement or novel general exploration claim follows.
