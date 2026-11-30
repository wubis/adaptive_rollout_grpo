# Learning utility and compute allocation: source review

Reviewed November 30, 2026. This is a research decision record, not an executed learning experiment or a frozen GPU protocol. Existing negative and inconclusive results remain in [experiments.md](experiments.md).

## Decision

First establish a meaningful **breadth-versus-depth learning comparison: fixed 4, 8 and 16 answers per question at matched cumulative compute**. Then test pre-generation allocation using measured gradient variability and expected token cost against the strongest fixed control. Stop tuning first-mix/early-abandonment rules on the same sixty questions.

This ordering follows two gaps in the current evidence. First, 51/60 historical and 54/60 Colab questions already produce mixed groups within eight recorded answers. DEV-006 fails its primary savings margins. Second, the original four-update fixed-eight pilot starts and ends at 8/8 on its small greedy evaluation. It establishes execution, not an informative accuracy comparison. Neither finding establishes that adaptive allocation cannot help during training.

The immediate implementation target is a common learner with explicit group weighting and compute instrumentation. No allocator is promoted here. The existing fixed-eight learner and scorer remain reference implementations.

## What the primary sources actually support

### Gradient variance and token cost: closest existing mechanism

[DUET v2](https://arxiv.org/html/2605.08441v2) allocates by a cost-weighted Neyman rule, `n_q ∝ sigma_q / sqrt(expected_length_q)`, and separately controls within-answer stopping. Its online surrogate uses previous appearances in a multi-pass training corpus. This is materially different from minimizing uncertainty about a Bernoulli success rate. A frozen-policy cache cannot reproduce changing-policy adaptation.

The inspected [allocator](https://github.com/Haoyu-Hu/DUET/blob/db764bfed716733da7f12838dde85c8423058d57/src/duet/duet_allocator.py) implements that square-root cost dependence; `budget_used` is a sum of predicted lengths, not an actual-token ledger. Integer rounding and inference integration still need auditing. The inspected surrogate module is a clipped ridge predictor; the full online trainer was not audited. The README distinguishes its newer vLLM V1 branch from the V0 paper-replication branch and lists eight H100s for full replication. This is not a drop-in Colab experiment.

Allocation and answer stopping must be ablated separately. The paper explicitly measures residual bias from group-normalized advantages and aborts; importance weighting alone does not prove unbiasedness for our current GRPO loss. A gradient/cost allocator would be a reproduction or adaptation of prior work, not a new contribution by itself.

### Strong allocator reference with important prerequisites

[VIP v3](https://arxiv.org/html/2602.01601v3) analyzes variance for Dr.GRPO/RLOO estimators. Its [allocation code](https://github.com/HieuNT91/VIP/blob/f7bd18915467f50a0d8565b4f16afaef0741a96f/src/vip/allocation/bernoulli_allocation.py) minimizes `sum(p*(1-p)/n)` under a rollout-count constraint. Its README recommends roughly fifteen warm-up gradient steps, success-history initialization and a lower allocation bound of at least four. Those conditions differ from a cold-start, four-step pilot.

Our DEV-002 posterior-variance/Brier objective was not this policy-gradient objective. VIP's theorem also cannot simply be attached to standard-deviation-normalized GRPO. Use a matched RLOO/Dr.GRPO fixed baseline if reproducing the theoretical setting; treat transfer to the current loss as a separate empirical experiment. Token-cost weighting is another adaptation, with DUET as close prior art.

### Breadth versus depth is a missing control

[U-Statistics-Powered LLM Reasoning v1](https://arxiv.org/html/2611.33064v1) decomposes RLOO gradient MSE at fixed response count `N=B*G` into `(c1*G + c2 + c3/(G-1))/N`. Its preferred group size depends on between-prompt and within-prompt gradient variability, not just reward mixing. It uses independent estimation rollouts, finite-group bias correction and a pessimistic rule penalizing estimation uncertainty.

The [associated implementation](https://github.com/Gsj49/U-Statistics-Powered-Reasoning/tree/0ca24c55117864228bb28bef9e72d1660acbb1d8) contains streaming moments, grouped jackknife and a VERL sampler. The selection interface and part of the estimator were inspected; training and numerical reproduction were not run. It is a recent preprint, not independent confirmation of performance. It also needs score gradients absent from our caches, and fixed response count does not mean fixed generated-token or wall-clock cost. Its exact result is for RLOO, not our current standardized, response-mean loss.

This motivates fixed-4/8/16 controls before a more complicated adaptive rule. A projected-gradient proxy or token-cost extension would require its own validation and would not inherit the full-gradient theorem.

### Loss and selection can change the target

[Dr.GRPO](https://arxiv.org/html/2503.20783v2), with its [official implementation](https://github.com/sail-sg/understand-r1-zero), identifies response-length and group-standard-deviation normalization effects. Our `fixed8.group_advantages` divides by group standard deviation; `smoke_fixed8.update_policy` averages each response's token losses. These are relevant ingredients, not evidence that changing the loss will improve this model. Any loss change needs its own common baseline and step-scale calibration.

[PAIR v1](https://arxiv.org/html/2608.11368v1) analyzes pairwise inclusion correction for prefix-conditioned selection. Its exact target excludes reward standardization and active PPO clipping. Deterministically retaining groups after observing their rewards is a data-selection choice, not a generally unbiased policy-gradient estimator. This is another reason to begin with allocations fixed from previous history and fresh, on-policy responses rather than silently training on selectively retained cache answers.

### Additional approaches checked, but not selected first

[CoBA-RL](https://arxiv.org/html/2602.03048v3), [allocator source](https://github.com/Within-yao/CoBA-RL/blob/3baa16ffd2d0fec434fdd9bc7a85a9db11a07156/recipe/coba_rl/budget_allocators.py), combines diminishing value with a capability-dependent Beta density and sliding training history. This density is a capability preference, not a Bayesian posterior uncertainty. Its dynamic claim needs multiple policy checkpoints.

[XRPO](https://arxiv.org/abs/2510.06672), [policy source](https://github.com/UIUC-MLSys/XRPO/blob/0b4070b694bcceff8fba5b7f56ab920064e7bc5a/verl/trainer/ppo/rollout_policy/explore_exploit_rollout_policy.py), combines Student-t interval-reduction allocation with an exploration bonus, solved-example seeding and novelty-based advantage shaping. Published full-method gains cannot be assigned to allocation alone. Seeding also adds input-token and retrieval cost.

[Knapsack RL](https://proceedings.mlr.press/v306/li26v.html) already formulates heterogeneous rollout allocation as value versus compute cost. Its abstract was checked, not its optimizer implementation. A cost-aware knapsack/DP formulation alone is therefore insufficient as a novelty claim.

## Next experiment: design requirements before GPU execution

The next study should test whether moving compute between question breadth and response depth improves **held-out development accuracy**, before attributing gains to adaptive allocation. The following are requirements for its execution protocol, not permission to launch an unspecified run:

1. Implement one learner accepting explicit group sizes. On identical eight-answer inputs, require fixed-eight numerical parity. Declare prompt weighting: `1/B * sum_q (1/n_q * sum_j loss_qj)` preserves equal prompt weight; averaging all responses instead changes prompt weights when group sizes differ. Declare token and advantage normalization separately.
2. Preserve the current loss for the initial fixed-size comparison. If adding RLOO/Dr.GRPO for variance-based methods, first establish a separate common fixed baseline. Do not change scorer, precision, loss, prompt template and allocator together and call the result an allocation gain.
3. Freeze fresh training/development manifests excluding all inspected questions and reserved final data. Use a predeclared, non-ceiling development task population. Do not select evaluation questions after observing which ones the model gets wrong. Independent scorer adjudication is still required before promotion.
4. Compare fixed 4/8/16 using the same initialization, data-sampling distribution and common training path. Different group sizes imply different breadth or update counts; record these explicitly. Evaluate at predeclared cumulative generated-token checkpoints, with actual-spend tolerances and paired initialization seeds. Include input tokens, optimized tokens, wall time, evaluation cost and peak memory separately.
5. Preflight one representative generation/update and gradient-statistic pass on the actual available GPU before fixing the full resource envelope. The old FP32 learner's approximately 27.1 GiB A100 peak does not fit a 16 GiB T4. Any feasible precision/adapter change must be common to every arm and receive a new baseline check. Do not run an old notebook's full pipeline.
6. Freeze numerical support, accuracy/compute margins, confidence procedure, seed count and token/time ceilings after resource preflight but before comparative outcomes. A small underpowered pilot remains inconclusive. No threshold reductions, sample replenishment or best-checkpoint selection after results.

Only after this comparison and scorer checks should a pre-generation gradient/cost allocator compete with the **best fixed control**, retaining fixed-eight as the original reference. Log estimation/warm-up overhead and compare measured gradients against a separate reference sample. A shuffled-priority control can then test whether useful ordering, rather than merely variable counts, explains a gain. Defer prefix aborts, suffix recovery and advantage shaping until their effects can be isolated.

## Verification scope

Search covered public GitHub repositories and primary papers on arXiv and PMLR. Direct Google Scholar retrieval failed; this is not an exhaustive Scholar or citation-network review. Repository reads used the pinned commits linked above. Source inspection is not a reproduction of published accuracy or speedups. No new generation, training or final-data evaluation was performed for this review. Detailed source metadata remains under ignored `artifacts/`; only this concise research record belongs in the repository.
