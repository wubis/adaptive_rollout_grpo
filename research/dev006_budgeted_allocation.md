# DEV-006 design: budget-aware continuation with full-eight groups

Design date: November 30, 2026. **Pre-execution CPU protocol.** The machine-readable design is [dev006_budgeted_allocation.json](dev006_budgeted_allocation.json). This is a development screen, not permission to launch a GPU run or a claim of improved learning. DEV-001–005 code, raw data and negative/inconclusive conclusions remain intact.

## Question and changed component

Can a controller assemble **four mixed groups, each containing eight sampled answers**, using fewer actual generated tokens by accounting for its remaining budget and fresh-question pool? Each answer ends at EOS or the shared 384-token cap; a truncated answer is still charged and retains its recorded grade.

Generate two answers initially. For a uniform group, choose either another pair on the same question or abandoning it and probing a fresh question. A mixed prefix must reach eight before it can be retained. This makes the target batch shape identical across the principal controls; a two-answer contrast does not count as an eight-answer learning group.

The candidate changes the **stopping/allocation decision**. It does not extend truncated text, change the scorer, fit a per-question length regressor, alter advantages, or revise a completed experiment. DEV-004 remains an independent inconclusive result.

This differs from the earlier immediate `q/C` rule, which closed at first mix. Here, reaching a mixed prefix still incurs completion cost before contributing to the target. The hypothesis is that the remaining budget and this future completion cost can change which uniform groups deserve further sampling. Success is uncertain; earlier cost-only oracle headroom does not transfer automatically to this different retention contract.

## Matched controls and literature

1. **Full-eight filtering:** generate eight answers for each fresh question; retain mixed groups and charge discarded uniform groups. This is a filtering collection control. It is not the original unfiltered fixed-8 trainer and is not the full DAPO recipe.
2. **SARA step-two control:** Beta(1,1), probe two, increments of two, horizon eight, commit floor eight, no history warm-start. Abandon a uniform prefix if its probability of mixing by eight is strictly below 0.45; retain mixed groups only after eight answers. With this prior the uniform-prefix probability is `(8-n)/9`.
3. **Budget lookahead, the sole candidate:** the same probe, increments, prior, horizon and retention contract; choose continuation versus a fresh question using the finite-budget calculation below.
4. **Global-cost lookahead ablation:** the same calculation with one fitting-only global pair-cost estimate. This tests whether conditional token-cost estimates actually change decisions or savings; it is not a parameter sweep.

[SARA Appendix D](https://arxiv.org/html/2607.26253v1) specifies a default probe of two and commit floor eight, with single-answer continuation and batched active prompts. The step-two, single-active-question control here is an explicit serial adaptation for matched replay, **not a reproduction of its reported training or throughput results**. [AdaRoll-GRPO](https://arxiv.org/html/2610.37429v1) motivates finite-horizon allocation using terminal training utility. The proposed token-cost renewal approximation is not its full multi-prompt Bayes-adaptive MDP, and no optimality or novelty claim follows from using dynamic programming.

The original fixed-8 learner remains the eventual learning reference. A later learning comparison must distinguish gains from filtering uniform groups from gains attributable to the new allocator.

## Inputs, fitting and isolation

Use only the two already inspected 60-question calibration caches, separately: the historical `replay.VgSpgmeu` A100 cache and the existing L4 cache. Their hashes, common config and existing partial-review identity are fixed in the JSON. This is development replay, not independent confirmation.

Sort prompt IDs lexicographically, shuffle once with `Random(307)`, and assign fold `i` by `shuffled[i::5]`. Fit costs on the other 48 questions and evaluate on the fold's 12 questions. Use identical folds across caches and shared evaluation orders from seeds 53/59/61/67/71. Keep all answers for one question together. Use only indices 0–7; no future held-out answers or inspected scorer-validation answers become prediction targets.

At observed state `(n,s)`, fit the mean token cost of the next pair from fitting-question prefixes only. Require six distinct questions, falling back from exact state to `(n, uniform outcome or mixed)`, then count, then all continuation states. If even the last pool lacks support, stop the screen. Fresh cost is the fitting mean first-pair cost. The ablation uses the mean of each fitting question's mean consecutive-pair cost. Do not read an evaluation continuation's length or reward before reserving its action.

Recorded `final-answer-v2` labels drive all selection and fitting. Existing clear/optimistic Colab review scenarios annotate **fixed trajectories and retained groups only**; they never enter dispatch, resurrect discarded groups, or transfer to A100 answer texts. v3 remains an unadopted candidate. Known scoring limitations constrain interpretation of all new results.

Exclude every legacy assigned/reserved question from future fresh learning or confirmation splits. Legacy reserved replay is ineligible for fresh confirmation. No reserved responses are collected, fitted or evaluated in this study; MATH-500 remains unqueried.

## Candidate calculation

The state contains remaining token bins `b`, remaining fresh questions `k`, groups still needed `g`, and active-question counts `(n,s)`. One bin is 64 tokens. Convert a fitting mean pair cost to `max(1, ceil(cost/64))` bins. Use `floor(actual_remaining_tokens/64)` for decisions. Costs are point estimates and are not conditioned on the next modeled reward outcome; this approximation and reward/length correlation are limitations to report.

For a continuation, successes in the next pair follow Beta-Binomial(2, `s+1`, `n-s+1`). A fresh pair resets to Beta(1,1), giving probabilities 1/3 each for zero, one or two successes. Each planning action reduces budget by its modeled cost. Fresh actions also decrement `k`. At eight answers, decrement `g` only for a mixed group, close the question, and return to the fresh-question state. Uniform full-eight groups are discarded with their cost charged.

The value function is the modeled probability of reaching `g=0` before the budget or fresh pool is exhausted. Its boundary value is one when `g=0`, and zero when no feasible path remains. At a uniform active prefix, compare expected continuation value with abandoning and taking a fresh pair. At a mixed prefix, continue to eight; no early commit or voluntary abandonment is allowed. At `k=0`, only continuation or stopping remains. There is no return to an abandoned question.

Only actions whose worst-case reservation fits are feasible: 768 actual tokens for a pair, or 3,072 for the full-eight control. A zero-value state stops. Track expected remaining modeled token cost alongside attainment probability: action cost is its rounded bin cost plus the probability-weighted successor costs; terminal costs are zero. For positive attainment probabilities within `1e-12`, prefer lower expected remaining modeled cost, then continuation. Use float64 arithmetic and verify small states against exhaustive enumeration. This solves the stated restricted model, not a globally optimal variable-cost scheduler.

## Budget and endpoints

Each evaluation fold/order/arm targets four mixed full-eight groups. Run ceilings are 8,192 / 12,288 / **16,384 tokens**; only the full ceiling determines the gate. Stop at the target, inability to reserve the next action, or stream exhaustion with no active continuation. Charge every revealed token, including discarded and unfinished groups. Record reservations, actual debits, unused allowance and stop reason. Do not add questions or use answer indices 8–15 to refill a failed stream.

The primary endpoint is **joint target attainment and actual tokens to the same four-group target**. Compare token cost only where both arms reach it; never silently discard target failures or interpret a cheap incomplete batch as a saving. Report conditional common-success costs alongside all completion outcomes.

For each cache/comparator, at full ceiling require:

- At least 20 of the 25 fold/order pairs reach the target in both arms.
- Candidate target attainment count is no lower than either principal control.
- Median paired saving `1 - candidate_tokens/control_tokens` is at least **10%** against both full-eight filtering and SARA step-two.
- At least four of five order seeds have nonnegative total-token savings on their common-success folds; each included seed needs at least three such folds.
- At least three distinct observed uniform `(n,s)` decision states change versus SARA. Repeated visits at different budgets or seeds do not inflate this count.
- Neither Colab partial-review scenario reverses the candidate's ordering in attained-group yield per actual token on the same fixed actions. Do not simulate corrected-label stopping or claim a newly audited scorer.

Missing support is **inconclusive**. Adequate common-success support with a failed improvement or decision margin stops this candidate. An attainment-count loss is a failure, not an excuse to compare only successful runs. Do not tune priors, thresholds, bin size, target size or cost pools after results. Report every checkpoint and per-cache result. Orders reuse the same questions and are not independent replications.

Also report discarded/retained answers, common-success coverage, question coverage, all-correct/all-fail abandonment, source identities, planning time/memory and differences from the global-cost ablation. If the ablation is identical, do not attribute any gain to conditional cost modeling.

The **whole CPU screen**, including cost fitting and planning for both caches and all checkpoints, has a 600-second external wall limit. New model tokens: **0**. Optimizer updates: **0**. GPU allocations: **0**. Identity, leakage, accounting or timeout failure stops the run and preserves outputs; no overwrite or automatic resume.

## Execution gate and next direction

Before executing, implement the method, controls and evaluator, then freeze their source/test hashes and exact commands. Required checks include exhaustive small-state values, finite-pool/target boundaries, unseen-future isolation, fold isolation, fixed-eight retention, reservations/debits and immutable source data. Use an explicit package list for any later Colab notebook; include new modules and verify their hashes. Run individual cells through the existing controller.

Commands fixed before execution:

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_budgeted_allocation.py' -v
.venv/bin/python -B research/run_budgeted_allocation.py \
  --input-root artifacts/inputs \
  --output-dir artifacts/dev006-budgeted-allocation-v1
```

The runner seals protocol/source/test hashes before loading responses, then supervises a separate worker for the whole 600-second ceiling. It refuses an existing output directory, unexpected protocol/source identities or output outside `artifacts/`. The worker records reserve/completion/group events incrementally. A timeout preserves that log and does not refund an outstanding reservation or authorize a repeat. Detailed generated results remain private; only concise outcomes belong in this research record.

A numerical pass is **hold for scorer audit and GPU readiness**, not promotion or automatic training authorization. Independent scorer adjudication remains pending. Allocation implementation can proceed while measurement work continues.

The next stage, if warranted, is a separately frozen **actual-learning development pilot**. Its question is whether accuracy can be preserved while reducing actual generation tokens and end-to-end GPU time. Plan an unfiltered fixed-8 reference, the strongest matched collection control from this screen and the candidate, with identical initialization, data order, sampling, scorer, optimizer and per-prompt loss weighting. Do not call a cache replay an on-policy training result.

That GPU protocol is **not execution-ready**: it still needs a fresh training/validation manifest, package/source seals, live hardware/allowance, an actual sampler accepting requested counts, a same-eight-answer loss/update parity check and a measured memory/throughput preflight. The existing full-FP32 learner peaked at 27.10 GiB on A100; changing precision or adapters requires a common configuration and remeasured baseline. Generating eight answers and retaining only two saves no physical generation.

Use a fixed **64-question new development validation set** for a bounded learning pilot, with Levels 3/4/5 counts 16/24/24 and no overlap with any prior assigned or reserved questions. Sampling must be outcome-independent, and its IDs/text hashes frozen before generation. Do not replace questions if the starting model is at ceiling: record that endpoint as uninformative. Freeze actual training/evaluation token ceilings, GPU wall/allowance limits, seeds and stop criteria after preflight and before pilot outcomes. The candidate may advance from a pilot only as a development signal; 64 questions cannot establish a two-percentage-point non-inferiority claim. A later accuracy-preservation claim requires a separate adequately powered, untouched confirmation design and uncertainty bounds. No reserved final evaluation is scheduled by this design.

If the CPU screen fails, preserve its negative/inconclusive result and do not start a larger lookahead training run. If it passes but the scorer or physical throughput fails, resolve that limitation in a new version or stop. DEV-004 is not retrospectively expanded and earlier results are not rolled back.

## Executed outcome — November 30, 2026

**Decision: stop this candidate on both caches.** The frozen protocol SHA256 is `edc4f03d7356541e9019a777771edeed0b40c35d754c7c2f7934a4a1fbf769b5`; method SHA256 is `88b8285df040c05ebcce607adfcffe488c56a73314012661b1b690a0d5e2b261`. No settings or source changed after execution. All 25 full-ceiling pairs reach four mixed full-eight groups for the candidate and each principal control, so the common-success support floor is met. Median paired token savings against full-eight filtering are **−0.68% A100 / 0% L4**; against SARA step-two they are **0% / 0%**. Both caches fail the required 10% savings margins. Changed uniform `(n,s)` states number only two/one, below the required three.

For the primary 16,384 ceiling, total replay tokens across 25 fold/order pairs are:

- A100: full-eight filtering **250,156**, SARA **265,605**, candidate **270,359**, global-cost ablation **264,119**. The ablation reaches the target in 24/25 pairs; the other arms reach 25/25.
- L4: full-eight filtering **228,707**, SARA **236,121**, candidate **235,750**, global-cost ablation **236,121**. Every arm reaches 25/25.

Thus the candidate spends 20,203/7,043 more aggregate tokens than full-eight filtering on A100/L4. Median paired savings and aggregate cost ratios differ; neither establishes an improvement here. Nonnegative common-success order totals are 1/5 and 2/5 against full-eight filtering, and 2/5 and 4/5 against SARA, for A100/L4 respectively.

All declared checkpoints follow. Each sequence is **full-eight filtering / SARA / candidate / global-cost ablation**; token totals repeat development questions over five order seeds and are not new generation or independent observations.

- A100 at 8,192: target attainment **1/4/0/0** out of 25; tokens **158,847/193,844/0/0**.
- A100 at 12,288: attainment **20/18/22/19**; tokens **237,756/256,186/252,095/224,889**.
- A100 at 16,384: attainment **25/25/25/24**; tokens **250,156/265,605/270,359/264,119**.
- L4 at 8,192: attainment **0/3/0/0**; tokens **159,246/190,797/0/0**.
- L4 at 12,288: attainment **24/23/25/24**; tokens **226,704/234,352/230,040/227,684**.
- L4 at 16,384: attainment **25/25/25/25**; tokens **228,707/236,121/235,750/236,121**.

At the lowest ceiling, the point-cost model assigns zero probability to attaining the four-group target and stops without sampling. The controls sometimes succeed, showing a limitation of this cost/terminal-utility approximation. **Zero spend with zero attained groups is not a saving.** The candidate's higher attainment at the middle checkpoint is a secondary development observation; it does not override the frozen primary-ceiling failure. Target size, ceilings and thresholds remain unchanged.

**Scoring sensitivity.** At the primary L4 endpoint, clear/optimistic partial corrections reduce retained mixed group-occurrences from 100 to 94/90 in each principal arm. Actual actions, costs and retention decisions remain fixed; no groups are resurrected and no ranking reversal is observed. Full review coverage is only one filtering group and zero candidate/SARA groups out of 100 retained group-occurrences. This cannot validate the scorer or support a learning claim.

**Failure diagnosis, not another tuned variant.** Conditional/global-cost action traces differ in 17/75 A100 and 11/75 L4 runs, so cost modeling has an effect, but not a useful primary gain. On the candidate's primary selected pairs, post-hoc conditional/global cost MAE is 147.07/146.11 tokens A100 and 150.02/150.74 L4. These are action-weighted diagnostics with repeated questions, not prespecified prediction endpoints. Of 50/27 abandoned uniform group-occurrences, 27/15 would become mixed by eight under the recorded future labels. That counterfactual was inspected only after trajectories were fixed and never enters dispatch.

Across each cache's first eight answers per question, 51/60 A100 and 54/60 L4 groups are already mixed under recorded labels. Uniform questions account for 15.06%/11.21% of those complete-prefix tokens. These descriptive values help explain the small opportunity and cost of premature abandonment in this population; they are not a universal savings bound or independently adjudicated contrast counts.

**Validation and consumption.** The externally supervised screen completed in **9.67 seconds** against 600, with peak worker RSS **95.83 MiB**. New model tokens, optimizer updates and GPU allocations are all **zero**. All 151 tests pass, including 14 new probability/planning, isolation, accounting, review and supervisor tests. Post-run validation reconciles all **600 runs / 6,805 actions**, every reservation and debit, full-eight retention, fitting/evaluation separation, review-independent dispatch, and unchanged source/input hashes. Existing baseline/training/scorer and DEV-004 files remain unchanged. Private summary SHA256: `7d77ef27d728a876cd8843f745eaa7d517423476c0495f8c779169a15cb43975`; source-freeze SHA256: `13cc66ac35982c31fd9d51bc2ae1d666d878f00bc7cba1de4c6680f7e0d20c3f`. Detailed reports, traces, events and validation exports remain under ignored `artifacts/`.

**Next decision.** Do not run larger GPU training for this fixed lookahead rule or retune it on these outcomes. The results narrow the remaining issues to unreliable cost/attainment modeling, the value of partially completed useful batches, scoring quality and policy-dependent learning utility. A successor needs a new hypothesis and protocol; it cannot claim confirmation on these inspected questions. Baseline learner integration and independent scoring work can continue separately. Actual accuracy-per-compute improvement remains unestablished.
