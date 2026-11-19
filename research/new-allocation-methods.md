# New allocation methods: a separate algorithm research track

Updated: 2026-11-19. **Implementation follow-up:** candidate A now has a working prototype and a recorded-label screen reproduced in Colab. See [batch-allocation-results.md](batch-allocation-results.md) for the executed protocol, differences from this initial design and numerical results. CoBA-RL and ARRoL remain unimplemented. The design below is retained to distinguish the original proposal from what was actually tested.

## Two parallel workstreams

| Track | Research question | Deliverable |
| --- | --- | --- |
| A: measurement | Can we trust the recorded rewards, comparisons, and compute accounting? | A versioned scoring contract, team-checked audit, and matched-cache comparisons. |
| B: allocation | What should the controller optimize, and where should another rollout go? | A specific allocator, matched controls, mechanism evidence, and eventually an online training comparison. |

Track B research and implementation can proceed while Track A is being reviewed. A final performance comparison needs a common frozen scorer, but the audit is not the entire improvement agenda. A corrected extractor alone does not demonstrate better rollout allocation.

Existing implementation and result locations are listed in [METHOD_INDEX.md](METHOD_INDEX.md). The previously tested `prefix_probability` and `shrinkage_cost` arms both reproduced pooled decisions. Token-cost is **not an established winner**: its small recorded-label advantage depends on scorer-sensitive groups, and partial corrections alter the ranking.

## Why reconsider the allocation objective?

The legacy replay ranks actions by the probability of obtaining a mixed group divided by estimated generation tokens. It closes a prompt as soon as a mixed group appears. As a result, it assigns no additional value to improving the estimate or gradient quality of an already-mixed group.

The saved run has 45/60 prompts mixed after their first four answers. The constrained cost oracle improves aggregate raw mixed-group yield by only about 1.39% on the recorded labels. A relaxed count bound also finds no additional groups from allowing continued prefixes. These are diagnostics on one small population and one proxy, not a theorem that adaptive allocation cannot help. They suggest that a more elaborate continuation-length predictor is a weak next investment. See [the audit/headroom note](scorer-audit-and-next-actions.md).

The substantive change to investigate is the **marginal training value of additional samples**, including samples for groups that are already mixed. Reward variance, uncertainty about a prompt's success rate, and actual gradient variance are different quantities. Any proxy for training value must eventually be tested against learning outcomes.

## Primary literature and official implementations

### 1. XRPO: uncertainty reduction rather than first-mix probability

[Paper, ICML 2026](https://proceedings.mlr.press/v306/bamba26b.html) · [Official code](https://github.com/UIUC-MLSys/XRPO) · [Allocator source](https://github.com/UIUC-MLSys/XRPO/blob/main/verl/trainer/ppo/rollout_policy/explore_exploit_rollout_policy.py)

XRPO allocates extra rollouts after an initial allocation by prioritizing uncertainty reduction. Its official `_statistical_allocation_with_exploration` routine uses a decrease in the Student-t confidence half-width plus an exploration bonus for less-sampled prompts. The framework also includes in-context seeding and novelty-aware advantage changes.

For this project, isolate the allocator: disable seeding and advantage modifications, retain the same prompts and loss, and adapt budgeting to generated tokens. This would be an **XRPO-inspired adaptation**, not a reproduction of the full system. Small binary-reward groups can have zero empirical standard deviation even when success probability is uncertain; compare posterior smoothing with the empirical rule explicitly. The paper's reported gains cannot be attributed to our untested variant.

### 2. CoBA-RL: capability-dependent marginal value

[Paper, v3](https://arxiv.org/html/2602.03048v3) · [Official code](https://github.com/Within-yao/CoBA-RL) · [Allocator source](https://github.com/Within-yao/CoBA-RL/blob/main/recipe/coba_rl/budget_allocators.py)

CoBA-RL combines a capability-dependent Beta preference density with a diminishing-return budget term. A heap assigns rollouts by marginal value. The paper's value is

\[
V(B_i,p_i)=\left(1-e^{-B_i p_i(1-p_i)/\tau}\right)
\operatorname{Density}(p_i;\alpha_t,\beta_t).
\]

The preference changes with the model's moving global failure rate. This is a training-time signal; one frozen-policy cache cannot demonstrate the dynamic component. The published allocation constraint is a rollout-count budget. Dividing marginal value by predicted tokens would be our adaptation, without inheriting the equal-cost greedy optimality claim. The allocation rule and its training-time capability dependence are distinct components to test.

### 3. ARRoL: prune partial generations

[Paper, ACL 2026](https://aclanthology.org/2026.acl-long.632/) · [Official code](https://github.com/Hsu1023/ARRoL)

ARRoL trains a lightweight quality head to predict success from partial rollouts, prunes during generation, and re-batches survivors for later computation. This changes where compute is spent within generation, rather than merely ranking completed four-answer chunks.

It is a relevant alternative but a larger engineering project: the official implementation modifies the trainer and inference backend. Our completed-answer metadata cannot evaluate its online head or pruning behavior. A prefix replay could screen a predictor if sufficient prefix features were saved, but would not reproduce pruning speedups or training effects. Keep this as a secondary direction if a simpler allocator fails and sufficient compute is available.

### Relationship to the earlier references

VIP and Knapsack RL remain relevant background for success prediction and value/cost allocation; they were already in the shared project context. Math-Verify belongs primarily to Track A. These references are not three separate ready-to-run improvements. The original [rescope review](2026-11-07-rescope-review.md) and [research log](experiment-log-and-research-roadmap.md) retain the broader bibliography.

## Candidate shortlist for this project

| Candidate | Actual change to the decision rule | Evidence available now | Main risk / priority |
| --- | --- | --- | --- |
| A. Batch-first uncertainty allocation | Probe every selected prompt, then distribute extras across all groups, including already-mixed ones. | Frozen-cache screening of allocations, budgets and uncertainty proxies. | Proxy may not predict learning; **first prototype**. |
| B. Capability-weighted marginal allocation | Reweight diminishing marginal utility as the policy's observed capability changes. | Static allocation mechanics only; dynamic claim needs checkpoints. | More training and hyperparameters; second candidate. |
| C. Prefix quality pruning | Stop selected individual answers before completion using prefix quality estimates. | Existing metadata is insufficient for a faithful test. | New features, predictor, generation integration and selection effects; later. |

The shortlist is not a claim that A is best. It is a sequence chosen for testability on the current small-model setup. These mechanisms already have substantial prior art; a course contribution could be a carefully controlled token-budget adaptation and analysis, rather than a claim of inventing adaptive allocation.

## First prototype specification: batch-first uncertainty allocation

This is a proposed lightweight Bayesian variant inspired by uncertainty allocation. It is **not** an implementation of XRPO, CoBA-RL, or a proven GRPO variance optimum.

1. Select a prompt batch using the same order as the controls. Check that the initial probe fits the predeclared token cap.
2. Generate four independent answers for every selected prompt. Retain all groups, including already-mixed groups.
3. Maintain a Beta posterior for each prompt's binary reward probability. Start with the explicit weak prior `Beta(1,1)` for the first prototype; do not tune it against the confirmation split. A later prior fitted on development prompts is a separate ablation.
4. Allocate the next chunk of four answers to the eligible group with the greatest expected posterior-variance reduction per predicted token. Use the existing pooled cost estimator first to isolate the value change. Enforce the same worst-case reservation and actual token debit rules across adaptive controls.
5. Reveal only the selected chunk, update its posterior, and repeat. Stop at the global token cap or per-prompt maximum of 16 answers. Never use future chunk labels or lengths in selection.

For posterior parameters `a = 1 + successes`, `b = 1 + failures`, `s = a+b`,

\[
\operatorname{Var}(p_i\mid D_i)=\frac{ab}{s^2(s+1)}.
\]

For `m=4` new Bernoulli observations, the expected reduction in posterior variance is

\[
\Delta_i=\operatorname{Var}(p_i\mid D_i)\frac{m}{s+m},
\qquad \text{score}_i=\Delta_i/\widehat C_i(m).
\]

This follows from the Beta-Bernoulli predictive distribution and the law of total variance. It is a statement about estimating success probability, **not a derivation of the variance of the GRPO gradient**. Posterior smoothing prevents an observed `4/4` or `0/4` from being treated as certainty. With identical priors and costs, complementary success/failure counts have identical uncertainty; asymmetric capability weighting belongs to candidate B.

Candidate A deliberately changes the offer structure and stopping rule. A fair mechanism comparison therefore needs controls with the **same batch-first structure**, not only the legacy scheduler. A gain over the legacy implementation alone could come from the structural change.

## Minimal comparison and advancement criteria

| Comparison | What it isolates |
| --- | --- |
| Fixed-8 training baseline | Whether adaptive allocation improves the actual course objective. The legacy replay cutoff-8 arm is not this baseline. |
| Batch-first uniform round-robin extras | Effect of unequal allocation under the same probe/stopping structure. |
| Batch-first random extras | Whether the uncertainty score helps beyond unequal allocation itself. |
| Batch-first uncertainty extras, pooled costs | The primary proposed utility rule. |
| Existing pooled and token-cost replay | Historical reference for the old first-mix collection objective. |

For the initial screen, use fixed-policy cached responses only. Budget and report all probe tokens, unused budget, achieved group sizes, true dispatch differences, uniform/mixed outcomes, parse/truncation categories and the chosen uncertainty proxy. Use training/development prompts for any estimation and preserve prompt separation. A frozen cache cannot establish lower training loss, better reasoning, or higher accuracy per training compute.

Do not force every arm to spend exactly the same realized tokens by revealing future lengths. Instead enforce a predeclared hard ceiling with recorded reservations/debits, report actual spend, and compare quality along cumulative-token curves. Fixed-8 consumes groups of eight; its batching and budget stopping semantics must be explicit. Include generation wall time and update time in an online comparison because adaptive rounds and variable group sizes can reduce throughput even at fewer tokens.

Advance to a small online pilot only if the screen shows substantial decision differences and a useful proxy mechanism beyond matched random/round-robin controls. Before training, support variable group sizes consistently: compute each group's own relative advantages, state whether loss averaging weights prompts or completions equally, and keep that choice fixed across arms. The quality endpoint is held-out reasoning accuracy at matched cumulative training tokens, supplemented by wall time and multiple seeds when feasible. The earlier tiny fixed-8 evaluation at a ceiling is not an informative quality endpoint.

For candidate B, add a static-weight control to isolate changing capability weights; a one-checkpoint result cannot validate capability adaptation. For candidate C, include quality-head training/inference cost and explain how pruning changes which trajectories receive updates.

## Implementation boundary and status

The initial file boundaries below were implemented, with `batch_uncertainty.py` as the selector module name:

- `methods/batch_uncertainty.py`: history-only posterior updates and chunk ranking; no cache access or gold answers inside the selector.
- `batch_allocation_replay.py`: the new batch-first environment and matched controls. Keep the legacy `replay_feasibility.py` behavior intact.
- `tests/test_batch_allocation.py`: ten passing checks for the objective, hidden-future isolation, token reservation/debits and identical offer structure across controls.
- `research/evidence/<date>-batch-allocation.json`: versioned configuration, cache/scorer hashes, traces and development results.

Candidate A was implemented while scoring work continued in parallel. The initial screen changed the allocation cap to 12 and budget structure to preserve hidden prediction targets and common initial probes; read the execution note before reproducing or comparing numbers. Freeze the common scorer before interpreting final performance rankings; if it changes, rescore/replay every arm on the same cache. Neither a scorer change nor an uncertainty proxy should be reported as a training improvement without the corresponding evidence.
