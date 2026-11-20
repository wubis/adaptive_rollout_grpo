# Allocation methods and next hypotheses

Updated November 19, 2026. Executed experiments are in [experiments.md](experiments.md); implementation and evaluation procedures are in [workflow.md](workflow.md).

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

## A. Batch-first uncertainty — implemented

Probe every question, retain mixed groups, then rank extras by expected posterior-variance reduction per pooled expected token. With `a=successes+1`, `b=failures+1`, `s=a+b`, variance is `ab/[s²(s+1)]`; expected reduction after `m` observations is variance times `m/(s+m)`.

This avoids treating 0/4 or 4/4 as certainty, but complementary outcomes have equal uncertainty. It does not directly optimize learning value or prefer difficult questions asymmetrically. The executed screen allocates up to 12 answers and hides four as prediction targets.

**Finding:** allocation changes, but the final prediction advantage reverses across caches and depends on budget/checkpoint and scoring scenarios. No robust improvement or online learning gain is established.

## B. Capability-weighted marginal allocation — proposed

CoBA-RL combines a saturation term with a capability-dependent Beta preference density:

`V(B,p) = (1-exp(-B*p*(1-p)/tau)) * Density(p; alpha_t, beta_t)`.

This method is not implemented here. A bounded experiment must specify the observable capability estimate, its effect on priority and parameters fixed before evaluation. Compare static versus dynamic weights, with round-robin/random controls in the same environment. Treat token-cost adaptation separately; it does not inherit an equal-cost greedy optimality claim.

A static cache can verify allocation mechanics and history isolation. Dynamic capability claims need checkpoints and actual training.

## C. Prefix pruning — deferred

The cache has completed answers and token IDs, not a trained partial-quality head or the inference state needed for faithful pruning. A future study must budget predictor training/inference, selection effects, generation throughput and accuracy. This is a larger change than completed-chunk allocation.

## Next decision

DEV-003 remains unassigned. Formulate one change from the current diagnosis instead of tuning many variants on the same 60 questions. Establish matched controls, a common scoring contract and compute accounting. Implement bounded mechanics while measurement continues; reserve new questions for confirmation after the method is fixed.
