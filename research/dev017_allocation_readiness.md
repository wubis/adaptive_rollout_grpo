# DEV-017 allocation readiness and DEV-016 handoff

Status: CPU validation and the registered arithmetic comparison completed,
December 6, 2026. This document records implementation correctness and the
integration contract. Learning outcomes are reported separately below.

**Subsequent approved execution:** the user authorized actual learning after
this CPU-stage record. The shared DEV-016 one-action modules are now integrated;
[the frozen training registration](dev017_training_registration.md) supersedes
this document's original GPU execution boundary. It fixes all five arms, three
paired seeds, fresh arithmetic data and the resource ceiling before generation.
That execution is now complete: all 15 trajectories and the engineering preflight
were recovered and reconciled, with zero active assignments after release.
[Actual results](dev017_allocation_results.md) report no arm meeting the registered
improvement rule. The integrated local suite passed 321 tests with no failures
or skips; this later count supersedes the CPU-stage test count below.

## Source basis and study scope

The existing `emily/continuation-strategy-experiments` branch was retained.
Its starting commit was `972416c277b14a5901ba2d4220a3ac8c7125e620`.
A fetch established that it was an ancestor of latest `origin/main`; a
fast-forward advanced it to `3fd8e0a06c8448a97cab07eaaa479e2a8cb68d9e`.
This incorporated PRs [#4](https://github.com/wubis/adaptive_rollout_grpo/pull/4)
and [#5](https://github.com/wubis/adaptive_rollout_grpo/pull/5) without creating
a new commit. No new branch, clone or worktree was created.

The earlier local **DEV-013 live-allocation proposal** is distinct from the
public **DEV-013 signed first-token predictor screen**. Their overlapping number
does not make them the same experiment. No result or execution status is inferred
for the old local proposal, and its GPU experiment was not started for DEV-017.
Its source, private backups and raw artifacts remain outside this publication.

## Readiness observed on the DEV-016 branch

The remote branch `research/dev016-learning-baseline` was inspected at
`cd9161c`. Its [allocator contract](https://github.com/wubis/adaptive_rollout_grpo/blob/cd9161c/research/allocator_interface.md),
[handoff](https://github.com/wubis/adaptive_rollout_grpo/blob/cd9161c/research/dev016_handoff.md)
and [frozen configuration](https://github.com/wubis/adaptive_rollout_grpo/blob/cd9161c/research/dev016_handoff.json)
remain available as upstream references. The runtime, task and configuration
dependencies required by DEV-017 are included byte for byte from that revision.
The broader DEV-016 launch workflow is outside this change.

DEV-016 reports a passed baseline gate for `product-tens-v1`, a one-action task
asking for the tens digit of a two-digit product. Its multiplication worker is
`954bc9e8fa9b8acde38c1f119adde852d786acbc`. The two replication seeds increased
mean exact next-token correctness from 12.72% to 38.58% and 35.72%.
These are DEV-016's reported results, not new DEV-017 measurements.
Long-form Algebra remains without a qualified learning-sensitive baseline and
awaits independent mathematical adjudication. The arithmetic readiness result
does not validate a long-form Algebra comparison.

The qualified profile uses Qwen2.5-Math-1.5B revision
`4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2`, eager FP32, q/v LoRA with rank 8,
alpha 16 and zero dropout, and constant AdamW learning rate `1e-4`.
The prompt-balanced standardized GRPO objective uses population SD plus `1e-6`,
ratio clipping at 0.8–1.2, no KL term and no gradient clipping.
Eight prompts contribute 64 one-token responses per update; 48 updates consume
3,072 generated training tokens. The handoff pins the exact task template,
scorer, tokenizer, data-split identities and package versions.

## DEV-017 interface and ownership

`methods/rollout_allocation.py` separates decisions from generation and learning.
`decide(arm, AllocationContext(probes, coins, history))` returns a plan containing
additional per-slot counts. The observable inputs contain training rewards only.
Gold answers, future completions, evaluation outcomes, model probabilities of the
gold token and reference gradients are unavailable to the decision function.

The four simple arms are fixed-eight, DEV-015 uniform priority, mixed/high-variance
priority and randomized variable depth. The mixed rule is a **VIGOR-inspired
adaptation**, not a reproduction of VIGOR. Each pair receives four probes per
slot. Discordant probe statuses trigger unequal depths; matching statuses split
the extras equally. The random arm uses the same activation condition and a
registered random recipient. Ties and activation rules are fixed in the design.

The fifth arm ports the CoBA-RL allocation kernel, with differences documented in
[the literature review](dev017_literature_methods.md) and
[allocation design](dev017_allocation_design.md). The local adaptation estimates
each prompt's success rate from its current four probes and capability from the
preceding three completed updates. Bounds are four to twelve responses per
prompt, with average depth eight. These choices and probe reuse differ from the
original training setup. Official-kernel parity does not reproduce its published
learning gains or make this standardized-GRPO controller unbiased.

`methods/allocation_bridge.py` coordinates trainer-owned callbacks. The trainer
admits the entire update's worst-case cost before any probe is sampled. Each
dispatch reserves its maximum cost and settles actual generated tokens through
callbacks; probe, uniform, discarded and failed/in-flight work remain charged.
Opaque completion objects retain their old log-probabilities and termination
information. Finalization recomputes `group_advantages` over the retained complete
group. Generation, scoring, optimization, evaluation and durable ledgers remain
trainer responsibilities; DEV-017 does not replace those implementations.

## Integration contract

The one-action contract below is implemented by `research/run_dev017.py` and
was exercised in all fifteen learning trajectories. The multi-token text path
remains guidance for a separate, qualified Algebra comparison.

1. Integrate the agreed DEV-016 source revision through the team's normal review
   process. Bind the final combined source, configuration and task identities.
2. For a two-slot text update, pass the existing completion objects through the
   bridge and call `memory_checkpointing.update(..., group_size=None)` once after
   finalization. No optimizer step may occur between probes and extensions.
3. For an eight-slot arithmetic update, form four consecutive registered pairs
   for the simple controls. CoBA allocates across the registered update. The
   existing `draw(logps, counts, generator)` supports positive ragged counts;
   the existing `objective(logps, tokens, old, rewards)` supports finalized ragged
   groups with equal prompt weight. Concatenate probes, extensions and matched
   old log-probabilities before that one shared objective and optimizer step.
4. CoBA can request arbitrary additional counts, including counts not divisible
   by four. The legacy `collect(slot, phase, block)` callback always returns four
   answers; the trainer must provide a count-aware adapter rather than rounding
   silently or substituting a different CoBA action space.
5. Register generation seeds by update, slot and phase. Splitting a categorical
   draw into two calls can change the RNG realization. Claim fixed-eight numeric
   parity on identical sampled inputs; do not infer historical draw-by-draw
   identity from equal total counts alone.
6. Save allocator history, seed coordinates and decisions in the existing clean
   checkpoint boundary. Reject changed raw prefixes or outstanding reservations.
   Checkpoint recovery must restore the next decision as well as optimizer/RNG
   state. No additional history-generation pass is free.

No shared optimizer, model loader, verifier, evaluation or checkpoint module is
changed by this allocator work. Any required modification belongs in the shared
trainer integration, with a reason and a matched fixed baseline.

## Comparison protocol frozen before execution

The following bounded **arithmetic positive-control** comparison was prepared
before execution and frozen in [the training registration](dev017_training_registration.md).
Source, manifests, settings and resource limits were fixed before generation.
Its [completed results](dev017_allocation_results.md) retain this scope.

- Compare fixed-eight, uniform priority, mixed/high-variance priority, randomized
  depth and the documented CoBA adaptation. Keep every response, including probes
  and uniform groups, and use equal prompt weight in every arm.
- Paired training seeds are **331, 353 and 379**, fixed in
  [the machine-readable protocol](dev017_protocol.json). Each seed starts
  all five arms from the same initial model/adapter state and prompt permutation.
  Rotate the listed arm order left by seed index, serially. Final registration
  must bind these values together with source and manifests before execution.
- Keep DEV-016's model, scorer, template, loss, optimizer, learning rate, LoRA,
  sampling and one-token answer cap fixed. Use eight prompts and exactly 64
  training draws per update, 48 updates and 3,072 actual generated training tokens.
  Evaluation checkpoints are 0, 768, 1,536 and 3,072 training tokens. Actual spend
  tolerance is zero for this one-token task; failed or unmatched arms are incomplete.
- Freeze fresh, disjoint training and held-out development populations before
  responses. Exclude earlier inspected/assigned tasks and duplicate prompt texts;
  record deterministic selection, exclusion sets and manifest hashes. Do not tune
  the allocator on those evaluation outcomes or use reserved final Algebra data.
- Primary endpoint: mean exact one-action success probability on the same held-out
  prompts at 3,072 tokens, reported as each arm minus fixed-eight in percentage
  points. A meaningful exploratory effect is at least three points. Report greedy
  and sampled accuracy, all intermediate checkpoints and actual token coordinates
  as secondary outcomes; do not select the best checkpoint after inspection.
- Report each paired seed difference, its mean and SD, and a two-sided 95% seed
  t interval with two degrees of freedom. Report exact paired sign-flip p-values
  and whole-question bootstrap intervals conditional on the trained models.
  Three seeds permit a minimum two-sided sign-flip p-value of 0.25. The four
  comparisons against fixed-eight form an exploratory family; report all four
  and Holm-adjusted p-values, without treating question-seed rows as independent.
- Report whether the three-point margin and a positive lower paired seed bound
  are met, while retaining the limited-power interpretation. Compare intelligent
  selection with randomized depth separately. No allocator is promoted from CPU
  tests, collection yield, a single favorable seed or an unadjusted selected test.
- Stop for source/data/scorer mismatch, OOM, nonfinite values, behavior-logprob
  error beyond the shared threshold, corrupt checkpoint/prefix, exhausted prompts,
  unresolved reservation or agreed time/compute ceiling. Preserve partial costs.
  No outcome-driven stopping, seed replacement, budget extension or hidden retry.
- Report generated training, optimized, discarded, evaluation and input tokens
  separately, plus scheduler time, collection/update time and peak memory.
  Keep evaluation cost outside the training-token comparison. Agree the device
  reservation and full five-arm/three-seed envelope before any execution.

Any long-form Algebra comparison needs its own readiness evidence and protocol,
including fixed response caps, achievable actual-token tolerances and independent
scoring. Changing the learner loss for a paper method requires a fixed baseline
with that same loss; the combined change cannot identify allocation alone.

## CPU verification and execution boundary

The measured CPU receipt is `artifacts/dev017-cpu/validation-v2.json`; the command
and optional input paths are in [the design](dev017_allocation_design.md#validation-and-execution).
This receipt records exact-enumeration identities, deterministic synthetic replay,
official-code parity, development replay and decision-only scheduling overhead.

- All 256 binary four-probe pairs and both random bits reproduce DEV-015's three
  existing decisions. The mixed rule implements the preregistered reversal.
- On identical tiny-policy sampled responses, the fixed-eight, uniform-priority
  and randomized arms preserve completion identity, advantages, gradients and
  the Adam update exactly. CoBA's non-multiple-of-four groups match the same
  independently summed prompt-balanced token-mean objective.
- Direct execution of the SHA-verified official CoBA source matched **500 full
  allocation cases**, **180 utility values** within `1e-12`, and capability
  parameters for **four history states** within `1e-13`. This covers known finite
  rate estimates and feasible count budgets, not every upstream API branch.
- Synthetic indexed replay completed 24 eight-prompt updates in each arm, with
  1,536 acquired responses per arm. Repeating the seed reproduced all decisions
  and debits. These are generated synthetic fixtures, not language-model outputs.
- Each named historical A100/L4 development cache supplied 60 already-inspected
  prompts and 480 acquired cached responses per arm. Every reused probe, uniform
  group and extension was charged. Cached token totals differ by arm, so this is
  a mechanics check and **not** a matched-spend efficacy comparison. No new model
  generation, parameter tuning or reserved-final access occurred.
- Admission rejects an update before sampling if its full worst-case cost cannot
  fit. Tests retain pending reservations after unknown sampling failures, debit
  known sampled tokens after scoring failure, preserve previous history/discard
  cost, and restore the next decision from JSON history/seed coordinates.
- Exact Bernoulli enumeration verifies mixed probability and diminishing returns,
  distinguishes reward variance from gradient covariance, and demonstrates
  outcome-dependent bias despite equal prompt weights. Those estimator values
  are not downstream accuracy measurements.

On this host, the decision-only median at eight slots was about **0.006 ms** for
the simple arms and **0.101 ms** for CoBA. At 64 slots CoBA used about **0.682 ms**.
Measured peak Python allocations for CoBA were 1,264 and 6,488 bytes respectively.
These microbenchmarks use prebuilt all-mixed contexts and empty history; they
exclude context construction/history validation, generation, scoring, callbacks,
persistence and model memory. They are not GPU wall-time savings. Pair rules use
linear work; the CoBA heap uses `O((P+R) log P)` time and `O(P)` scheduler memory.

Final verification used
`.venv/bin/python -B -m unittest discover -s tests -v`:
**289 passed, 0 failed, 0 skipped**, in 25.357 seconds. This includes 25 new
DEV-017 tests and the preserved local DEV-013 tests. The transcript is
`artifacts/dev017-cpu/full-suite-final.log`. The previous complete run passed
287 tests before the two additional recovery/accounting cases were added.
`git diff --check` and DEV-017 local-link, JSON and whitespace checks also passed.
No CPU result establishes allocator efficacy.

For publication, the separate old local DEV-013 study and its 35 tests are
excluded. The remaining **286 selected-source tests passed**, with zero failures,
errors or skips. The 321-test local total above includes those 35 preserved
local-only tests; it is not the expected count for a fresh public checkout.

The completed series is documented in the training registration and results.
A later GPU reproduction requires current resource availability and a new
execution scope. The old local DEV-013 experiment and reserved-final Algebra
evaluation were not run, and no compute was purchased.
