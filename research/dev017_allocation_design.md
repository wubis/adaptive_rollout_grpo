# DEV-017: allocation design and implementation

This implementation studies allocation under the existing prompt-balanced,
standardized GRPO learner. Its intended endpoint is held-out learning performance
at the same **actual cumulative generated training-token spend**. No learning
comparison is executed in DEV-017's current CPU stage.

## Fixed decisions

`methods/rollout_allocation.py` exposes a pure function:

```python
context = AllocationContext(
    probes=((0, 0, 1, 1), (0, 0, 0, 0)),
    coins=(0,),
    history=(),  # up to three PREVIOUS completed updates, rewards only
)
plan = decide("mixed", context)
assert plan.extra_counts == (8, 0)
assert plan.final_counts == (12, 4)
```

Every prompt initially receives four independent current-policy responses. Each
consecutive pair receives eight additional responses in total. The arms are:

- `fixed8`: four extras per prompt, always.
- `uniform`: the DEV-015 rule. If exactly one probe is uniform, give that prompt
  all eight extras. Otherwise give each four.
- `mixed`: if exactly one probe is mixed, give that prompt all eight extras.
  Otherwise give each four. This is a **VIGOR-inspired adaptation**, without
  VIGOR's repeated top-fraction selection or progressive expansion schedule.
- `random`: under the same discordant-status trigger, the registered independent
  bit selects the recipient. Otherwise give each four. Each trajectory uses its
  own observed rewards, so activation frequencies may diverge after training.
- `coba`: the official CoBA decision kernel and wrapper, adapted as described
  below. It allocates across the whole registered update rather than each pair.

For an ordered mixed/uniform pair, the first three arms finalize respectively at
`(8,8)`, `(4,12)` and `(12,4)`. For the four simple controls, both mixed, both
uniform, and opposite all-correct/all-fail probes all finalize at `(8,8)`.
There is no post-decision retesting or outcome-based extension stopping. Equal
empirical variance with matching statuses does not trigger another preference.

`random_bits(seed, step, pairs)` uses a local Python RNG with a versioned string
coordinate. The trainer persists the seed and next step. No process-global RNG
is read or modified. One bit is supplied per pair, including nonactivated pairs,
to keep the stream contract fixed. This is separate from generation streams.

## Selected paper mechanism and exact departures

The [literature review](dev017_literature_methods.md) records source versions,
publication status, the official revision and selection rationale. CoBA was
chosen because its author implementation is inspectable, its CPU overhead is
small, and its decisions can be compared directly without replacing the learner.
It is a publicly available arXiv mechanism; peer-reviewed acceptance was not
verified. VIP and VIGOR have verified conference status, but VIP also requires
predictive state and estimator-specific assumptions, while VIGOR has no verified
author implementation for parity in this review.

The port retains the default CoBA utility, smoothing, temperature, capability
mapping, heap tie order, exploration share, buckets and weighted fallbacks.
The source revision is `3baa16ffd2d0fec434fdd9bc7a85a9db11a07156`; the downloaded
allocator SHA256 is
`6336fdf22fd59faa8971c13c1a221f5387dec85bbefb9db5894cd23233b799f5`.

The following departures are intentional and fixed before diagnostic outcomes:

- Each rate is the empirical mean of four current **training** probes. Original
  CoBA allocates before current generation from a task's prior rollout history.
- Minimum/maximum depth is `4/12`, average `8`; the original paper and launch
  configurations use different bounds, batch scale and average depth.
- All four probes are retained in the final group. Their token cost is charged
  once, and their rewards affect both allocation and final advantages.
- Capability uses the last three completed updates, equal prompt means followed
  by equal step means, with Beta sum seven and initial parameters `(5,2)`.
  These are author class defaults, not the launch script's window one/sum eleven.
- The existing standardized GRPO loss, clipping and equal prompt weights are
  retained. This does not reproduce CoBA's full training recipe or results.

The supported kernel domain contains finite known rates, feasible count budgets,
and bounds of at least two. Empty, unknown-rate and below-minimum upstream API
fallbacks are unnecessary after complete probes and are intentionally excluded.
The official fallback can underfill some arbitrary budgets; the port rejects
such a result rather than silently spending less and calling it matched.
The registered average-eight domain is tested separately.

The ordered fallback is consequential: identical rates `(0.5,0.5)` produce
`(9,7)`, not `(8,8)`. The port preserves this official behavior. This positional
asymmetry is part of the selected treatment. Freeze the common randomized prompt
permutation and report position effects; do not retune tie rules after learning.
Utility parity uses floating-point tolerance, while tested allocations match
exactly. It is not a promise of bitwise equality for arbitrary real inputs.

The diminishing-marginal greedy guarantee concerns only the inner separable,
equal-unit-cost heap problem with fixed estimates. The full bucket/exploration/
fallback wrapper is heuristic and has no such global optimum guarantee.
Neither is an optimizer for actual token spend or downstream accuracy.

## Collection bridge and trust boundary

`methods/allocation_bridge.py` exposes
`collect_update(arm, slots, coins, collect, accounting, on_decision, cap=..., history=...)`.
It supports any positive even number of slots and requests at most four responses
per dispatch. CoBA may request a final partial block, for example one response.
The random control matches the simple arms' trigger and possible depth patterns;
it does not match CoBA's entire count distribution. CoBA contrasts estimate the
complete allocation policy, rather than isolating recipient selection alone.

The callbacks have distinct responsibilities:

1. `accounting.admit_update(8*slots, cap)` runs before probes. The trainer requires
   a clean ledger and capacity for the entire worst-case update, with any required
   evaluation capacity separately available. Admission is a gate, not a debit.
2. `accounting.reserve(slot, phase, count, cap)` durably records an outstanding
   dispatch before `collect(slot, phase, block_index, count)` runs.
3. `collect` uses the trainer's current unchanged policy and scorer. It returns
   `ObservedBlock(prompt, completions, rewards, lengths)`. The completions are
   opaque to the allocator; retain token IDs, old log probabilities, EOS and
   termination metadata. Verify that the actual prompt belongs to the requested
   slot and that every reported length equals its completion token count.
4. `accounting.settle(lengths)` debits actual generated lengths including EOS.
   Valid generated lengths are charged even if reward validation subsequently
   fails. Unknown partial generation leaves the reservation outstanding. Do not
   retry or restore an earlier prefix until the existing trainer reconciles it.
5. After all probes, the bridge freezes reward-only context and calls
   `on_decision(context, plan)` before extension dispatch. Persist this decision.
6. Finalization concatenates every probe and extension and calls the existing
   `group_advantages` on the whole final group. Pass these groups to the existing
   learner with `group_size=None`, then take exactly one optimizer step.

The bridge does not implement a second durable ledger or checkpoint format.
`DiagnosticLedger` in the CPU harness is a synthetic accounting fixture only.
Production adapters must bind the existing trainer ledger to the hooks. If the
existing collector already reserves and settles internally, refactor that one
ownership boundary during integration rather than double-reserving or debiting.

Gold answers, full completions, token IDs, evaluation metrics, gold probabilities,
future rewards and reference gradients never enter `AllocationContext`.
The trainer is trusted to supply only completed prior **training** history; the
Python DTO cannot authenticate data provenance or sandbox a malicious callback.
Context values are validated and copied before collection so later mutations
cannot introduce future data into the decision. No model or cache is imported
by the decision module.

There is no additional prediction-generation pass in the five implemented arms.
History is reused from earlier charged updates. Generating any warm-start/history
separately would consume the same training-generation budget, including discarded
or uniform responses, and require a revised protocol. All current generated
training responses are optimized; zero-advantage uniform groups retain weight.

## Validation and execution

```bash
mkdir -p artifacts
.venv/bin/python -B -m unittest discover -s tests -p 'test_dev017*' -v
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m research.dev017_cpu_validation artifacts/dev017-cpu/NEW.json \
  --official-source artifacts/dev017-sources/coba_budget_allocators.py \
  --development-cache artifacts/inputs/historical-a100/rollouts.jsonl \
  --development-cache artifacts/inputs/colab-l4/rollouts.jsonl
```

The official file is optional for a fresh checkout and must be downloaded from
the pinned source cited above; the harness refuses any other SHA256. It is kept
in ignored artifacts, not vendored into the repository. Deterministic official
fixtures remain in the unit tests. Development-cache replay is restricted to the
two already-inspected named caches and is never an independent validation set.
It compares mechanics and debits, not held-out learning performance.

See [mathematical analysis](dev017_mathematical_analysis.md) for estimator scope
and [readiness/handoff](dev017_allocation_readiness.md) for measured CPU evidence,
the task-specific DEV-016 boundary and the proposed comparison protocol.
