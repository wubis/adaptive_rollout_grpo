# DEV-017 approved learning registration

The arithmetic comparison was registered after the CPU validation and before
the new GPU assignment or model generation. Source, data, protocol and resource
identities below define the executed study. The separate old local DEV-013
experiment and reserved-final Algebra data are outside its scope.

**Execution receipt:** all fifteen trajectories and the separate preflight
completed. The T4 was released after 25.28 minutes; displayed consumption was
0.48 existing compute units and active assignments returned to zero. See
[verified learning results](dev017_allocation_results.md). The frozen protocol
and source identities below were not changed after observing outcomes.

## Frozen comparison

The scope is DEV-016's qualified **product-tens-v1 one-action positive control**.
It is actual Qwen2.5-Math-1.5B LoRA policy learning, with an arithmetic action
endpoint; it is not evidence about long-form Algebra reasoning.

Five arms (`fixed8`, `uniform`, `mixed`, `random`, `coba`) use paired seeds
331, 353 and 379. Every trajectory uses the same 384 training prompts and 96
disjoint evaluation prompts, common initialization, prompt permutation, full
categorical sampling, scorer, standardized GRPO loss, optimizer and LR `1e-4`.
Each update consumes 64 generated training tokens; 48 updates consume exactly
3,072. Evaluations are at 0, 768, 1,536 and 3,072 actual training tokens.
All probes, extensions, uniform groups and EOS/other sampled tokens are charged.

The fresh deterministic manifest excludes **1,634** unordered operand pairs from
all previously assigned addition and both multiplication populations. Sixteen
additional prompts are reserved for the separate engineering preflight. No
reserved final Algebra data are loaded. No population is replenished after
observing model outcomes.

The primary endpoint, three-percentage-point meaningful margin, limited-power
paired inference, all four fixed-baseline contrasts, Holm correction and
question bootstrap were fixed in [the machine-readable protocol](dev017_protocol.json).
The complete fifteen-trajectory family is required for the registered summary.
The randomized-depth control matches the simple pair rules' trigger and depths;
it does not match CoBA's complete count distribution.

## Source and provenance

- Git basis: `3fd8e0a06c8448a97cab07eaaa479e2a8cb68d9e` on the existing branch.
- DEV-016 imported source: `cd9161c8773957f074bc763eea4afdf277eb930b`.
  The shared one-action control, scorer, task and protocols were copied byte for
  byte from this revision, without creating a merge commit or another checkout.
- Protocol SHA256: `c598aff62527a9b9ae8720380be7caf8559e4bca8826dc54f891f17732526427`.
- Source manifest digest: `fcebb2282de9a663e42601a98519799a164eec8c0f475b1c404e403252407ef6`.
- Data SHA256: `4da51f4d067ced587a7d324bdcb6c2e80f95325b7a9706a208b10c13e03c890b`.

`scripts/package_dev017.py` packages an explicit allowlist of 22 worker files.
The package excludes the local DEV-013 work, raw caches, environments, session
notes and personal configuration. The worker verifies every listed content hash
before loading the policy. The registration also hashes the host supervisor,
analysis and integration tests. The executed snapshot is identified by content
hashes alongside its Git basis, including the implementation changes used in
the study.

The new runner calls the unchanged DEV-016 `batch_logits`, `draw`, `objective`,
`gold_token` and `evaluate`, the shared `Backend` loader/optimizer, and existing
checkpoint functions. Its integration splits collection into common probes and
allocated extensions under one behavior snapshot, finalizes ragged groups, then
takes one common optimizer step. Gold and model probabilities remain private to
the trainer/scorer/evaluator. Allocation sees only observed training rewards.

## Accounting, recovery and resource envelope

The bridge's accounting hooks bind to the existing DEV-016 ledger. They admit
the full update while retaining future evaluation capacity, persist per-dispatch
reservations and debit actual one-action draws. Physical prompt input is charged
once for each reused batched behavior forward; logical input repeats per draw.
Backward compute is excluded from those input counters, as in the shared profile.

Each trajectory consumes 3,072 training and 3,456 evaluation tokens. Fifteen
trajectories total **97,920** generated tokens. A fixed seed-317 CoBA engineering
preflight adds 64 training and 288 evaluation tokens, for **98,272** total.
The preflight's overlapping train/evaluation fixture tests functionality and
resources only; it is excluded from all efficacy estimates.

The approved execution uses one named **T4**, serially, with maximum **90 minutes**,
**2.5 existing compute units**, rate at most **1.5 units/hour**, and **100,000**
generated tokens. The pre-allocation account had sufficient existing units, zero
active assignments and zero usage rate. Raw account balances remain in ignored
private receipts. No compute is purchased. The host stops
for a different assignment count/rate, source drift, resource ceiling or worker
failure, and releases its own runtime in a `finally` block.

The existing checkpoint implementation saves every clean optimizer boundary.
Four evaluation-boundary checkpoints, final raw draws, ledger and result are
archived per trajectory and downloaded immediately. Checkpoints bind source,
protocol, data, reward history, next-step coordinates, optimizer/RNG and exact
draw-prefix digest. On failure, the host preserves a partial ledger/draw/latest
checkpoint snapshot before release; dirty prefixes are not refunded or treated
as complete trajectories.

## Reproduction and verification

Prepared source and private run records are in
`artifacts/dev017-training-20261206-v1/`. The supervisor invocation is:

```bash
.venv/bin/python -B -u -m scripts.dev017_execute \
  --root artifacts/dev017-training-20261206-v1 \
  --session dev017-t4-20261206
```

This exact prepared directory is single-use. A later reproduction needs a new
directory, explicit current resource availability and its own execution scope;
it must not overwrite these records.

CPU integration checks cover all five arms' equality to the shared objective,
exact generated/logical/physical accounting, held-out budget reservation,
deterministic seed coordinates, clean checkpoint recovery and dirty-prefix
rejection. The host additionally checks archive SHA256, CRC and checkpoint files.
Offline analysis reconstructs arithmetic labels from decimal products, verifies
every raw draw/decision/count and checkpoint prefix, and reports all comparisons.
Stored exact action probabilities are checked for consistency and source/
checkpoint identity, rather than being called independently recomputed model
forwards. Actual execution outcomes belong in the subsequent results document.
