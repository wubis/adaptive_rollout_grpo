# DEV-012: fixed-eight training seed replication

Registered before either new seed is generated. DEV-011's 26/64 to 32/64 is a
within-run increase in recorded final-answer-v2 rewards. It does not compare
different historical splits, establish adaptive allocation gains, or correct
known missed-correct scorer errors.

Hypothesis: the unchanged twenty-update fixed-eight learner produces a repeated
positive recorded-score signal when both initialization and rollout seeds vary.
The two new seed pairs are fixed at (97,3467) and (113,3911); DEV-011's (83,3109)
remains discovery evidence. No seed selection, retries after failed learning,
checkpoint selection, extra updates or replacement questions are allowed.

Reuse exactly the DEV-011 40 training / 64 development questions, order, model
revision, FP32 LoRA, original GRPO updater, activation checkpointing, generation
length/microbatch rule and evaluations at 0/10/20. Each run starts from the pinned
base model with a fresh adapter and optimizer. This is robustness conditional on
an inspected development split, **not independent data confirmation**. Reserved
final data remains unused.

The machine-readable registration is [dev012_seed_replication.json](dev012_seed_replication.json).
Each new seed has a maximum 196,608 generated tokens and 3,600 supervised seconds,
including load and the zero-generation memory check (240 seconds maximum).
The two-run envelope is 393,216 tokens / 7,200 seconds; prior experiments remain
separate. Actual train/evaluation/optimized/input tokens and time are reported.
The synthetic memory fixtures optimize 6,144 tokens per run, separately from
learning and generated-token consumption. Setup/transfer time is also recorded
outside the supervised learning envelope.

Primary endpoint: step 20 versus that seed's own step 0, all 64 questions and all
20 updates required. Preserve the DEV-011 gate: nondegenerate baseline, net at
least four additional recorded correct answers and one-sided exact paired
p<=0.05. **Both** new seeds must pass for strong recorded-score replication.
Incomplete runs are inconclusive; a complete nonpositive gain shows instability.
Positive gains missing a registered margin are directional only. Report every
seed, the discovery seed separately, and descriptive mean/range. Do not treat
192 repeated question-seed pairs as 192 independent questions or pool their p
values. No claim about unseen questions or adaptive versus fixed-eight follows.

The scorer is unchanged. Export every step-0/20 response, deduplicate identical
views within question, shuffle, and remove checkpoint/seed/reward/reference
labels. Original-task extraction must be locked before gold is revealed; do not
finish missing arithmetic in an unfinished response. Independent human review
must declare independence and blinding; automated review stays preliminary.
Human-corrected outcomes and parser errors are reported separately, with no
retroactive change to the recorded-score gate. Any unresolved reference or answer
ambiguity blocks an independent accuracy claim. Raw responses, review identities,
checkpoints, execution bundles and full result JSON stay under ignored artifacts/.

Memory safety and preservation follow DEV-011: per-update atomic snapshots,
CPU-side SHA/CRC verification and live log downloads. Stop on identity mismatch,
memory check failure, OOM/nonfinite/log-probability mismatch, token reservation
failure, deadline or the twentieth update. Do not classify infrastructure failure
as a negative scientific result or replace it with an unregistered retry.

Execution: the sealed 42-file package has SHA256
`b3e8835fca304dc027b06457780efdd7557ddc9e465b7fc27cfa6b8beacfa700`;
the protocol has SHA256
`a6ba3e62411cfa584f875af1e459d2d453aa4c31c8eae28035b156494d2015ce`.
The preregistered implementation passed 205 local tests and the isolated remote
execution package passed 53. Both T4 runs then completed as distinct fresh-model
processes, with memory checks passed, exact initialization restoration and fresh
main optimizers. The final shared handoff passed 209 tests using only Git-selected
files; public-data preparation reproduced the base/stress/both-seed config hashes.

The complete discovery endpoint audit contains all 128 source views across 64
questions, deduplicated into 94 blind views. Its reference-free review bundle is
local only. No independent human judgments have been received. Promotion remains
held for independent scoring and a separate adaptive-versus-fixed-eight protocol.

## Completed seed repetitions

Both new twenty-update runs and their 64-question evaluation matrices were CPU-reconciled against retained response logs, consumption ledgers, and all 21 checkpoint manifests per seed. Remote/local final archive hashes and all 42 execution-package file hashes matched. GPU runtime was released.

- seed-97: steps 0/10/20 = 26/26/25 of 64; wins/losses 0/1, net -1, one-sided exact p=1; registered margin not met. Generated 149,258, train/optimized 92,733, evaluation 56,525, logical input 48,791 tokens; 2,630.61 supervised seconds.
- seed-113: steps 0/10/20 = 26/25/25 of 64; wins/losses 0/1, net -1, one-sided exact p=1; registered margin not met. Generated 146,171, train/optimized 89,961, evaluation 56,210, logical input 48,791 tokens; 2,597.07 supervised seconds.

Combined actual new generation: **295,429 / 393,216 tokens**; **5,227.69 / 7,200 supervised seconds**. The original discovery run (26→31→32/64, six wins/zero losses, p=0.015625, 143,702 tokens / 2,693.50 seconds) is separate and is not counted as new confirmation. Synthetic memory verification adds 6,144 optimized but zero generated tokens per new run.

Both new seeds averaged 25/64 at the terminal endpoint, one recorded correct
below their baselines. Across all three runs including discovery, terminal scores
range from 25 to 32/64, with descriptive mean 27.33/64 and mean gain 1.33/64.
These repeated question-seed observations are not independent evaluation questions,
and discovery is excluded from the registered replication decision.

**Decision: recorded-score improvement did not replicate.** Neither new seed
passed, and both had a nonpositive gain. Retain all outcomes; do not lower the
threshold, select the discovery seed or choose checkpoint ten. The memory-safe
learning and preservation infrastructure works, but this twenty-update fixed-eight
configuration has not established robust learning improvement. Independent
mathematical scoring and fresh-data confirmation remain pending.

A targeted, non-independent post-hoc inspection suggests that both sole recorded
losses may involve extraction/format sensitivity rather than mathematical error.
Detailed case identities and views stay private for the blinded review. No reward,
gate or historical result is changed by this preliminary observation, and it does
not supply the missing replicated gain or replace complete independent scoring.

Complete blind review bundles for discovery and both new seeds remain under
ignored artifacts/. No independent human judgments have been supplied, so
mathematical accuracy and allocator promotion remain held. Earlier negative and
inconclusive experiments are unchanged. No reserved final data was used.

Final archive SHA256 values are
`24864bb3fa59031cc5d9a37ffc65300dddced706609374496c69418cb0456b48`
(seed 97) and
`f46789d941d75429f741731c741574303e964f067daa1caf73e5b593f2496d1b`
(seed 113). All 1,024 new response labels/statuses were computationally
reproduced; this is the same scorer's reproducibility, not independent truth.
Both runs' 112 trainable tensors changed and remained finite. Peak allocation
was 7.90 GiB each; maximum rollout/training log-probability errors were
0.000103951 / 0.000211000, below the unchanged 0.01 tolerance.
