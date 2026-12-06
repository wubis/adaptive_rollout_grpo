# DEV-017: matched-token allocation learning results

This experiment completed **15 actual Qwen2.5-Math-1.5B LoRA training trajectories**
on DEV-016’s qualified one-action multiplication tens-digit task. Every arm
used the same learner and exactly **3,072 generated training tokens**.
The endpoint is exact one-action success probability on 96 fresh held-out
development prompts. It is not long-form Algebra reasoning accuracy.

Fixed-8 learned: its mean held-out success probability increased from **13.30%**
to **39.96%**. **No non-fixed arm met the registered exploratory improvement criterion.** Uniform priority and random depth had small
positive mean differences; mixed priority and the CoBA adaptation had lower
terminal means in all three paired seeds. All four 95% paired seed intervals
include zero, so this study does not establish a reliable allocation gain.

## Primary comparisons

All differences below are percentage points against Fixed-8 at the final
registered token coordinate. Seed order is 331, 353, 379.

| Arm | Paired seed differences, pp | Mean, pp | 95% paired seed t interval | 95% conditional question interval | Exact sign-flip p | Holm p | Registered exploratory margin met |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| Uniform priority | +1.314, +3.374, +0.645 | +1.778 | -1.755 to +5.310 | +0.833 to +2.814 | 0.250 | 1.000 | No |
| Mixed priority | -10.660, -0.685, -6.327 | -5.891 | -18.316 to +6.535 | -8.293 to -3.607 | 0.250 | 1.000 | No |
| Random depth | +4.307, +0.119, -0.907 | +1.173 | -5.688 to +8.035 | +0.135 to +2.319 | 0.750 | 1.000 | No |
| CoBA adaptation | -7.326, -2.089, -7.511 | -5.642 | -13.289 to +2.005 | -7.768 to -3.700 | 0.250 | 1.000 | No |

The prespecified practical margin is at least three points with a positive
lower paired seed t bound. Three paired seeds permit a minimum two-sided
sign-flip p-value of 0.25. This is an exploratory family of four comparisons;
a favorable t-based descriptive rule does not overcome that limited
randomization-test resolution or establish a confirmatory discovery.

Uniform priority averaged **+0.605 pp**
above randomized depth. This descriptive specificity contrast does not
establish a benefit from intelligent recipient selection. The conditional
question intervals hold the three trained model pairs fixed; they do not
replace seed uncertainty or support treating question-seed rows as independent.

## Learning trajectories

![Matched-token one-action learning curves](figures/dev017_learning.png)

| Seed | Arm | Initial exact success, % | Terminal exact success, % | Terminal greedy, % | Training / evaluation tokens |
| ---: | --- | ---: | ---: | ---: | --- |
| 331 | Fixed-8 | 13.296 | 38.748 | 41.667 | 3,072 / 3,456 |
| 331 | Uniform priority | 13.296 | 40.063 | 47.917 | 3,072 / 3,456 |
| 331 | Mixed priority | 13.296 | 28.089 | 32.292 | 3,072 / 3,456 |
| 331 | Random depth | 13.296 | 43.056 | 46.875 | 3,072 / 3,456 |
| 331 | CoBA adaptation | 13.296 | 31.423 | 34.375 | 3,072 / 3,456 |
| 353 | Fixed-8 | 13.296 | 37.327 | 39.583 | 3,072 / 3,456 |
| 353 | Uniform priority | 13.296 | 40.701 | 46.875 | 3,072 / 3,456 |
| 353 | Mixed priority | 13.296 | 36.642 | 41.667 | 3,072 / 3,456 |
| 353 | Random depth | 13.296 | 37.446 | 41.667 | 3,072 / 3,456 |
| 353 | CoBA adaptation | 13.296 | 35.238 | 36.458 | 3,072 / 3,456 |
| 379 | Fixed-8 | 13.296 | 43.816 | 46.875 | 3,072 / 3,456 |
| 379 | Uniform priority | 13.296 | 44.462 | 48.958 | 3,072 / 3,456 |
| 379 | Mixed priority | 13.296 | 37.489 | 45.833 | 3,072 / 3,456 |
| 379 | Random depth | 13.296 | 42.910 | 53.125 | 3,072 / 3,456 |
| 379 | CoBA adaptation | 13.296 | 36.306 | 39.583 | 3,072 / 3,456 |

## Allocation diagnostics

These pooled counts describe collection and group size, not learning efficacy.
Each arm trains 1,152 prompt groups across its three seeds. Trigger counts
use each trajectory’s own contemporaneous rewards; CoBA does not use the pair trigger.

| Arm | Final groups at 4 / 8 / 12 responses | Other depths | Final mixed groups | Discordant probe pairs |
| --- | --- | ---: | ---: | ---: |
| Fixed-8 | 0 / 1152 / 0 | 0 | 721 | 290 |
| Uniform priority | 301 / 550 / 301 | 0 | 791 | 301 |
| Mixed priority | 285 / 582 / 285 | 0 | 618 | 285 |
| Random depth | 289 / 574 / 289 | 0 | 723 | 289 |
| CoBA adaptation | 70 / 97 / 283 | 702 | 620 | not used |

## Compute and verification

- Comparative learning generated **46,080 training tokens**, all optimized,
  and **51,840 evaluation tokens**. Including the separately reported
  engineering preflight, total generation was **98,272 tokens**.
- Comparative generation input counters total **3,623,040 logical**
  and **426,240 physically shared prompt tokens**. These count
  sampling/evaluation forwards; optimization forwards and backward compute
  are outside these input counters and remain included in wall time.
- The owned T4 reservation lasted **25.28 minutes**; displayed
  account consumption was **0.48 existing compute units**.
- Peak measured PyTorch allocation was **5.91 GiB**. Release reconciliation
  confirmed **zero active assignments**. No compute was purchased.
- All fifteen trajectories and the preflight were checked against frozen
  source/protocol/data identities, raw token IDs, independent decimal-product
  rewards, decision timing, seeded allocation, exact role costs, checkpoint
  file hashes and response-prefix hashes.
- **15/15** trained adapters changed.
- Stored exact probabilities are reconciled for finite values, question
  aggregation and checkpoint identity. They were not independently recomputed
  through a second model-forward implementation.

## Scope and limitations

The learner’s loss, optimizer, scorer, model loader and evaluation functions
are shared with DEV-016. Outcome-dependent probe reuse and group size still
change estimator expectations; equal prompt weights do not remove selection
bias. Mixed priority is VIGOR-inspired. CoBA reproduces the official decision
kernel with an explicitly changed current-probe rate estimator and bounds.
The random arm matches the simple pair rules, not CoBA’s complete depth
distribution. These are effects of complete allocation policies under the
same learner, not proof of variance optimality or unmodified paper reproduction.

The finite arithmetic population, single model/configuration, small token
horizon and three seeds limit generalization. The experiment does not identify
the cause of earlier flat Algebra learning curves. DEV-015’s scoped negative
result remains unchanged, and reserved final Algebra data were not used.

Sampling is unrestricted over the full vocabulary. One-action correctness
therefore combines producing a valid digit and choosing the correct digit;
it is not a chain-of-thought reasoning endpoint. The shared evaluator also
retains digit mass and conditional digit accuracy in the private curves.

## Provenance and reproduction

- Protocol SHA256: `c598aff62527a9b9ae8720380be7caf8559e4bca8826dc54f891f17732526427`.
- Source manifest digest: `fcebb2282de9a663e42601a98519799a164eec8c0f475b1c404e403252407ef6`.
- Fresh data SHA256: `4da51f4d067ced587a7d324bdcb6c2e80f95325b7a9706a208b10c13e03c890b`.

[Frozen registration](dev017_training_registration.md) ·
[Machine-readable protocol](dev017_protocol.json) ·
[Aggregate results and uncertainty](dev017_allocation_results.json) ·
[Allocation design](dev017_allocation_design.md) ·
[Mathematical assumptions](dev017_mathematical_analysis.md)

Raw responses, token IDs, models, optimizer checkpoints, transport records
and immutable archives remain in ignored `artifacts/`. Public summaries
contain aggregate learning outcomes and provenance rather than raw draws.
