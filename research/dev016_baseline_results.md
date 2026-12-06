# DEV-016 fixed-eight learning results

The fixed-eight learner passed the registered readiness gate for the tens digit of two-digit multiplication. Long-form Algebra still requires independent reward validation and a replicated training gain. [Versioned configuration](dev016_handoff.json) · [Reproduction and allocator handoff](dev016_handoff.md)

## Algebra diagnostics

The DEV-015 fixed-eight optimizer took 22 steps per seed and updated all 112 trainable tensors. Its three archived policies had mean next-token KL from initialization of 5.05e-8 to 8.52e-8 nats on a fixed sample of reference prefixes. This directly measures very small policy movement on those states. The code path inherited AdamW at 1e-6. The short horizon, narrow adapter and rate remain confounded on long-form Algebra. All three historical arms finished at the same recorded accuracy within each seed. [Diagnosis and published configurations](baseline_diagnosis.md)

The fresh paired cap screen used four disjoint development questions and eight stochastic trajectories per question and prompt template. A trajectory generated to 768 also supplies its 384-prefix. Truncation means no EOS within the stated prefix. The counts below use the historical v2 scorer.

| Prompt | Cap | Correct / 32 | Unparseable | Truncated | Median tokens | 90th percentile | Total completion tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 384 | 23 | 3 | 5 | 195.5 | 384 | 6,906 |
| Original | 768 | 26 | 1 | 1 | 195.5 | 489.1 | 8,037 |
| Concise | 384 | 14 | 15 | 4 | 123.5 | 382.2 | 5,722 |
| Concise | 768 | 16 | 13 | 1 | 123.5 | 387.6 | 6,321 |

Each template gained recorded correct answers at the longer cap (three and two respectively), with zero recorded losses. Original-template generation cost increased 16.4%. The concise prompt was cheaper and yielded fewer recorded correct answers. The four-question sample establishes that censoring affected these trajectories. A 768-token cap was feasible for generation. Training memory at 768 tokens and the learning effect of 1,024- or 2,048-token caps remain open. Because independent original-task adjudication is outstanding, the rate comparison used exact arithmetic. [First-stage aggregates and archive identities](dev016_results.json)

## Positive-control qualification

On untouched preflight operand pairs the addition task started at 92.91% exact expected correctness, 90.63% sampled and 16/16 greedy. It exceeded the registered 90% ceiling. Its one engineering update and checkpoint round trip are retained. No addition candidate entered an LR comparison. The harder control was registered after this stop and before any multiplication outcomes. Its two candidate populations excluded all earlier operand pairs, including reversals.

| Multiplication task | Initial expected | Sampled / 128 | Greedy / 16 | Qualification |
|---|---:|---:|---:|---|
| Units digit | 93.61% | 117 | 16 | Ceiling |
| Tens digit | 18.07% | 16 | 5 | Eligible |

The verified positive control requests one digit with a strict one-token endpoint. Correctness is a deterministic function of the operand pair and returned token ID. A separate verifier based on indexing the decimal product checks the raw rewards across training and evaluation. Probability assigned to the gold token is the exact expected performance of this one-action policy. Greedy correctness, mean sampled correctness and pass@4 are distinct performance metrics. Reference-token log likelihood, full-vocabulary KL and digit extraction are diagnostics. [Preregistered gates](dev016_baseline_design.md)

## Matched learning-rate and horizon screen

All three trajectories started with the same adapter, question order and sampling streams. Only the constant AdamW learning rate varied. Each row uses seed 211 and 48 evaluation questions. The four curve coordinates are actual generated training tokens.

| LR | Expected at 0 | At 768 | At 1,536 | At 3,072 | Terminal sampled | Terminal greedy | Terminal pass@4 | Terminal KL, nats |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-06 | 14.05% | 14.06% | 14.07% | 14.08% | 14.06% | 12.50% | 41.64% | 0.000011 |
| 1e-05 | 14.05% | 14.14% | 14.24% | 14.42% | 13.28% | 12.50% | 39.08% | 0.001706 |
| 1e-04 | 14.05% | 14.99% | 17.05% | 45.74% | 48.18% | 45.83% | 66.28% | 1.229404 |

All three initial sampled and greedy estimates were 14.06% and 12.50%. The 1e-4 trajectory was selected at the common terminal horizon, with a gain of 31.68 percentage points in exact expected correctness. Its 95% paired question-bootstrap interval for that gain was +21.02 to +42.72 points, conditional on the trained model. It reached only 17.05% expected correctness at step 24. An earlier stopping horizon would have missed most of the observed gain. The two smaller rates moved the policy much less. This isolates a rate effect for the tested arithmetic control.

## Independent training seeds on fresh development questions

The terminal checkpoint and LR were fixed before either replication. Both runs used the same 96 fresh operand pairs. The table reports question-level mean exact success at every checkpoint and terminal metrics. Parentheses give the 95% paired question-bootstrap interval for the gain, conditional on each model. The two rows share evaluation prompts.

| Seed | Expected at 0 / 12 / 24 / 48 steps | Gain, pp (95% interval) | Sampled at 0 → 48 | Greedy at 0 → 48 | Pass@4 at 0 → 48 | Terminal KL, nats |
|---:|---|---|---|---|---|---:|
| 223 | 12.72% / 13.01% / 14.61% / 38.58% | +25.86 (+18.37 to +33.66) | 13.67% → 40.23% | 10.42% → 40.62% | 38.17% → 56.67% | 1.204 |
| 239 | 12.72% / 12.80% / 13.82% / 35.72% | +23.00 (+16.11 to +30.09) | 14.32% → 36.85% | 10.42% → 39.58% | 41.95% → 53.36% | 0.939 |

![Fixed-eight learning curves and Algebra truncation](figures/dev016_learning.png)

Seed 223 changed mean reference log probability from -2.293 to -2.190 nats and sampled digit extraction from 100.00% to 99.87%. Seed 239 changed mean reference log probability from -2.293 to -1.982 nats and sampled digit extraction from 100.00% to 100.00%. The base policy already placed almost all probability on digits. Improvement chiefly reflects redistribution among digit answers. The most frequent gold digit occurred in 14/96 questions. The experiment measures answer production on this generator. Generalization to longer calculations, other templates and long-form Algebra requires separate evidence. [Arithmetic metrics and checkpoint hashes](dev016_product_results.json)

## Compute and validation

Worker time includes loading and ordinary checkpoint writes. Assignment time also includes installation, preservation and idle intervals. The prefix screen and reference replay have zero optimizer updates. Qualification times below cover scoring after model load.

| Stage | Updates | Generated training | Generated evaluation | Measured worker seconds | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| Algebra prefix screen | 0 | 0 | 14,358 | 311.3 | 6.20 |
| Archived policy replay | 0 | 0 | 0 | 30.5 | 6.03 |
| Product qualification, two tasks | 0 | 0 | 288 | 6.1 | unmeasured |
| Addition preflight 1e-04 | 1 | 64 | 288 | 21.8 | 5.91 |
| Product preflight 1e-04 | 1 | 64 | 288 | 9.8 | 5.91 |
| Product replication 223 | 48 | 3,072 | 3,456 | 75.3 | 5.91 |
| Product replication 239 | 48 | 3,072 | 3,456 | 76.4 | 5.91 |
| Product screen 1e-04 | 48 | 3,072 | 1,728 | 67.9 | 5.91 |
| Product screen 1e-05 | 48 | 3,072 | 1,728 | 65.7 | 5.91 |
| Product screen 1e-06 | 48 | 3,072 | 1,728 | 58.5 | 5.91 |

Across both sequential assignments, 42,806 generated tokens comprised 15,488 training/optimized tokens and 27,318 evaluation or qualification tokens. The five full arithmetic runs spent 44.1% of their generated tokens on evaluation. Their evaluation draws share one next-token distribution per prompt. This makes a generated-token count distinct from GPU time. The registered envelope was 85,000 tokens, 1.5 assignment hours and 2.5 existing units. Measured assignment time was 0.315 T4 hours. The account displayed 125.53 units initially and 125.12 after the final billing refresh, a displayed debit of **0.41 existing units**. The observed 1.32-unit/hour rate gives a time-based estimate of 0.42 units. The immediate release receipts preceded the final balance updates. Both release checks showed zero active assignments. [Combined resource ledger](dev016_compute.json)

The slower replication took 76.4 worker seconds. Nine such fixed-eight runs would require about 11.5 worker minutes before scheduling and transfer overhead. This is a feasibility projection for the arithmetic control. Across the five full trajectories, the largest old/new log-probability error was 0, with zero clipped tokens. All draws, evaluation rewards, archive hashes, checkpoint files and checkpoint-prefix digests reconciled locally. The full suite passed 235 tests in the working checkout and in a clean Git clone with an empty artifacts directory.
