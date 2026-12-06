# DEV-015 · On-policy learning at matched token budgets

The experiment completed 9 trajectories across 3 paired seed triplets. Each trained two questions per update with all 16 generated responses. Recorded accuracy is the proportion of 128 held-out development questions credited by frozen verifier v2.

## Primary endpoint

| Adaptive minus control | Per-seed differences, pp | Mean, pp | Seed SD, pp | 95% seed t interval, pp | 95% question-bootstrap interval, pp | Exact sign-flip p |
|---|---|---:|---:|---|---|---:|
| Fixed-8 | +0.00, +0.00, +0.00 | +0.00 | 0.00 | +0.00 to +0.00 | +0.00 to +0.00 | 1.000 |
| Random | +0.00, +0.00, +0.00 | +0.00 | 0.00 | +0.00 to +0.00 | +0.00 to +0.00 | 1.000 |

The seed columns use the registered seed order. Whole-question bootstrap resampling preserves all scores on a question and conditions on the trained models. The seed t interval treats the development population as fixed. With three seeds, the minimum two-sided exact sign-flip p-value is 0.25. A zero-width resampling interval can arise when every observed paired difference is zero. It supplies no equivalence guarantee for new seeds or questions.

## Learning curves

| Seed | Arm | Recorded correct at 0 / 30k / 60k / 90k (of 128) | Actual training tokens at those checkpoints | Normalized AUC |
|---:|---|---|---|---:|
| 151 | Fixed-8 | 69 / 69 / 69 / 69 | 0 / 30,000 / 59,990 / 89,722 | 0.5391 |
| 151 | Adaptive | 69 / 69 / 69 / 69 | 0 / 29,993 / 59,986 / 89,748 | 0.5391 |
| 151 | Random | 69 / 69 / 69 / 69 | 0 / 29,990 / 59,995 / 89,882 | 0.5391 |
| 173 | Fixed-8 | 69 / 69 / 69 / 70 | 0 / 29,998 / 59,988 / 89,654 | 0.5404 |
| 173 | Adaptive | 69 / 69 / 69 / 70 | 0 / 29,991 / 59,997 / 89,828 | 0.5404 |
| 173 | Random | 69 / 69 / 69 / 70 | 0 / 29,991 / 59,985 / 89,819 | 0.5404 |
| 197 | Fixed-8 | 69 / 69 / 69 / 69 | 0 / 29,996 / 59,860 / 89,985 | 0.5391 |
| 197 | Adaptive | 69 / 69 / 69 / 69 | 0 / 29,903 / 59,989 / 89,987 | 0.5391 |
| 197 | Random | 69 / 69 / 69 / 69 | 0 / 29,996 / 59,870 / 89,998 | 0.5391 |

![Recorded accuracy against actual cumulative training tokens](figures/dev015_learning.png)

Concentric markers show coincident arm scores at their observed token coordinates. AUC uses linear interpolation between the four observed evaluation points. Dividing by each trajectory's actual terminal token count gives average recorded accuracy over its training budget.

## Collection, optimization and compute

| Seed | Arm | Updates | Final group sizes 4/12 · 8/8 · 12/4 | Final mixed / groups | Short-cap updates | Training generated / optimized | Evaluation generated | Logical input | Worker min | Peak GiB |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 151 | Fixed-8 | 22 | 0 · 22 · 0 | 31 / 44 | 5 | 89,722 / 89,722 | 133,782 | 73,188 | 58.6 | 7.11 |
| 151 | Adaptive | 22 | 8 · 12 · 2 | 33 / 44 | 5 | 89,748 / 89,748 | 134,010 | 71,700 | 58.8 | 7.11 |
| 151 | Random | 22 | 5 · 12 · 5 | 29 / 44 | 5 | 89,882 / 89,882 | 134,000 | 71,820 | 59.5 | 7.11 |
| 173 | Fixed-8 | 22 | 0 · 22 · 0 | 29 / 44 | 5 | 89,654 / 89,654 | 133,623 | 74,172 | 59.5 | 7.11 |
| 173 | Adaptive | 22 | 2 · 15 · 5 | 29 / 44 | 5 | 89,828 / 89,828 | 134,307 | 74,560 | 59.6 | 7.11 |
| 173 | Random | 22 | 2 · 15 · 5 | 27 / 44 | 4 | 89,819 / 89,819 | 134,307 | 74,840 | 59.1 | 7.11 |
| 197 | Fixed-8 | 22 | 0 · 22 · 0 | 24 / 44 | 5 | 89,985 / 89,985 | 134,208 | 76,412 | 57.9 | 7.11 |
| 197 | Adaptive | 22 | 3 · 14 · 5 | 25 / 44 | 5 | 89,987 / 89,987 | 134,208 | 76,264 | 59.5 | 7.11 |
| 197 | Random | 22 | 5 · 13 · 4 | 22 / 44 | 5 | 89,998 / 89,998 | 134,208 | 75,812 | 58.0 | 7.11 |

![Allocation rates and compute by seed and arm](figures/dev015_allocation_compute.png)

At each milestone the shared budget rule reduces the per-response cap when a full update could exceed the remaining tokens. This permits exact whole-update accounting at the cost of more truncation near a checkpoint. Actual update counts and the number of distinct questions can differ.

| Arm, pooled descriptive counts | Prompt visits (unique within a seed) | Discordant probes | Uniform prompt given all eight extras | Uniform prompt ended mixed among discordant pairs | Final mixed groups per 1k training tokens |
|---|---:|---:|---:|---:|---:|
| Fixed-8 | 132 | 26 | 0 | 10 | 0.312 |
| Adaptive | 132 | 25 | 25 | 12 | 0.323 |
| Random | 132 | 26 | 17 | 5 | 0.289 |

| Arm, summed over seeds | Training collection and scoring, min | Optimizer update, min | Held-out generation and scoring, min | Total worker time, min |
|---|---:|---:|---:|---:|
| Fixed-8 | 81.6 | 16.9 | 76.3 | 176.0 |
| Adaptive | 83.2 | 16.8 | 76.7 | 177.9 |
| Random | 82.2 | 16.8 | 76.3 | 176.5 |

Total worker time also includes initialization, checkpointing and bookkeeping.

The completed learning arms generated **808,623 training tokens** and **1,206,653 greedy evaluation tokens**. They optimized **808,623** training tokens. Including the separate preflight, physical generation totaled **2,020,988** tokens with **670,000** logical input tokens. The learning series occupied the device for 8.85 hours, with peak PyTorch allocation 7.11 GiB on a 14.56 GiB Tesla T4. The displayed balance decreased by 11.80 existing compute units. The release check reported 0 active assignments.

## Scoring and independent review

The stratified blind audit selected 72 of 4,608 evaluation views and deduplicated them to 58 original-task cases. A reviewer must lock answer extraction before seeing the references. A subsequent non-independent Codex review covered both this packet and the 36 DEV-013 cases. Independent human adjudication remains open. [Audit sampling and packet hashes](dev015_audit_summary.json) · [Review findings and terminal-score sensitivity](final_report.md#what-the-scorer-review-changes)

| Arm | Evaluation answers | Unparseable | Truncated | Strict numeric cross-check coverage | Strict disagreements |
|---|---:|---:|---:|---:|---:|
| Fixed-8 | 1536 | 408 | 559 | 600 | 0 |
| Adaptive | 1536 | 408 | 563 | 600 | 0 |
| Random | 1536 | 408 | 563 | 600 | 0 |

The narrow cross-check covers a single closed terminal numeric box on an untruncated response with a numeric reference. Agreement is a restricted deterministic check. Mathematical correctness on the original task requires separate adjudication.

## Interpretation

The recorded-score comparison did not meet its prespecified exploratory margins against both controls.
The experiment measures the effect of the complete allocation rule, including outcome-dependent group size, probe reuse, budget-boundary truncation and optimizer dynamics. The registered bias example shows why equal prompt weighting cannot isolate a fixed-eight gradient effect. The finite Algebra population, three training seeds and extraction errors limit generalization. These results close the planned exploratory comparison. Independent scoring and a separately frozen confirmation would be needed for a mathematical-accuracy promotion claim.

[Registered protocol](dev015_design.md) · [Machine-readable learning results](dev015_results.json) · [Resource summary](dev015_compute.json) · [Post-hoc adapter and greedy-response measurements](dev015_policy_sensitivity.json) · [Execution and adjudication instructions](workflow.md#reproduce-dev-015-probe-reusing-learning)
