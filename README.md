# Does cost-aware rollout allocation improve GRPO?

A rollout is one sampled solution to a problem. Fixed-8 GRPO samples eight solutions per problem. VIGOR starts with two, then spends more draws on problems where correct and incorrect solutions both appear. Our extension, **CA-VIGOR**, uses the same schedule and divides the reward-variance score by predicted response length. We tested whether this saves training tokens while improving held-out math accuracy.

[Final report](deliverables/final_project_report.pdf) · [Presentation with speaker notes](deliverables/final_presentation.pptx) · [Paper summary](deliverables/vigor_paper_summary.pdf)

## What we found

**CA-VIGOR used 5.19% fewer training tokens than VIGOR at 256 rollouts. Fixed-8 had the highest mean sampled accuracy at the registered 95,000-token budget.** The table uses each run’s last evaluated checkpoint within that budget. All nine checkpoints completed eight optimizer updates.

| Method | Seed 961 | Seed 962 | Seed 963 | Mean sampled accuracy | Training tokens across seeds |
|---|---:|---:|---:|---:|---:|
| Fixed-8 GRPO | 84/128 | 76/128 | 83/128 | 63.28% | 249,991 |
| VIGOR | 80/128 | 75/128 | 85/128 | 62.50% | 254,903 |
| CA-VIGOR | 81/128 | 71/128 | 83/128 | 61.20% | 241,679 |

We trained Qwen2.5-1.5B-Instruct on multistep GSM8K questions and evaluated two sampled answers on each of 64 disjoint development questions. Cost savings held on all three seeds. Accuracy differences changed sign across seeds, so the experiment leaves a learning advantage unresolved. The official test set stayed sealed.

## Where to look

| Directory | Start here |
|---|---|
| [results/](results/) | [Learning curves](results/learning.png), [allocation and cost figure](results/mechanism.png), [per-question scores and paired intervals](results/results.json), and [compute ledger](results/compute.csv). |
| [research/comparison/](research/comparison/) | The [registered protocol](research/comparison/protocol.md), model–task screening, [shared training runner](research/comparison/train.py), and analysis for the nine runs. |
| [methods/](methods/) | The [progressive allocation schedule](methods/vigor.py) and [cost estimator](methods/cost_aware_vigor.py). |
| [deliverables/](deliverables/) | Course report, paper summary, editable LaTeX sources, and slides. |
| [research/](research/README.md) | A reading guide to the learner, historical pilots, and earlier allocation experiments. |

## Reproduce the results

To redraw both figures from the committed results, run the following from the repository root with NumPy and Matplotlib installed. This takes no GPU or model download.

```bash
python -m research.comparison.figures results
```

To rerun training on CUDA, follow the [pinned environment, model revision, seeds, and launch command](research/comparison/protocol.md#reproducing-the-completed-three-arm-study). The same section explains how to rebuild the JSON from locally preserved run archives. With the training and test dependencies installed, run the CPU suite with `python -m unittest discover -s tests -q`.
