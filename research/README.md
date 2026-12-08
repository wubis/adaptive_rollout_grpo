# Research guide

The [direct comparison](comparison/protocol.md) is the final experiment. Its training runner uses the allocator in [methods/vigor.py](../methods/vigor.py) and the prompt-weighted optimizer in [requalification/optimize.py](requalification/optimize.py). The nine runs are summarized in the [results directory](../results/).

## How the experiment developed

| Stage | What it established | Read |
|---|---|---|
| Early allocation studies | Tested replay, gradient-based selection, and probe reuse. The DEV identifiers correspond to entries in the experiment register. | [Experiment register](experiments.md) · [DEV-015 learning results](dev015_learning_results.md) |
| Learner and allocator controls | Checked fixed-eight learning on arithmetic and exercised the allocation pipeline. | [DEV-016 baseline](dev016_baseline_results.md) · [DEV-017 allocation results](dev017_allocation_results.md) |
| Initial VIGOR pilot | Implemented the paper’s schedule and the cost-aware ranking rule. | [VIGOR theory](final_project/vigor_theory.md) · [Cost model](final_project/cost_aware_vigor.md) · [Pilot registration](final_project/preregistration.md) |
| Long-form qualification | Verified the optimizer and identified a performance ceiling for Math-Instruct on GSM8K. | [Qualification results](requalification/README.md) |
| Direct learning comparison | Selected general Qwen Instruct and compared Fixed-8, VIGOR, and CA-VIGOR on three paired seeds. | [Protocol and reproduction](comparison/protocol.md) · [Final report](../deliverables/final_project_report.pdf) |

The root-level Python drivers and files under [scripts/](../scripts/) include the historical Colab, fixed-eight, and scoring workflows. Their commands, fixtures, and outputs are indexed in the [legacy workflow guide](history/legacy-workflows.md). The [project context](history/project-context.md) records earlier research decisions and course requirements.
