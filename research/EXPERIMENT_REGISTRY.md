# Experiment registry

Updated November 19, 2026. This is the shared index of rollout-allocation studies. Follow [workflow.md](workflow.md) for new experiments and [METHOD_INDEX.md](METHOD_INDEX.md) for implementations.

The identifiers for existing studies were assigned retrospectively. Repeated prompt-order seeds and partial-label sensitivities reuse data; they are not independent data replications. An experimental stage describes what was executed, not whether the method succeeded.

| ID | Stage | Method and matched comparison | Observed result | Next decision / outstanding review | Evidence |
| --- | --- | --- | --- | --- | --- |
| HIST-001 | Historical calibration completed | Pooled versus prompt-specific token-cost scheduling in the original first-mix environment. | Repository-reported zero dispatch changes and zero yield gain over pooled scheduling. | Original raw cache is now available and hash-validated; current first-mix reproductions are recorded in the cross-cache study. | [Baseline record](../PROJECT_CONTEXT.md) |
| DEV-001 | Development replay completed | Prefix-probability and shrinkage-cost rules versus pooled/token-cost scheduling and cutoff controls; prompt-disjoint cross-fitting. | Both added rules tied pooled decisions on the recorded-label run. A small token-cost difference changed under scorer corrections. | No established strategy ranking; resolve scoring sensitivity before independent confirmation. | [Protocol/results](experiment-log-and-research-roadmap.md), [implementation record](continuation-strategy-experiments.md) |
| AUDIT-001 | Targeted preliminary review and sensitivity analyses completed | Review of 84 selected answers; recorded labels versus explicit partial corrections; constrained headroom diagnostics. | Seventeen clear missed answers and two policy-sensitive cases identified. Partial corrections change allocation rankings. | Team adjudication and a complete common scoring contract remain outstanding. | [Audit record](scorer-audit-and-next-actions.md) |
| DEV-002 | Development replay completed; online training not started | Batch-first uncertainty versus matched round-robin/random controls, no-cost ablation and cached fixed-8 reference. | Allocation changed. Final Brier was 0.214466 versus round-robin 0.215503; the method was worse at the 50% token checkpoint. Cost/no-cost variants selected identical actions. | The historical-cache follow-up reverses the final advantage (0.212891 versus round-robin 0.211444). No robust prediction or learning benefit is established. | [Protocol/results](batch-allocation-results.md), [cross-cache follow-up](cross-cache-replay-results.md) |

## Next experiment

**DEV-003 is unassigned and has not started.** Before implementation, create `research/experiments/DEV-003-<method>.md` using the [workflow template](workflow.md#experiment-record-template). Specify one hypothesis, comparison environment, matched controls, input/fitting/evaluation manifests, compute ceilings, primary metric and advancement criterion.

Use a new identifier for a substantive method/configuration change. Append reproductions and label sensitivities to the relevant existing study. Report every planned compute checkpoint, including unfavorable and tied outcomes. Actual adaptive-versus-fixed-8 GRPO learning still requires trainer integration and held-out accuracy evaluation; a cached fixed-8 reference is a generation diagnostic.
