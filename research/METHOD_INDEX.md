# Method and file index

Updated November 19, 2026. The historical baseline is commit `4bd032781920bbba36e4d32d326d63db3b829011`. This index describes current code paths; archived experiments retain the names and hashes used during their execution.

## Repository responsibilities

| Location | Responsibility |
| --- | --- |
| Root Python modules and JSON manifests | Generation, scoring, replay, training drivers and frozen study settings. |
| `methods/` | Allocation rules separated from the replay environment. |
| `tests/` | Calculation, leakage, accounting, baseline and command-line checks. |
| `scripts/` | Colab packaging and execution utilities. |
| `research/` | Shared workflow, experiment designs, analysis scripts and results. |
| `research/evidence/` | Versioned selected evidence, provenance and compressed historical traces. |
| `artifacts/` | Generated run directories and complete raw inputs/outputs; availability is separate from a source clone. |

## First-mix collection environment

The scheduler chooses between four independent answers for a new prompt and four more answers for a uniform-reward group. It closes a group at the first observed mix and caps groups at 16. All generated tokens, including discarded uniform groups, are charged.

| Strategy / component | Implementation | Function |
| --- | --- | --- |
| Pooled-cost scheduling | [`replay_feasibility.py`](../replay_feasibility.py) | Existing state-level mix probability divided by pooled next-chunk token cost. |
| Token-cost scheduling | [`replay_feasibility.py`](../replay_feasibility.py) | Same probability, with prompt-history mean length as the cost estimate. |
| Cutoff 4/8/12/16 | [`replay_feasibility.py`](../replay_feasibility.py) | Simple collection controls with the same chunk/first-mix mechanics. |
| Shrinkage cost | [`replay_strategies.py`](../replay_strategies.py), `run_strategy` | Blend prompt-specific and pooled cost estimates. |
| Prefix probability | [`replay_strategies.py`](../replay_strategies.py), `fit_strategies` / `run_strategy` | Adjust mix probability using supported observed-truncation strata. |
| Shared development evaluation | [`analyze_replay_strategies.py`](../analyze_replay_strategies.py) | Prompt-disjoint fitting, fitting-only control selection, same-state decisions and JSON/CSV/Markdown reports. |

## Batch-first environment

Probe all prompts with four answers, then allocate extras across all groups, including already-mixed ones. The executed screen caps allocated answers at 12 and holds aside indices 12–15 as prediction targets. Its controls share that environment.

| Component | Implementation | Function |
| --- | --- | --- |
| Beta-Bernoulli uncertainty rule | [`methods/batch_uncertainty.py`](../methods/batch_uncertainty.py) | Rank expected posterior-variance reduction per pooled expected token. |
| Matched replay and controls | [`batch_allocation_replay.py`](../batch_allocation_replay.py) | Uncertainty, no-cost ablation, round-robin, random and cached fixed-8 reference; shared probes and token accounting. |
| Partial-label sensitivities | [`run_batch_screen.py`](run_batch_screen.py) | Replay recorded and explicitly defined partial correction scenarios. |
| Code-only Colab reproduction | [`scripts/build_batch_screen_notebook.py`](../scripts/build_batch_screen_notebook.py) | Package current source for a runtime that already holds the required cache. |

`research/diagnose_batch_replays.py` reconciles per-prompt Brier contributions at all token checkpoints across the two saved replay reports. See [cross-cache results](cross-cache-replay-results.md).

## Generation, learning and evidence

| Component | Implementation / record | Role |
| --- | --- | --- |
| Cache collection | [`collect_replay.py`](../collect_replay.py), [`calibration_study.json`](../calibration_study.json) | Frozen-policy ordered answer collection. |
| Answer scoring | [`verifier.py`](../verifier.py), [`verifier_v2.py`](../verifier_v2.py) | Versioned extraction and equivalence checks. |
| Actual fixed-8 training | [`pilot_fixed8.py`](../pilot_fixed8.py), [`smoke_fixed8.py`](../smoke_fixed8.py), [`fixed8.py`](../fixed8.py) | Optimizer updates and in-memory before/after evaluation with eight answers per prompt. |
| Full development notebook | [`scripts/build_colab_notebook.py`](../scripts/build_colab_notebook.py) | Source snapshot, collection and strategy analysis. |
| Synthetic smoke | [`synthetic_replay_smoke.py`](synthetic_replay_smoke.py) | Deterministic implementation checks with artificial data. |
| Historical/new study record | [Research log](experiment-log-and-research-roadmap.md) | Protocols, numerical results and scope of evidence. |
| Scorer review | [Audit record](scorer-audit-and-next-actions.md) | Targeted preliminary judgments and partial-label sensitivity; independent team adjudication pending. |
| Proposed methods and batch results | [Method review](new-allocation-methods.md), [batch results](batch-allocation-results.md) | Research proposals versus executed implementation. |

Actual adaptive-versus-fixed-8 training, checkpoint persistence and independent checkpoint evaluation are integration tasks listed in [workflow.md](workflow.md). CoBA-RL and ARRoL remain proposed methods.

## Naming and historical reproducibility

| Previous path | Current path |
| --- | --- |
| `candidate_replay.py` | `replay_strategies.py` |
| `candidate_development.py` | `analyze_replay_strategies.py` |
| `tests/test_candidate_replay.py` | `tests/test_replay_strategies.py` |
| `tests/test_candidate_development.py` | `tests/test_analyze_replay_strategies.py` |
| `research/synthetic_candidate_smoke.py` | `research/synthetic_replay_smoke.py` |
| `research/synthetic-candidate-smoke.json` | `research/synthetic-replay-smoke.json` |

Imports, CLI references and notebook builders use current names. Archived result fields such as `candidate_scores` and `candidate_equal_prompt_brier` are retained for schema compatibility and numerical comparison. `research/evidence/` preserves historical filenames, execution source hashes and measured results. Publication-only metadata changes are mapped in [the metadata manifest](evidence/2026-11-19-publication-metadata.json); they do not change scores or review decisions. Module renaming does not revise a recorded experiment’s provenance.

For current procedures and status reporting, use [workflow.md](workflow.md) and the [experiment registry](EXPERIMENT_REGISTRY.md). The root README retains its original baseline instructions.
