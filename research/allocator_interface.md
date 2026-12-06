# Allocator interface v1

The trainer owns the policy, question order, seeds, scorer, optimizer, budgets, checkpoints and held-out evaluation. The allocator requests counts for the current training prompts. Its decision is recorded before the requested responses are sampled.

| Boundary | Contract |
|---|---|
| Input | Ordered prompt slots and an explicitly registered observable history. In DEV-015 this is two lists of four observed binary rewards and one seeded random bit. Gold, hidden solutions, future completions and held-out metrics are private to the trainer. |
| Decision | `methods.probe_reuse.extensions(arm, probe_rewards, coin)` returns the number of additional independent draws for each slot. Fixed-eight returns (4, 4). One draw belongs to exactly one prompt and one policy snapshot. |
| Generation | `collect(slot, phase, block)` returns prompt token IDs, four Completion objects and matched binary rewards. Each Completion retains generated token IDs, old policy token log probabilities, decoded text and termination status. Preserve EOS and exclude padding. Larger counts use multiple calls under the same policy. |
| Finalization | `collect_groups` returns (ordered groups, rewards). Each group is (prompt IDs, retained answers, advantages). Recompute advantages over the entire finalized group, using population SD plus 1e-6. Uniform groups contribute zero advantage and keep their prompt weight. |
| Optimization | Average the clipped surrogate over completion tokens, then responses within prompt, then prompts within update. Accumulate all microbatches before one AdamW step. Variable counts retain equal prompt weight. Use `memory_checkpointing.update(..., group_size=None)` for variable-sized text groups. |
| Accounting | Before dispatch reserve draws × cap against the ledger. Count every sampled token including EOS, every discarded draw and every probe. Charge evaluation separately. DEV-015 shortens all caps near its historical targets. DEV-016 uses complete updates with constant cap and a hard worst-case reservation. |
| Checkpoints | Publish the adapter, optimizer, RNG state, source/config identities, rollout-prefix digest and ledger at a clean boundary. An unresolved reservation or changed prefix precludes replay from that boundary. |
| Evaluation | Use separate manifests and seeded evaluation streams. Report actual cumulative training tokens on curves, and evaluation cost separately. Evaluation results never enter allocation or within-run early stopping. |

DEV-016's one-token positive control samples directly from the model's full next-token distribution. The caller can request independent counts for each slot and pass those draws to the same prompt-balanced objective. The answer grammar and token endpoint are specific to this control. Multi-token Algebra retains the legacy completion interface. A future allocator comparison requires its own registration and resource reservation.
