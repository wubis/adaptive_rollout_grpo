# DEV-009: twenty-update fixed-eight diagnostic

Registered before new GPU generation. The hypothesis is that the existing shared learner can complete a longer stable trajectory and produce a measurable **recorded-reward** learning curve. Known scorer misses prevent interpreting that curve as established mathematical accuracy or allocator superiority. DEV-008's preliminary audit and its unmet independent-readiness gate remain unchanged; this is a separately scoped diagnostic, not a passed or relaxed audit.

Use [fixed settings](dev009_fixed8_diagnostic.json), the unchanged DEV-008 prepared 40/64 selection and its 532 exclusions. These questions were assigned but have no generated study responses. Do not use reserved final data. The baseline is the same policy's step-zero greedy scores; evaluate the same 64 questions at steps 10 and 20, with step 20 the sole primary endpoint. Preserve every response and adapter/optimizer/RNG checkpoint for later blinded review.

Reuse `smoke_fixed8.load_policy`, `generate`, `generate_greedy_batch` and `update_policy`, `fixed8.group_advantages`, and the original pilot's totals helper through the existing warm-up orchestration. Keep the fixed FP32 LoRA q/v rank-8/alpha-16 profile, eight answers per question, two questions per update, sampling seed 3109, initialization seed 83, 384-token cap, AdamW 1e-4 and unchanged final-answer-v2 reward. No adaptive allocation, scorer patch or best-checkpoint selection is introduced.

The **combined preflight plus learning ceiling is 196,608 generated tokens and 3,600 supervised seconds**, including model loads. One representative preflight gets at most 7,680 tokens and 300 seconds: two old DEV-007 training questions, eight responses each, and four old evaluation questions. Alternating synthetic rewards test numerical updates only. The fixed forecast uses measured load/update/evaluation times, factor 1.15 and 90 seconds for checkpoints. Main training starts only if it fits the remaining allowance. Debit actual preflight consumption before the main worker; all reservations, incomplete/discarded responses and uniform groups remain charged. Log setup, transfer and allocated-runtime duration separately.

Run exactly twenty updates at most once. Require all 64 paired endpoints and a baseline strictly between zero and ceiling. Preserve the previous recorded-signal margins: at least four net extra credited questions and one-sided exact paired p<=0.05 at step 20. Even a positive result is **recorded signal only, held for independent scoring and replication**. A supported failed margin is a failed recorded-reward screen. Incomplete learning/evaluation or a degenerate baseline is inconclusive. Never reduce support, extend the deadline, choose step ten, refill questions or repeat training after seeing outcomes.

Stop for identity violations, memory failure, nonfinite updates, log-probability mismatch, an unfittable reservation or the deadline. A separate parent supervises both phases, preserves partial ledgers and creates a local result archive. New modules and exact source bytes must be included in an explicit package and verified remotely before execution. Raw responses, checkpoints, runtime/account metadata and execution bundles stay under ignored `artifacts/`; only reviewed source, settings, tests and this concise record are candidates for Git.

Commands after local tests and a live account/CUDA check:

```bash
python -B fixed8_diagnostic.py prepare \
  --config artifacts/dev008-warmup-config.json \
  --archive artifacts/dev007-final-results.zip \
  --audit artifacts/dev008-score-audit-v2/diagnostic-report.json \
  --output artifacts/dev009-package-NEW
python -B fixed8_diagnostic.py run \
  --plan artifacts/dev009-package-NEW --output artifacts/dev009-run-NEW
```

## T4 execution adjustment before diagnostic-question generation

The first T4 preflight completed one functional update and four old-question evaluations: 5,461 generated tokens and 206.51 supervised seconds. Its main-run forecast was 3,907.35 seconds, exceeding the remaining 3,393.49; it stopped before any new diagnostic-question generation. Preserve that resource abort and its archive SHA256 `bb0f3b524423ad2a85317e59e0ca979a46e75250c834dd51e03aba6277afb5e4`.

[The execution adjustment](dev009_t4_execution.json) changes generation microbatch four to eight through the original sampler and disables unused TensorFlow imports. It preserves the model, learner, eight responses per question, dataset/order, scorer, 384-token main cap, twenty-update target and statistical thresholds. Register this before main-study responses. Carry all prior tokens/time; a short eight-response/192-token probe uses only the remaining 2,219 preflight tokens and 93.49 preflight seconds. The combined study limits remain 196,608 tokens and 3,600 supervised seconds; the main learning attempt remains one.

The optimized forecast retains factor 1.15 and the checkpoint allowance, using measured eight-response decode time, the earlier full-length update time and the earlier greedy-batch time. If it still cannot fit, report resource-limited inconclusive without reducing the endpoint or resetting consumption. Raw prior/probe ledgers are retained separately and aggregated once. No adaptive method or scorer is promoted.

```bash
python -B fixed8_diagnostic_t4.py prepare \
  --base artifacts/dev009-package-v2 --carry artifacts/dev009-resource-v1.results.zip \
  --output artifacts/dev009-package-t4-NEW
python -B fixed8_diagnostic_t4.py run \
  --plan artifacts/dev009-package-t4-NEW --output artifacts/dev009-t4-run-NEW
```

The v2 generation probe passed at 1,287 tokens and 48.61 additional supervised seconds. Its forecast of 3,362.59 seconds narrowly exceeded 3,344.88 remaining, so it also stopped before diagnostic-question generation. Cumulative usage is 6,748 tokens and 255.12 seconds; no main learning attempt has been made.

The [cached execution registration](dev009_cached_execution.json), fixed before main responses, additionally uses evaluation batches of eight and retains the unmodified probe model for the main learner. A repeated greedy eight-question/48-token probe verifies deterministic token IDs; its worst-case 768 tokens and model loading must fit the remaining 932 preflight tokens and 44.88 preflight seconds. No optimizer update occurs in this final probe. The initialized policy remains in memory; main learning creates its fresh optimizer, runs step-zero evaluation, then applies the original rollout seed. The safety factor, checkpoint allowance, twenty updates, sixty-four questions, score margins and combined 196,608/3,600 limits remain unchanged. Both prior resource aborts remain preserved and charged.

The final repeated-greedy probe consumed another 692 tokens / 43.83 seconds, bringing all three screens to **7,440 tokens / 298.95 seconds**. Its forecast was 3,854.44 seconds, so it also stopped before new diagnostic-question generation. These are resource-screen failures, not evidence that fixed-eight or an adaptive method failed to learn. No main learning occurred in DEV-009. [DEV-010](dev010_bounded_fixed8.md) separately attempted the bounded main run; [DEV-011](dev011_memory_repair.md) repaired its memory/preservation failures and completed learning. The versioned runtime sources remain dependencies of the sealed execution packages.
