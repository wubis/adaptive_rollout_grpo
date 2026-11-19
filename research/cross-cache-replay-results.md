# Cross-cache replay validation

Date: November 19, 2026. This is a reproduction and post-hoc diagnosis of DEV-001 and DEV-002, not a new independent confirmation experiment.

**Finding:** batch uncertainty changes allocation in both response caches, but its final prediction advantage over round-robin reverses sign. No robust prediction or GRPO learning benefit is established.

## Inputs and matched conditions

| Input | Historical A100 cache | November 19 Colab cache |
| --- | --- | --- |
| Run | `replay.VgSpgmeu` | `replay.colab-20261119T172930Z` |
| Hardware | NVIDIA A100-SXM4-40GB | NVIDIA L4 |
| Questions / answers | 60 / 960 | 60 / 960 |
| Logged generated tokens | 261,309 | 254,673 |
| Recorded credited answers | 471 | 473 |
| Raw SHA-256 | `a4efe6183b39f5cef45edd3cda39f55b1e3c5d6cbb8776bc9b0bdf5990ee02ea` | `bcf1b38b760950f137d137349bbf679b87269a2266859a7244526e78677191e4` |

The configuration JSON objects are identical: Qwen2.5-Math-1.5B at the pinned revision, the same 60 Algebra questions and gold answers, generation settings, prompt-level seeds and 384-token cap. All 960 indexed response texts differ. Hardware differs, but this comparison does not isolate hardware as the cause of response differences.

Both raw files passed the current cache loader. SHA-256 values match their collection records. The same question set and previously inspected development outcomes are reused, so the second cache is not a new held-out question set. The historical collector's interrupted-run accounting also includes a separate conservative charge upper bound; logged available-response tokens in this table are not its full charged upper bound.

The current first-mix and batch evaluators were each run on both raw inputs. No new model responses, optimizer updates or GPU work were performed. Recorded labels were retained, including known scoring errors. The historical cache has not received the Colab cache's answer-specific partial corrections; those corrections cannot be transferred between different response texts.

## First-mix reproduction

| Arm | Historical A100 groups / 1,000 tokens | Colab L4 groups / 1,000 tokens |
| --- | ---: | ---: |
| Pooled cost | 0.6442 | 0.7711 |
| Prompt-specific token cost | 0.6442 | 0.7746 |
| Shrinkage cost | 0.6442 | 0.7711 |
| Prefix probability | 0.6360 | 0.7711 |

These are repeated-order replay totals, not accuracy or new generation. Median fold/order gain over pooled is zero for these arms in both caches. Known scorer errors and incomplete budget comparability prevent selecting a winner from aggregate yield alone.

## Batch-first reproduction

Lower Brier is better. Each cache uses the same 5 folds, 5 order seeds, initial probes, controls, token ceilings and hidden target indices 12–15. The evaluation target is the current verifier's reward, not independently adjudicated correctness or trained-model accuracy.

| Cache | Token ceiling | Uncertainty Brier | Round-robin Brier | Random Brier |
| --- | ---: | ---: | ---: | ---: |
| Historical A100 | 50% | 0.211200 | 0.212241 | 0.217308 |
| Historical A100 | 75% | 0.214486 | 0.212648 | 0.216639 |
| Historical A100 | 100% | 0.212891 | 0.211444 | 0.214327 |
| Colab L4 | 50% | 0.226689 | 0.221548 | 0.222595 |
| Colab L4 | 75% | 0.217027 | 0.218000 | 0.220877 |
| Colab L4 | 100% | 0.214466 | 0.215503 | 0.215675 |

Final Brier gain, defined as round-robin minus uncertainty, is **−0.001448** on the historical cache and **+0.001037** on the Colab cache. Uncertainty and its no-cost ablation produce identical action traces within each cache. The cached fixed-8 reference stops earlier and does not support an equal-spend learning comparison.

Repeated replay token totals are 898,112 versus 897,567 for historical uncertainty/round-robin and 898,971 versus 895,583 for Colab uncertainty/round-robin. Only 20/25 uncertainty pairs satisfy the descriptive realized-spend comparison rule in each cache. A shared ceiling is not exactly equal realized spend.

## Problem-level and decision diagnosis

| Cache | Improved questions | Worsened questions | Tied questions | Same-state choices differing from round-robin |
| --- | ---: | ---: | ---: | ---: |
| Historical A100 | 18 | 28 | 14 | 348 / 526 extra chunks |
| Colab L4 | 19 | 19 | 22 | 359 / 560 extra chunks |

Question-level counts average each question's contribution across five repeated orders. They are not independent statistical tests. The diagnosis reconciles their mean with the evaluator's aggregate Brier gap at every token checkpoint.

For `math-algebra-train-164` in the historical cache at order seed 53, the first eight rewards are all zero and the next four contain two successes. Uncertainty stops at eight observations (posterior mean 0.1); round-robin reaches 12 (posterior mean 0.214286). The four hidden diagnostic answers contain two successes. This is a specific missed-later-success case, not proof of a general failure rate.

For `math-algebra-train-198` in the Colab cache at the same order seed, uncertainty uses eight observations (7 successes, posterior mean 0.8); round-robin uses 12 (9 successes, posterior mean 0.714286). All four hidden diagnostic answers are credited. Fewer observations score better on this particular four-answer target. This illustrates why a small diagnostic sample should not be equated with true success probability or training value.

The two examples were selected after inspecting results. They motivate hypotheses; they are not a prespecified efficacy endpoint or a causal decomposition of the full cross-cache difference.

## Reproduce and inspect evidence

Use one external directory per input. Run the same commands for each response cache:

```bash
python3 -B analyze_replay_strategies.py \
  --rollouts PATH_TO_RUN/rollouts.jsonl \
  --output-dir artifacts/replay-strategies.NEW
python3 -B batch_allocation_replay.py \
  --rollouts PATH_TO_RUN/rollouts.jsonl \
  --output-dir artifacts/batch-NEW
```

For the problem-level diagnostic, create a comparison root with `historical-a100/` and `colab-l4/` subdirectories. Each contains `rollouts.jsonl` and the corresponding batch evaluator's output at `batch-reproduction/report.json`. Then run:

```bash
python3 -B research/diagnose_batch_replays.py \
  --root PATH_TO_COMPARISON_ROOT \
  --output artifacts/batch-diagnosis-NEW
```

For a portable code-only notebook, supply the path where the existing raw cache will be available in the target runtime. Relative paths are resolved against `--runtime-root`:

```bash
python3 -B scripts/build_batch_screen_notebook.py \
  --report PATH_TO_BATCH_REPORT/report.json \
  --rollouts artifacts/EXISTING_RUN/rollouts.jsonl \
  --output batch-reproduction.ipynb
```

The notebook verifies the raw input hash and reference behavior signature. It packages its dependencies and uses an isolated source directory, so a collaborator does not need the original notebook session or source checkout.

- Full saved replay reports: [historical first-mix](evidence/2026-11-19-cross-cache-historical-a100-first-mix.json.gz), [Colab first-mix](evidence/2026-11-19-cross-cache-colab-l4-first-mix.json.gz), [historical batch](evidence/2026-11-19-cross-cache-historical-a100-batch.json.gz), [Colab batch](evidence/2026-11-19-cross-cache-colab-l4-batch.json.gz).
- [Problem-level contributions](evidence/2026-11-19-batch-per-prompt.csv) and [diagnosis, selected traces and provenance](evidence/2026-11-19-batch-cache-diagnosis.json).
- Descriptive metadata in some earlier review artifacts was normalized for publication. [This mapping](evidence/2026-11-19-publication-metadata.json) distinguishes execution and publication file hashes; numerical results and review decisions are unchanged.

## Publication checks

The current source passed all 69 local tests with Python 3.13 and pinned Math-Verify 0.9.0 / ANTLR 4.13.2, with zero skipped tests. The portable code-only cell reproduced 125 arm runs and the exact reference behavior signature for each cache in isolated source directories. The raw-cache sensitivity runner also reproduced all three saved Colab scenarios (375 arm runs) without requiring the original notebook audit export. [Validation record](evidence/2026-11-19-publication-validation.json). These CPU checks establish reproducibility, not learning improvement.

## Decision

Retain both input identities and the negative result. Do not advance batch uncertainty as an established improvement on this evidence. Allocation research and measurement work continue in parallel; each next experiment needs its own hypothesis and matched controls. Actual learning value requires variable-size trainer integration and accuracy comparisons on questions reserved from method development.
