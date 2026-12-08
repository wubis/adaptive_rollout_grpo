# DEV-016 fixed-eight handoff

The fixed-eight learner passed the registered readiness gate for the tens digit of two-digit multiplication. Use the [frozen fixed-eight configuration](dev016_handoff.json) for this positive control. The selected AdamW rate is **1e-4**. The replications changed expected correctness from 12.72% to 38.58% (seed 223), and from 12.72% to 35.72% (seed 239). A new allocator study needs its own matched comparison. Long-form Algebra awaits independent adjudication and a learning-sensitive baseline. [Full gate evidence and compute](dev016_baseline_results.md)

## Measured configuration

Start in the repository root on the DEV-016 review branch. The hosted launcher checks out the exact worker for each stage. The multiplication worker is commit `954bc9e8fa9b8acde38c1f119adde852d786acbc`. The original addition preflight and historical adapter replay used `dc15dafd9e04b9b49caaa40832f12ec009f62609`. The Algebra prefix worker used `5a25669f7ecbbab7771a3b671bc55a84d3c9d7cb`. A subsequent host-side verifier replays rewards, costs, curve aggregation and gate decisions, checks checkpoint prefixes and verifies every downloaded checkpoint file.

| Setting | Executed multiplication control |
|---|---|
| Base and parameterization | Qwen/Qwen2.5-Math-1.5B at `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2`. FP32 eager, 1,089,536 trainable parameters, LoRA q_proj and v_proj, r=8, alpha=16, dropout=0, no bias. PEFT default A initialization, zero B. Non-reentrant activation checkpointing. |
| Optimizer and loss | AdamW, betas (0.9, 0.999), eps 1e-8, zero weight decay, constant LR, no KL penalty or grad clipping. On-policy clipped surrogate with ratio bounds 0.8–1.2, population-SD advantages plus 1e-6. One token per completion, mean across responses in each group, mean across prompts. |
| Batch and horizon | Eight prompts × eight independent draws, 64 responses and 64 generated training tokens per update. One batched backward, one optimizer step. Forty-eight steps, 384 unique training prompts, one epoch, 3,072 responses and 3,072 optimized tokens. Shared prompt prefixes lower physical forward cost. |
| Generation and reward | One unrestricted categorical next token, temperature 1, top_p 1, no top_k. Gold is the canonical tokenizer ID for the tens digit of the integer product. Any other token receives zero. Each response completes the task in one token. Binary reward has a second implementation based on indexing the decimal string of the product. |
| Evaluation | Screen on 48 development prompts, replicate on 96 different prompts at 0, 12, 24 and 48 steps. Per question, one greedy and eight categorical draws with a common evaluation stream across checkpoints. Primary endpoint is mean exact one-action success probability. Also report sampled accuracy, pass@4, digit extraction, reference log probability and KL(current ‖ initial) over the complete vocabulary. No reserved Algebra final data. |
| Accounting | Reserve whole groups before sampling. Charge all draws and greedy outputs, record training and evaluation separately, and reconcile every draw against its prompt. Shared input counts count each real prompt once per generation forward. Logical input counts repeat the prompt for each draw. These counters exclude backward compute. Prefix replay at 384 incurs zero additional generation. |
| Runtime | One Tesla T4 at 1.32 existing units/hour. Use the native Colab CUDA PyTorch build, Transformers 4.57.6, PEFT 0.17.1 and Math-Verify 0.9.0. Runtime versions and peak memory are in the measured results. |

The exact prompt has one trailing ASCII space after the final arrow, no chat wrapper and no output mask. The scorer and template implementation has SHA256 `0acf857b13b6185fced78ba8cf9c6890c098fd2081461d71b2017c654b1fbbd5`. The product registration has SHA256 `75c66519c4b4ba8faedb8ab2dcb2d269ac7359eef31ea508adc4db8b4123ef3a`. [Product task and splits](dev016_products.py) · [Parent protocol](dev016_protocol.json) · [Product registration](dev016_product_protocol.json)

```python
template = "Write just the tens digit of the product.\n23 * 48 -> 0\n56 * 27 -> 1\n{a} * {b} -> "
```

## Commands

Use the project's authenticated Colab CLI environment. A fresh host can use Python 3.12 and the following package versions. The remote T4 retains its native CUDA build of PyTorch.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'torch==2.15.0' 'numpy==2.5.5' 'matplotlib==3.10.0' -r requirements-study.txt -r requirements-control.txt
```

The following commands validate the code and rebuild the figure from the public aggregates.

```bash
mkdir -p artifacts
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B research/synthetic_replay_smoke.py
.venv/bin/python -m research.plot_dev016 research/dev016_product_results.json research/dev016_results.json research/figures/dev016_learning.png
```

A fresh, coordinated T4 reproduction of the multiplication screen and its eligible replications runs serially. The launcher uses a new private directory, checks the current rate and balance, verifies downloaded archives before normal release and reconciles the live assignment list. Each command below runs from the repository root.

```bash
.venv/bin/python -m scripts.reproduce_dev016 artifacts/dev016-product-NEW --product --session dev016-product-new
.venv/bin/python -m research.dev016_analysis artifacts/dev016-product-NEW artifacts/dev016-product-NEW/verified.json
```

The separate original registration includes the Algebra cap screen and addition preflight. Supply the retained DEV-015 archive directory to reproduce the zero-generation reference replay too. Without the archives, omit that option to execute the other stages. The default GPU-stage setup obtains the pinned public Algebra parquet. The earlier data and source identities stay intact.

```bash
.venv/bin/python -m scripts.reproduce_dev016 artifacts/dev016-first-NEW --session dev016-first-new --archives artifacts/dev015-downloads
.venv/bin/python -m research.dev016_history artifacts/dev015-downloads artifacts/dev015-verified artifacts/dev016-first-NEW/history.json
.venv/bin/python -m research.dev016_analysis artifacts/dev016-first-NEW artifacts/dev016-first-NEW/verified.json
```

For integration, start with the [allocator contract](allocator_interface.md). The text learner continues to accept `collect_groups` from `methods/probe_reuse.py`. The one-action learner exposes `draw` with explicit per-prompt counts and `objective` over finalized per-prompt rewards. Its batched fixed-eight gradients match serial accumulation on identical draws. The recovery test restores optimizer state, produces the identical next sampled update and rejects advanced ledgers or changed draw prefixes. The study runner starts each registered trajectory from the pinned base. Raw draws, token IDs, model factors and optimizer checkpoints are held in ignored local artifacts.
