# Why the DEV-015 baseline had little sensitivity to learning

All nine original comparisons remain closed at their recorded endpoints. At 90k training tokens, fixed-eight, adaptive and random each scored 69, 70 and 69 of 128 across the three seeds. DEV-016 asks a different question about the ability of the common learner and evaluation to detect a change. [Original results](dev015_learning_results.md)

## Recovered fixed-eight evidence

Each of the three terminal ZIPs matched the previously published SHA256. Each AdamW state contained 112 parameter entries with finite nonzero aggregate first and second moments and step counter 22. The model had 1,089,536 trainable FP32 parameters in 56 q/v matrices' A/B factors (rank 8, scale 16/8, no bias, no dropout). PEFT initializes A randomly and B to zero. All 112 tensors moved in each run. The table gives the Frobenius norm across effective base-weight increments, including the LoRA scale. [Archive measurements](dev016_history.json) · [Factor-change calculation](dev015_policy_sensitivity.py)

| Seed | Train tokens | Mixed groups / 44 | Zero-gradient steps / 22 | Median grad norm | Maximum behavior log-probability error | Effective weight change | Terminal greedy sequences changed / 128 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 151 | 89,722 | 31 | 2 | .0240 | .000119 | .003876 | 1 |
| 173 | 89,654 | 29 | 4 | .0241 | .000096 | .003920 | 2 |
| 197 | 89,985 | 24 | 7 | .0183 | .000076 | .003884 | 0 |

DEV-015's preflight introduced the smoke optimizer with its historical full-parameter default of 1e-6. The comparison retained it with the LoRA loader and explicitly registered the rate. DEV-007 and DEV-011/012 instead instantiated AdamW from a LoRA profile at 1e-4. The code history establishes the call path. The repository contains no matched sweep or stability result justifying the reduction. DEV-011's gain at 1e-4 failed to replicate in DEV-012, so the rate alone cannot be credited for the historical outcomes. [DEV-015 optimizer](dev015_runtime.py) · [Historical default](../smoke_fixed8.py) · [LoRA control](dev007_learning_controls.md) · [Replication](dev012_seed_replication.md)

Each update visited two distinct prompts, one group of eight per prompt, one differentiable microbatch per response and one optimizer step after 16 backwards. There was one update pass over the collected batch, zero KL penalty, no loss scaler, no gradient norm clipping and no cross-update accumulation. The objective weights prompts equally and averages token scores within each response. Group reward standardization uses population SD plus 1e-6. The maximum log-ratio error implies all before-step ratios were within exp(±0.000119), entirely inside the [0.8, 1.2] clip interval. This checks the behavior snapshot. Divergence from initialization is a separate quantity. The 44 prompt visits were unique within each seed, covering 34.4% of its 128-question pool, for 352 responses. Adam moments can still move parameters on a zero-gradient step. [Update code](../smoke_fixed8.py) · [Original registration](dev015_design.md)

A new zero-generation replay measured each terminal adapter against initialization on eight historical held-out questions (1,148 reference-solution tokens). Full-vocabulary forward KL at 24 fixed reference prefixes averaged 5.05e-8, 8.52e-8 and 8.12e-8 nats for seeds 151, 173 and 197. Mean reference-token log likelihood shifted by +0.0000191, −0.0000248 and −0.0000291 nat respectively. This directly confirms very small policy movement on these observed states and gives no consistent reference-likelihood gain. Inferring movement across all sampled reasoning trajectories would require a different state population. [Replay implementation](dev016_reference.py) · [Reconciled results](dev016_results.json)

## Response censoring, validity and cost

| Fixed-eight population | Views | Median tokens | Hit cap | Unparseable | Recorded correct |
|---|---:|---:|---:|---:|---:|
| Unreduced training caps | 816 | 365.5 | 385 (47.2%) | 279 | 242 (29.7%) |
| Reduced training caps | 240 | 119.5 | 201 (83.8%) | 169 | 25 (10.4%) |
| Greedy development, hit 384 | 559 | 384 | 559 | 300 | 187 (33.5%) |
| Greedy development, reached EOS | 977 | 167 | 0 | 108 | 642 (65.7%) |

Five of 22 updates per seed used shorter caps, as low as 11 tokens. End-of-budget prompts differ from the other prompts, and harder questions may elicit longer answers. These are descriptive associations. At lengths 1–96, 97–192, 193–288 and 289–384, recorded greedy correctness was 12/36, 365/532, 169/253 and 283/715 respectively. These repeated views are clustered by question, seed and checkpoint. Evaluation consumed 401,613 of the three fixed-eight arms' 670,974 generated tokens. The paired fresh-prefix screen measures additional completions after token 384 directly. [Historical analysis](dev016_history.json) · [New study results](dev016_baseline_results.md)

The DEV-015 non-independent audit found 56 agreements, 13 missed correct, one false credit and two unresolved views of 72. All 13 missed correct were unparseable. DEV-013 found three missed correct, one false credit and two unresolved of 36. Neither audit is independent ground truth. Symbolic equivalence cannot by itself identify which expression answers the original question or whether an interrupted derivation supplies a final answer. V3's restricted exact checks do not cover the entire population. The new exact-task reward defines its target completely and can be checked independently with integer arithmetic. The general Algebra scorer remains v2. [Scorer review](dev013_dev015_scorer_review.json) · [Validation of the earlier scorer proposal](dev005_scorer_validation.json)

## Published training environments

| Study and model | Training scale and budget | Reward, objective and evaluation |
|---|---|---|
| DeepSeekMath-RL, instruction-tuned 7B | Policy LR 1e-6, 64 samples/question, batch 1,024 as reported, max length 1,024, one policy update after exploration, about 144k training questions. The paper does not give a device count for this RL setting. | Learned reward model with iterative refresh, GRPO sequence means, KL coefficient .04. Reports GSM8K and MATH chain-of-thought accuracy. [§4.2](https://arxiv.org/html/2402.03300#S4.SS2) · [Official release](https://github.com/deepseek-ai/DeepSeek-Math) |
| DAPO, Qwen2.5-32B base | AdamW 1e-6, 20-rollout-step warmup, 512 prompts × 16 responses, 16 optimizer updates per rollout step. Cap 20,480. Project reports 128 H20 GPUs. | Integer-answer dataset, rule reward, token-level policy loss and overlength shaping. AIME average over 32 sampled evaluations. [§4.1](https://arxiv.org/html/2503.14476#S4.SS1) · [Official implementation and hardware](https://dapo-sia.github.io/) |
| Dr. GRPO, Qwen base models including 1.5B and 7B | AdamW 1e-6, eight responses, cap 3,000, one proximal epoch. Official example uses train batch 128 and 20 prompt epochs. Eight A100 GPUs, about a day as reported. | Math-Verify outcome reward. Removes response-length and group-SD normalization. Tracks benchmark accuracy and generation length. [Appendix G](https://arxiv.org/html/2503.20783#A7) · [Official training command](https://github.com/sail-sg/understand-r1-zero) |
| VIP, Qwen2.5-Math-1.5B/7B and Llama-3.2-3B-Instruct | Two epochs, 512 prompts, 512 minibatch, 1e-6, 20 warmup steps, max 10,240. Fixed and variable rollout budgets. Runtime breakdown reports single-GPU component timings. | DAPO-MATH-17k, RLOO and Dr. GRPO, AIME pass/mean/majority at 32. [§6 and Appendix C](https://arxiv.org/html/2602.01601) · [Official code](https://github.com/HieuNT91/VIP) |
| SARA, R1-Distill-Qwen-1.5B and Qwen2.5-3B | GRPO at 1e-6, 64 effective groups × eight, cap 4,096, 300 MATH updates or 120 Countdown updates. Single GPU, bf16 vLLM generation. | Binary verifiable correctness, KL .001, clip .2. Reports mean sampled pass@1 across 16, rollout and token costs. Specific GPU model and LoRA rank are unspecified in Appendix E. [Experimental configuration](https://arxiv.org/html/2607.26253#A5) |

A numerical LR shared with a published policy recipe gives little information about the change to a rank-eight adapter with initially zero B factors. Published environments also visit more questions per update, allow substantially more reasoning tokens or optimize different losses. Their sampled evaluations can detect changes below a greedy decoding boundary. These differences motivate separate measurement of movement, learning and reward reliability. A larger batch or a longer cap alone has yet to establish a learning benefit on this project's Algebra population.
