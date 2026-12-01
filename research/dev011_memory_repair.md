# DEV-011: memory repair and fresh fixed-eight learning

DEV-010 failed at update eight after seven completed updates. The traceback identifies the training forward/log-softmax allocation, not a GPU-allocation failure. Its local telemetry records 61,527 generated tokens including prior screens, 1,158.41 supervised seconds, initial credited score 35/64 and no terminal endpoint. Full raw responses/checkpoints were not recovered before the Colab assignment disappeared. This stays an incomplete, partially preserved study; no performance conclusion follows.

This separate, preregistered repair keeps the original generator, advantages, GRPO loss, optimizer, FP32 eager-attention model and fixed final-answer-v2 rewards. It enables non-reentrant activation checkpointing during updates and returns to eval mode for generation. Both dropout modules and attention dropout must be zero. The pinned [Transformers checkpoint layer](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/modeling_layers.py) dispatches recomputation only in training mode; merely enabling the flag while retaining eval mode would not solve activation memory. Three CPU small-Qwen/LoRA updates match ordinary loss, gradients, parameters and AdamW state within the fixed tight tolerance.

Generation retains eight responses per question. Microbatch size uses input length only: eight up to 512 tokens, four through 1,024 and two above that. Questions and outcomes are never filtered. Before new model generation, stress the prior OOM input and the longest encoded new input with two groups of eight fixed, distinct 384-token fixture completions. Their 6,144 optimized tokens are synthetic, not generated answers or efficacy evidence. Require a finite nonzero original update and unchanged log-probability agreement; exactly restore initialized trainable weights and create a fresh optimizer afterwards.

The [fresh manifest](dev011_manifest.json) uses seed 5789 and excludes all 636 previous assignments/texts. There are forty training questions with level counts 10/15/15 and sixty-four development questions with counts 16/24/24. This prevents the failed partial run's inspected questions from serving as new confirmation. Reserved final data remains unused.

The new study's ceiling is **196,608 generated tokens and 3,600 supervised seconds**, including initial loading and at most 240 seconds of zero-generation memory verification. Earlier DEV-009/010 costs remain separately reported, not refunded or relabeled. Evaluate the same questions at 0/10/20, twenty the sole primary. Keep all twenty updates/all sixty-four pairs, nondegenerate baseline, four net extra credited questions and exact paired one-sided p<=0.05. Positive remains held for independent scoring/replication; incomplete or ceiling stays inconclusive. No outcome-driven replenishment, shorter endpoint or extra time is allowed.

Save adapter, optimizer, RNG, consumption and response prefixes after **every** completed update, including step zero. Publish each snapshot atomically with its SHA256, then retrieve and verify it locally while learning continues. A detached worker is independently supervised, and the complete result archive is also retained. Raw snapshots, reviewer/account information and logs remain ignored artifacts. Higher-memory A100/H100/L4 requests did not yield an allocation in this attempt; a T4 was obtained.

The T4 stress passed on input lengths **859/840**, each with eight fixed 384-token fixtures: **6,144 synthetic optimized tokens, zero generated answers**, finite gradient 0.00761468, zero rollout/training log-probability discrepancy and a nonzero parameter update. Peak allocated memory was **7,129,582,080 bytes (6.64 GiB)**. Verification took 72.96 seconds excluding initial loading; initialization was restored exactly and its optimizer discarded. This establishes the repaired training path on the stress shape, not strategy efficacy. All 200 local tests and all 51 tests in the isolated/remote execution package pass.

## Completed result

All **twenty updates and all three sixty-four-question evaluations** completed without another OOM. Recorded scores at steps 0/10/20 were **26/31/32 of 64**. The primary step-20 comparison has **six wins, zero losses**, a six-question gain (9.375 percentage points) and exact one-sided paired **p=0.015625**. It clears the registered recorded-signal margins. Decision: **hold for independent scoring and replication**, with no allocator promotion or established mathematical-accuracy improvement. Step ten remains secondary; it was not selected instead of the terminal checkpoint.

Actual generation was **143,702 tokens**: **90,019 training/optimized** and **53,683 evaluation**. Logical input was **48,791 tokens** (34,400 training and 14,391 evaluation), independently reproduced from the pinned tokenizer. All forty training groups and all 320 responses were retained, including six uniform groups; 34 groups were mixed. There were 127 truncated and 117 recorded-unparseable training responses. Evaluation unparseable counts were 22/18/18, and truncation counts 31/26/26. These are scorer/termination observations, not independent mathematical judgments.

Whole supervised time was **2,693.50 seconds**, including loading and memory verification, against 3,600. The common main loop used 2,561.20 seconds. Peak training allocation was **8,482,036,224 bytes (7.90 GiB)**; maximum rollout/training log-probability error was **0.0000988245**, below 0.01, and clipping was zero. The memory fixture's separate synthetic optimizer step was reset before the twenty real updates; its tokens are not generated completions.

All **21 adapter/optimizer/RNG/response-prefix snapshots** were downloaded and SHA256-verified during execution. The complete 241,246,148-byte archive was then retrieved, its remote/local SHA256 matched, and all 37 execution-package files were rechecked remotely. A separate CPU reconciliation reproduced all **512 recorded rewards/statuses**, raw token totals, prompt/group membership, optimized-token counts and checkpoint hashes; all saved trainable tensors are finite and 112 changed from initialization to the endpoint. Reproducing the same scorer does not validate its mathematical labels. The runtime was released and zero active assignments confirmed.

Result archive SHA256: `93a5634dad0b21b0c9bb2b2cc62b01a1772c941d8ca7bf1992802ddf32429cf6`. Execution-package SHA256: `cd9e013c2df120fe90caa1394c4186aca65a31fdc2324289fe26f989182c797f`. Raw archives, snapshots, account/control logs and detailed reconciliation stay local under ignored `artifacts/`.

The next decision is to use this stable, measurable fixed-eight learner as infrastructure for a separately specified adaptive-versus-fixed comparison. The adaptive gradient-utility statistic/controller has not yet been implemented or validated. Its fitting/reference split, overhead, counts, common starting policy, matched actual compute and numeric margins must be frozen before a new comparison. Independent original-task scoring and seed replication remain necessary before promoting any apparent benefit. Earlier failed replay methods are not revived by this control result, and no reserved final evaluation was performed.

**Replication update:** [DEV-012](dev012_seed_replication.md) completed both
registered new seeds; each changed 26→25/64. The positive recorded discovery signal
above did not replicate. Retain it as a single-run observation and retain the
repaired infrastructure, without claiming robust mathematical improvement or
choosing the best seed for promotion.

Reproduce the exact private input config from the pinned public dataset and versioned plans, without needing another person's raw cache:

```bash
python -B research/prepare_memory_study.py \
  --source artifacts/inputs/algebra-train.parquet --output artifacts/dev011-config-NEW.json
```

The command rejects a changed dataset or config hash and cannot overwrite an existing output. Preparing inputs does not allocate a GPU or repeat the completed study.
