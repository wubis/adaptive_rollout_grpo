# Adaptive Rollout Budgeting for GRPO

The three-seed long-form comparison is complete. At a 95,000-training-token budget on multistep GSM8K development questions, mean sampled pass@1 was **63.28% for Fixed-8, 62.50% for VIGOR and 61.20% for CA-VIGOR**. Cost awareness saved 5.19% of training tokens at 256 rollouts across seeds. Accuracy differences varied in sign. [Report](deliverables/final_project_report.pdf) · [Presentation and notes](deliverables/final_presentation.pptx) · [Results by seed and question](research/comparison/results.json) · [Protocol](research/comparison/protocol.md)

## Historical pilot and qualification

The final project branch asks whether accounting for generation length inside VIGOR improves held-out mathematical accuracy per generated training token. The three arms share one learner on GSM8K. Fixed-eight samples uniformly, VIGOR refines the high-variance half of each active set, and CA-VIGOR ranks by variance per predicted token. The four-round schedule follows the COLM 2026 paper. The T4 LoRA setup and explicit numerical submission adapt its training recipe. [Theory](research/final_project/vigor_theory.md) · [Cost model](research/final_project/cost_aware_vigor.md) · [Registration](research/final_project/preregistration.md)

On GSM8K, fixed-eight went from 11/16 to 11/16 at 1e-05 (46,270 training tokens) and 11/16 to 11/16 at 0.0001 (46,440 training tokens). Neither rate gained the registered two correct answers. The three-seed comparison stopped at its qualification gate, leaving held-out accuracy per token unresolved. In paired one-update checks, fixed-eight, VIGOR and CA-VIGOR spent 11,142, 10,942 and 11,852 training tokens respectively for 64 responses each. CA-VIGOR redirected the deepest expansion to a prompt with a shorter initial length forecast and spent 910 more tokens than VIGOR (+8.3%) on this batch. [Project report](deliverables/final_project_report.pdf) · [Paper summary](deliverables/vigor_paper_summary.pdf) · [Presentation with notes](deliverables/final_presentation.pptx) · [Reproduction](research/final_project/reproducibility.md) · [Compute ledger](research/final_project/compute_ledger.csv)

The [long-form requalification study](research/requalification/README.md) contains the frozen cap experiments, original response IDs, verifier reviews, random-control replay and optimizer diagnostics. [Prospective protocol](research/requalification/protocol.md)

## Earlier experiments

This project studies how to spend a fixed generation budget when post-training a language model on math problems with Group Relative Policy Optimization (GRPO). A **rollout** is one sampled answer to a prompt. The fixed-8 baseline samples eight answers per prompt, checks each final answer, and uses their relative rewards to update the model.

Uniform rewards give a prompt zero reward-derived gradient. This project asks whether spending the next responses on a different prompt improves **held-out accuracy at the same cumulative number of generated training tokens**. A higher mixed-group count is a collection metric. The learning comparison must measure the trained model.

**On-policy result (DEV-015).** The mean terminal differences were **+0.00 percentage points against fixed-8** and **+0.00 against randomized depth**. Each of three paired seeds trained Qwen2.5-Math-1.5B to within 0.5% of 90,000 generated training tokens and evaluated the same 128 fresh Algebra questions. All three policies received identical terminal rewards question by question within each seed. A subsequent Codex review found 13 missed correct answers and one false credit among 70 resolved sampled evaluation views. Two further views were unresolved. Independent human adjudication is pending. [Scorer review](research/final_report.md#what-the-scorer-review-changes) [Learning curves and costs](research/dev015_learning_results.md) · [Final research report](research/final_report.md) · [Reproduce DEV-015](research/workflow.md#reproduce-dev-015-probe-reusing-learning)

**Earlier results.** The first-token gradient predictor missed its prespecified screen on 36 decision prompts (Spearman 0.187, 95% interval −0.139 to 0.463) and lost to both random allocation and round-robin on paired extension value. A second screen used all 1,089,536 trainable LoRA coordinates on 16 prompts and 576 fresh T4 responses. It also lost to both controls (rho −0.234, interval −0.694 to 0.262). Neither qualified for a paired adaptive training trial. The fixed-8 discovery run rose from 26 to 32 recorded correct answers out of 64. Two replication seeds both went from 26 to 25. Mathematical adjudication remains open. The final report contains the results, cost accounting, learning curves and resource limitations. [Final research report](research/final_report.md) · [Experiment register](research/experiments.md) · [Reproduction instructions](research/workflow.md#reproduce-the-gradient-value-studies)

For the current checkpointed learning workflow, start with [the reproduction and handoff guide](research/fixed8_handoff.md). It rebuilds frozen inputs from the public dataset, packages untracked runtime modules explicitly, provides individual Colab steps and verifies per-update recovery. A Git pull contains source/settings/tests, not trained weights, raw responses or a live runtime. See [the seed repetitions](research/dev012_seed_replication.md) before treating the single positive discovery run as robust improvement.

## Quick start

Run these commands from the repository root.

### Local tests

The full learning suite also uses PyTorch, Transformers and PEFT. Install the pinned learning dependencies in an existing Python environment, then run the suite. The gradient-study suite was run locally with PyTorch 2.15.0. The Colab T4 study used PyTorch 2.14.1 with CUDA 13.0.

```bash
python -m pip install -r requirements-study.txt -r requirements-control.txt
mkdir -p artifacts
python -B -m unittest discover -s tests -v
```

With the original smoke and cap-comparison logs present locally, re-score both runs on CPU. The output goes to the ignored `artifacts/fixed8.verifier-review/` directory.

```bash
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  python -B rescore_fixed8.py
```

### One update on Colab

You’ll need `uv` and a Colab account with access to an A100 runtime. The official CLI prompts for Google sign-in on first use.

```bash
uv tool install google-colab-cli
bash scripts/run_colab_smoke.sh A100
```

If sign-in raises `Scope has changed` and the granted scopes include `colaboratory` and `userinfo.email`, run the following in your Terminal. Open the URL it prints and paste the new authorization code back into the same prompt. Then rerun the smoke command. [Colab CLI issue #116](https://github.com/googlecolab/google-colab-cli/issues/116)

```bash
OAUTHLIB_RELAX_TOKEN_SCOPE=1 colab --auth=oauth2 sessions
```

The runner checks the local tests, provisions a VM, verifies CUDA, and installs the pinned dependencies. The driver loads the pinned Qwen2.5-Math-1.5B base checkpoint, generates one pre-update evaluation answer and eight completions for each of three validation update prompts, and runs one optimizer step. The evaluation prompt is separate from the prompts used for the update. The runner retrieves the logs and releases the VM on exit. [Official Colab CLI](https://github.com/googlecolab/google-colab-cli)

If CLI 0.7.5 provisions the VM but reports `Connection was lost` at the CUDA check, retry with a Colab-aware Jupyter kernel client in a temporary directory. This keeps the installed CLI environment intact. [Jupyter kernel client 0.15.0](https://pypi.org/project/jupyter-kernel-client/0.15.0/)

```bash
kernel_dir=$(mktemp -d)
uv pip install --python "$(command -v python3)" --no-deps \
  --target "$kernel_dir" 'jupyter-kernel-client==0.15.0'
PYTHONPATH="$kernel_dir" bash scripts/run_colab_smoke.sh A100
```

### Compare generation caps

Run `bash scripts/run_colab_smoke.sh A100 --compare-caps` to compare 192 and 384 tokens on the three validation update prompts. [The comparison driver](compare_fixed8_caps.py) samples eight completions per prompt per cap with paired seeds and the smoke-test verifier. It saves `rollouts.jsonl` and `cap_comparison.json` in the local run directory. The comparison only generates and grades completions.

### Bounded fixed-8 pilot on Colab

Run this in an interactive terminal with the official Colab CLI installed and signed in.

```bash
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  bash scripts/run_colab_smoke.sh A100 --pilot
```

Use the same `PYTHONPATH` kernel-client workaround as above if the CUDA connection fails on CLI 0.7.5. The runner saves `config.json` before provisioning. It pauses after the eight greedy validation answers and downloads `before_rollouts.jsonl` and `before_pilot.json`. Compare the extracted answers and scores against the completions and gold answers in the config. Type `continue` within 180 seconds if the grader check passes, or `stop` to capture the logs and release the VM.

The pilot uses the pinned policy and split in [pilot_math.json](pilot_math.json), with at most four optimizer steps and 36,864 generated training tokens. The same eight prompts are evaluated greedily before and after training at the 384-token cap. The full logs are under `artifacts/fixed8.<run-id>/`. Read `pilot.json` for per-step and cumulative training metrics, separate validation scores and token counts, timings, and peak memory. Read `rollouts.jsonl` for raw completions, token IDs, truncation, and the grader's selected answer and extraction source. The runner downloads `step-<n>.*` log snapshots after each update and saves the console, CUDA check, and session history.

The completed run is in `artifacts/fixed8.KSQmiIPa/`. Its `grader-audit.jsonl` covers both validation endpoints. The offline polynomial audit is in `artifacts/fixed8.polynomial-review/`.

### Offline replay feasibility

Collect the calibration cache on Colab first and record the `artifacts/replay.<run-id>/` directory printed by the runner. Fit and freeze the estimates before collecting the held-out cache. The collector uses the pinned model, sample order and verifier in the plan. It downloads log snapshots every two prompts and releases the VM at the end of each split. [Frozen replay plan](replay_feasibility.json)

```bash
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  bash scripts/run_colab_smoke.sh A100 --replay-calibration
# Set calibration_dir to the directory printed by the runner.
python3 -B replay_feasibility.py calibrate \
  --rollouts "$calibration_dir/rollouts.jsonl" \
  --output "$calibration_dir/frozen.json"
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  bash scripts/run_colab_smoke.sh A100 --replay-held-out "$calibration_dir/frozen.json"
# Set held_out_dir to the directory printed by this run.
python3 -B replay_feasibility.py evaluate \
  --rollouts "$held_out_dir/rollouts.jsonl" \
  --frozen "$calibration_dir/frozen.json" \
  --output "$held_out_dir/report.json"
```

The fit and evaluation run on CPU with the Python standard library. Use separate JSONL files with 16 completion indices from 0 to 15 for every prompt. Each row needs `prompt_id`, `completion_index`, `generated_tokens`, `reward`, `truncated`, `verifier_status`, and `answer_source`. The collector retains raw `completion` and `token_ids` for the verifier audit and saves the config, provenance, and timing alongside each cache. The harness checks split membership, indices, and accounting fields. The calibration file freezes probabilities, cost estimates, and the simple cutoff control. Held-out collection requires at least one supported continuation in that file. The report records each simulated dispatch, per-arm token debit and yield, prediction checks, answer-format coverage, and the gate result. The commands require fresh output paths to preserve the frozen results.

The completed calibration run is in `artifacts/replay.QK7t7wlw/`. Read `calibration-gate.json` for the early no-go and `grader-audit.jsonl` for the row-level review.

### Revised calibration study

The level-balanced 60-prompt plan and advancement criteria are frozen in `calibration_study.json`. The offline verifier audit must pass before collection.

```bash
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  python -B audit_verifier_v2.py
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  bash scripts/run_colab_smoke.sh A100 --calibration-study
# Set calibration_dir to the printed run directory.
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  python -B review_calibration_study.py "$calibration_dir"
# Record human_reward and reason for every selected completion in judgments.jsonl.
uv run --no-project --with 'math-verify[antlr4_13_2]==0.9.0' \
  python -B review_calibration_study.py "$calibration_dir" \
  --judgments "$calibration_dir/judgments.jsonl"
python3 -B analyze_calibration_study.py \
  --rollouts "$calibration_dir/rollouts.jsonl" \
  --manual-audit "$calibration_dir/manual-review-summary.json" \
  --output "$calibration_dir/development-report.json"
```

The runner downloads complete snapshots through file polling and recovers from a stalled console connection. To resume a removed runtime from a complete saved prefix, use `--calibration-study-resume <run-directory>`. The runner preserves the prompt seeds and rejects recovery that cannot reserve potentially lost generation within the original cap. The report labels its yield comparisons as calibration development diagnostics and evaluates the frozen advancement criteria.

The completed cache and review are in `artifacts/replay.VgSpgmeu/`. Read `development-report.json`, `manual-review-summary.json` and `experiment-ledger.json`. The original interrupted prefix is in `artifacts/replay.h0RbYUVM/`. The scorer used in this study, `final-answer-v2`, passed the historical change audit and failed the fresh manual audit. Its results support development diagnostics only.

## Reading a smoke run

Each run saves its logs under `artifacts/fixed8.<run-id>/`.

| File | What to look for |
| --- | --- |
| `update.json` | One optimizer step, at least one mixed group, near-matching rollout and training log-probabilities, zero ratio clipping, a finite nonzero gradient, and a parameter change. |
| `rollouts.jsonl` | Generated token counts, rewards, advantages, verifier status, and truncation for each completion. The update and evaluation rows are labeled separately. |
| `gpu.txt`, `console.txt`, `session.jsonl` | CUDA check, driver output, and session history. Start with these if the run stops early. |

`generated_tokens` counts completion tokens from the update prompts, including uniform groups and truncated completions. Evaluation generation has its own `evaluation_tokens` counter. An all-uniform run is recorded as a failed smoke test because it provides no reward gradient.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`fixed8.py`](fixed8.py) | Converts eight binary rewards from one prompt into group-normalized advantages. |
| [`verifier.py`](verifier.py) | Contains the historical box-only scorer and the reviewed final-answer fallback. |
| [`verifier_v2.py`](verifier_v2.py) | Versions the revised extraction rule for the new calibration study. |
| [`rescore_fixed8.py`](rescore_fixed8.py) | Compares both scorers on saved rollouts without a model or GPU. |
| [`smoke_fixed8.py`](smoke_fixed8.py) | Generates and grades completions, checks log-probabilities, and applies one GRPO update. |
| [`validation_smoke.jsonl`](validation_smoke.jsonl) | Small MATH-derived fixture with separate update and evaluation rows. |
| [`pilot_fixed8.py`](pilot_fixed8.py) | Runs the bounded 384-token pilot through the fixed-8 update path. |
| [`pilot_math.json`](pilot_math.json) | Freezes the MATH Algebra splits, seeds, and training limits. |
| [`replay_feasibility.py`](replay_feasibility.py) | Fits shared estimates and runs the paired offline feasibility check. |
| [`collect_replay.py`](collect_replay.py) | Collects one frozen split through the fixed-8 sampler and saves raw rollouts. |
| [`replay_feasibility.json`](replay_feasibility.json) | Freezes replay splits, collection settings, simulation caps, and gates. |
| [`calibration_study.json`](calibration_study.json) | Freezes the 60-prompt sample, compute limits, and development criteria. |
| [`prepare_calibration_study.py`](prepare_calibration_study.py) | Reproduces the sample from the pinned MATH source. |
| [`analyze_calibration_study.py`](analyze_calibration_study.py) | Computes calibration development diagnostics and advancement checks. |
| [`scripts/run_colab_smoke.sh`](scripts/run_colab_smoke.sh) | Runs the smoke test, cap comparison, or pilot through the Colab CLI and retrieves logs. |
| [`requirements-colab.txt`](requirements-colab.txt) | Pinned Transformers and Math-Verify dependencies for the smoke driver. |
| [`tests/`](tests/) | Local tests for advantage calculation and verifier behavior. |

Update this README as commands, entry points, and verified status change. Keep research decisions, comparison protocols, and results in [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

