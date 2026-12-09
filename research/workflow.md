# Experiment workflow

This is the shared procedure for rollout-allocation research. Current protocols/results are in [experiments.md](experiments.md); literature and next hypotheses are in [new-allocation-methods.md](new-allocation-methods.md). The original README, project context and November 7 review retain their baseline content.

## Parallel workstreams

Allocation research and measurement development proceed in parallel. Literature review and bounded prototypes do not wait for an existing method to succeed. Each executed experiment needs its own written hypothesis, matched controls and advancement criterion.

| Workstream | Work and evidence |
| --- | --- |
| Allocation | Investigate one mechanism, implement it and its controls; verify observed-history-only decisions and token accounting. |
| Measurement | Validate inputs, inspect scoring failures, compare decisions and explain uncertainty. |
| Learning | Integrate the selected allocator with GRPO; measure actual accuracy against training compute on reserved questions. |

## Repository responsibilities

| Location | Responsibility |
| --- | --- |
| Root modules / JSON plans | Generation, scoring, training, shared replay entry points and frozen study settings. |
| `methods/` | Allocation rules separated from data access. |
| `tests/` | Mathematical, leakage, accounting, compatibility and packaging checks. |
| `scripts/` | Colab execution and notebook builders. |
| `research/` | These three guides, compact result/review data and analysis scripts. |
| `artifacts/` | Ignored inputs and generated reports, traces, notebooks and logs. |

| Component | Entry point |
| --- | --- |
| Original pooled/token-cost replay | `replay_feasibility.py` |
| Prefix probability / shrinkage cost | `replay_strategies.py` |
| Prompt-disjoint first-mix evaluation | `analyze_replay_strategies.py` |
| Batch uncertainty / matched evaluator | `methods/batch_uncertainty.py`, `batch_allocation_replay.py` |
| Partial-label batch scenarios | `research/run_batch_screen.py` |
| Status-aware contrast / fixed-trace review | `methods/status_contrast.py`, `research/run_status_contrast.py` |
| Paired suffix-recovery measurement / fresh audit | `suffix_recovery.py`, `research/audit_suffix_scoring.py` |
| Full-eight budget-lookahead screen / matched stopping controls | `methods/budgeted_allocation.py`, `research/run_budgeted_allocation.py` |
| Per-question cross-cache diagnosis | `research/diagnose_batch_replays.py` |
| Actual fixed-8 learning | `fixed8.py`, `smoke_fixed8.py`, `pilot_fixed8.py` |
| Fixed-4/8/16 common-learner controls | `learning_controls.py`, `research/prepare_learning_controls.py`, `scripts/package_learning_controls.py` |
| Staged blind learning-score audit / fresh warm-up manifest | `research/audit_learning_scores.py`, `research/prepare_learning_signal.py` |

## 1. Specify the experiment

Append an entry to [experiments.md](experiments.md) before execution: identifier, hypothesis, changed component, controls, data/scorer hashes, fitting/evaluation manifests, seeds, primary metric, compute ceiling, actual-spend tolerance and advancement criterion. Afterwards append all checkpoints, failure analysis and the advance/revise/stop decision.

A continuation generates four new independent answers to the same question; it does not extend a truncated answer. First-mix replay closes mixed groups; batch-first replay keeps them eligible. Controls must share the same environment. Prediction Brier, mixed-group yield and actual learning accuracy are different endpoints.

## 2. Verify the inputs

Raw caches are external artifacts. An original run directory contains `rollouts.jsonl` and `config.json`. Each question needs 16 indexed answers with consistent reward/status and token fields. Loaders reject missing/duplicate indices and inconsistent records. [results.json](results.json) identifies both validated caches; do not merge their response files.

The batch sensitivity runner accepts original files directly. Its fallback requires `metadata.jsonl` plus matching `audit-export.json`. [scorer_review.json](scorer_review.json) belongs only to the Colab cache; cache and answer hashes prevent applying its corrections to different response texts. Raw text is required for answer review.

Keep fitting/evaluation questions separate and all answers for a question together. New responses on already-inspected questions are a development sensitivity, not an independent final test.

## 3. Verify the implementation

Use Python 3.10 or newer. The complete suite was verified on Python 3.13 with the pinned verifier:

```bash
uv run --no-project --with 'torch==2.11.0' --with 'math-verify[antlr4_13_2]==0.9.0' \
  python -B -m unittest discover -s tests -v
python3 -B research/synthetic_replay_smoke.py
```

Report skipped tests separately. Synthetic output validates mechanics and is not measured model performance. Check hidden-future isolation, fitting separation, baseline parity, immutable inputs and accounting.

## 4. Run matched CPU replay

Use a new output directory per run and execute separately for each cache:

```bash
python3 -B analyze_replay_strategies.py \
  --rollouts PATH_TO_RUN/rollouts.jsonl \
  --output-dir artifacts/replay-strategies.NEW
python3 -B batch_allocation_replay.py \
  --rollouts PATH_TO_RUN/rollouts.jsonl \
  --output-dir artifacts/batch-NEW
python3 -B research/run_batch_screen.py \
  --run-dir PATH_TO_COLAB_RUN \
  --output-dir artifacts/batch-sensitivity-NEW
```

Evaluators write `summary.md`, `comparison.csv` and `report.json`. Inspect same-state choices, every declared token checkpoint, realized spend, support and scoring sensitivity. Repeated order seeds reuse questions and are not independent experiments. A cached fixed-8 reference is not a trained fixed-8 model.

For per-question diagnosis, create `historical-a100/` and `colab-l4/` under a comparison root. Each contains `rollouts.jsonl` and its batch output at `batch-reproduction/report.json`:

```bash
python3 -B research/diagnose_batch_replays.py \
  --root PATH_TO_COMPARISON_ROOT \
  --output artifacts/batch-diagnosis-NEW
```

Generate a code-only notebook on demand. It reads an existing cache in the target runtime, verifies its hash/reference behavior and runs source separately from an existing checkout:

```bash
python3 -B scripts/build_batch_screen_notebook.py \
  --report PATH_TO_BATCH_REPORT/report.json \
  --rollouts artifacts/EXISTING_RUN/rollouts.jsonl \
  --output artifacts/batch-reproduction.ipynb
```

Optional diagnostics use the same original run directory. The headroom script uses future information only as an explicitly labeled oracle; label sensitivity requires the matching review file:

```bash
python3 -B research/analyze_saved_headroom.py \
  --run-dir PATH_TO_RUN --output artifacts/headroom-NEW.json
python3 -B research/replay_review_sensitivity.py \
  --run-dir PATH_TO_COLAB_RUN --review research/scorer_review.json \
  --output artifacts/first-mix-sensitivity-NEW.json
```

## 5. Diagnose and decide

| Finding | Decision |
| --- | --- |
| Data, label or accounting mismatch | Fix/version the measurement; rerun every affected arm. |
| Allocation unchanged | Inspect score margins/support; revise or stop the mechanism. |
| Benefits reverse across caches, budgets or labels | Keep exploratory; formulate a specific next hypothesis. |
| Useful mechanism and credible learning-value hypothesis | Freeze a bounded training comparison and its endpoint. |

This procedure does not block parallel research. A proxy improvement is supporting evidence, not proof of better learning; a weak proxy does not establish that every training-time adaptation is ineffective.

## 6. Test learning and confirm

The fixed-4/8/16 control runner reuses the original generator and updater with explicit group counts and prompt/completion weighting. Defaults retain the original eight-answer path. DEV-007 checks parity, fresh development accuracy and actual compute under a separately frozen common profile. Its explicit source package includes untracked runtime modules and verifies hashes. An adaptive training controller is still not integrated; it requires its own frozen comparison against the best fixed control and independent scorer checks.

Each arm collects subsequent answers from its own changing policy. Match initialization, scorer, optimizer, data and cumulative-token checkpoints. Log discarded/optimized tokens, update count, time and memory. Use a non-ceiling development evaluation; freeze the method before evaluating questions unused in development.

For the DEV-007 LoRA profile, install `peft==0.17.1` alongside `requirements-colab.txt` in the checked CUDA runtime. The original full-FP32 default does not require PEFT. Run the bounded functional preflight, then prepare a new output/config and explicit source package:

```bash
python -B learning_controls.py preflight --output artifacts/preflight-NEW --seconds 600
python -B research/prepare_learning_controls.py \
  --source artifacts/inputs/algebra-train.parquet \
  --preflight artifacts/preflight-NEW/preflight.json \
  --output artifacts/config-NEW.json --manifest artifacts/manifest-NEW.json
python -B scripts/package_learning_controls.py artifacts/source-NEW.zip \
  --config artifacts/config-NEW.json
```

This preparation reproduces the v2 development selection, including its v1 exclusions; it does not create an untouched confirmation split. Inspect the source/config hashes and the [versioned protocol](dev007_learning_controls.md), including batched-evaluation preflight and combined consumption, before any run. Do not overwrite the frozen manifests or reuse a completed output directory. The executed v2 controls failed their improvement gates; these commands are for reproduction, not automatic authorization to expand the study.

DEV-008 adds [warmup_fixed8.py](../warmup_fixed8.py), atomic optimizer/RNG checkpoints and an explicit [source packager](../scripts/package_warmup_fixed8.py). Install `requirements-warmup.txt` for its pinned LoRA dependencies. A separate readiness plan must bind the frozen data/source identities, independently attested scoring result and live resource preflight; a plan cannot change the original design's false readiness flag. Clean pauses at 0/10 can resume only with unchanged logs/consumption and runtime profile; failures preserve reservations and cannot automatically retry. See the [design and preliminary diagnostic](dev008_learning_signal.md): scoring readiness remains unmet, so these tools do not yet authorize GPU execution.

The separately registered [DEV-011 diagnostic](dev011_memory_repair.md) repairs the T4 training-memory path with non-reentrant activation checkpointing and zero-dropout train/eval parity checks, retaining the original loss and scorer. It adds input-length generation microbatches without filtering questions, every-update atomic recovery snapshots, live local downloads and SHA256 verification. Its twenty-update run completed, but neither this infrastructure result nor CPU unit tests establish adaptive-allocation superiority. Keep the earlier resource/OOM failures and their costs; record independent-scoring and replication limits alongside the positive recorded-reward signal.

## What belongs in Git

Commit reviewable source/tests, these guides, small reproducibility inputs and compact numerical summaries. Keep raw caches, full action traces, generated CSV/JSON reports, source-packed cells/notebooks and session logs under ignored `artifacts/` or a separate shared artifact location. Record hashes and reproduction commands. File extension alone does not determine repository suitability.

Use the experiment as the unit of publication: write the protocol, implement and test, execute the bounded run, record results and the next decision, then commit and push the coherent change. Preserve negative and inconclusive results alongside successful ones. A substantial protocol can be committed before a costly run; do not publish temporary debugging steps merely to create more checkpoints.

| Include in the shared repository | Keep outside version control |
| --- | --- |
| Method source and meaningful tests | Raw responses, token IDs and replay caches |
| Frozen settings, split manifests and input hashes | Full traces, generated CSV/JSON exports, logs and model checkpoints |
| Concise numerical results, limitations and stop/advance decisions | Source-packed notebooks, duplicate archives and temporary outputs |
| Primary references and reproducible commands | Personal paths, connection troubleshooting and conversation notes |

Store generated files under `artifacts/`; do not ignore all CSV or JSON files globally because frozen settings and compact evidence use those formats too. Ignore rules do not remove already tracked files. Inspect the exact staged file list and diff before each push, and stage named source/record files rather than generated output directories. Commit subjects describe the concrete research or implementation change; keep tooling and editor names out of them.

Standalone Colab notebooks embed a source snapshot. Rebuild them for a new study rather than unpacking an older snapshot over newer code. The full-notebook builder packages tracked files, so new method modules and tests must be versioned before packaging. Each generated backup preserves the complete run identifier (`replay.colab-<timestamp>.zip`). Saved notebook outputs are historical evidence; check live runtime resources separately before estimating the next GPU budget.

## Status-aware acquisition screen

DEV-003 uses the original binary first-mix dispatcher and a separate selector. Only selected chunks reveal verifier categories; manual review labels annotate a completed trajectory and cannot change its dispatch. The binary posterior is an ablation, not full SARA. Every cutoff in this screen shares the probability-support eligibility filter; the historical cutoff implementation can continue without that filter and remains unchanged.

Put each existing original cache/config pair at `artifacts/inputs/historical-a100/` and `artifacts/inputs/colab-l4/`. Verify their hashes against the protocol before running. Inputs are copied, never moved or rewritten. The default protocol rejects a different cache, prior or scorer contract; the underlying loader rejects reserved/non-calibration plans.

```bash
python3.13 -B -m unittest discover -s tests -p 'test_status_contrast.py' -v
python3.13 -B research/run_status_contrast.py \
  --input-root artifacts/inputs \
  --protocol research/dev003_status_contrast.json \
  --output-dir artifacts/dev003-status-contrast-NEW
```

Use a new output path. `protocol.json` freezes source and protocol identities before evaluation; per-cache reports include fitting/evaluation manifests, selected controls, all ceilings, actual-spend checks and partial-review coverage. `*-traces.json` preserves action-level accounting. Review `summary.json` and retain only compact durable results in `research/`.

If Math-Verify is absent, report skipped scorer tests separately. Metadata replay and review-hash validation do not substitute for rerunning the scorer or establishing independent mathematical correctness. A rule failing its declared margins stays stopped; write a new experiment record before changing the mechanism or collecting fresh responses.

## Fresh paired suffix collection

DEV-004 uses [dev004_suffix_recovery.json](dev004_suffix_recovery.json). Its twenty-question manifest is fixed in [dev004_suffix_manifest.json](dev004_suffix_manifest.json) before generation; all previously assigned and reserved questions are excluded. This is a new action-level diagnostic, distinct from four-new-answer continuation in the earlier replays.

### Repeatable runtime control

Install `requirements-control.txt` in the local control environment. The verified execution route uses a T4; requesting a paid accelerator can fail even when account allowance remains. Provision once, then reuse the named runtime:

```bash
python3 -B scripts/colab_control.py ensure --session suffix-dev004 --gpus T4
```

An explicit list such as `--gpus L4 T4` enables bounded fallback. Each allocation request has a 90-second timeout and no hidden retries. After an uncertain request, the controller reconciles live assignments before considering another GPU. It refuses duplicate allocations, hardware mismatches and replacement of an existing session. Reusing a live named session preserves its kernel.

For a runtime already created in the web UI, find its endpoint with `colab sessions`, then use `scripts/colab_control.py attach --session NAME --endpoint ENDPOINT`. Attachment checks the account's live GPU assignment and joins its existing idle kernel. Multiple kernels require an explicit `--kernel-id`; a busy kernel is never restarted or interrupted. Runtime credentials stay in the CLI's private local state and are not printed.

Build the dedicated notebook below. Execute one code cell at a time, using separate receipt paths for each step:

```bash
python3 -B scripts/colab_control.py exec --session suffix-dev004 \
  --file artifacts/dev004-suffix-recovery-NEW.ipynb --cell 1 \
  --receipt artifacts/dev004-control/setup.json
```

Code cells 1–5 are setup, preparation, bounded collection, analysis/audit export and preservation. The controller requires one explicit cell index; it cannot run an entire notebook implicitly. Check each receipt before the next step. Remote Python exceptions return failure even when the underlying CLI would exit zero; a lost connection records an unknown outcome and does not authorize repeating collection. Every study subprocess uses the explicit source directory, independent of the caller's working directory. Existing pinned dataset bytes may be reused after verifying their hash; run outputs are never overwritten.

The preservation cell prints the archive path/hash and omits browser download prompts under CLI control. Download it with `colab download`, verify its SHA256 and input/output identities locally, then release the runtime created for the study with `colab stop -s NAME`. The notebook remains directly usable in the web UI and offers its usual archive download there.

```bash
python3.13 -B scripts/build_suffix_notebook.py artifacts/dev004-suffix-recovery-NEW.ipynb
```

The dedicated builder uses an explicit fifteen-file list instead of `git ls-files`, so untracked suffix/audit modules are included. Its embedded source snapshot and every file are SHA256-checked before use and again before collection. It cannot overwrite an existing generated notebook or unpack over an existing runtime source directory. The older calibration notebook collects a different experiment; do not run its setup/collection cells for DEV-004.

Check current GPU type and available account allowance, then run setup, preparation, bounded collection, analysis/audit export, and preservation cells in that order. Preparation must match the pre-generation protocol/config hashes and exact ordered prompt IDs, then prints the frozen config hash before model collection. The external supervisor caps collection at 3600 seconds including model loading; inference output scores are disabled. Partial failures preserve raw records, completed-prefix counts and the unknown in-flight reservation. A failed/incomplete collection cannot be analyzed as a successful run.

Collection creates a preservation ZIP before analysis. The final notebook cell makes a separate `.final.zip` containing later analysis and audit files; it is also usable after failed collection. Download the final archive, compare its SHA256 locally, and check extracted file identities before releasing the runtime. Never upload either archive, raw responses or generated notebooks to GitHub.

Audit export is not adjudication. Review and lock short extractions before viewing suffixes or reference keys, cover every gate-critical response, and retain judgments as evaluation-only annotations. Numeric success remains `hold_for_scorer_audit`; inadequate all-fail support remains inconclusive. Actual-spend sensitivity and whole collection costs must both be reported.

## Versioned scorer validation

For the complete DEV-011/012 learning endpoint review, run
`python -m research.audit_fixed8_replication prepare --config RAW_CONFIG --rollouts RAW_LOG --output artifacts/NEW_REVIEW`.
The exporter includes every step-zero/twenty evaluation view, deduplicates identical
responses within question, and removes gold, scores and checkpoint/seed labels.
Share only `extraction-review-bundle.zip` with a reviewer. Use the same module's
`lock-extraction`, `reveal-gold`, and `report` commands with `--output` and, where
required, `--judgments`. All exports, references and reviewer information remain
under ignored `artifacts/`; nothing is sent automatically. Independent human
and blinded attestations are required; automated review cannot become independent
by being repeated. Unresolved answers/references block complete independent
accuracy conclusions. Report reviewed and original labels separately.

DEV-012's frozen seed list, conditional-data scope, budgets and decision rule are
in [dev012_seed_replication.md](dev012_seed_replication.md). Its explicit execution
package includes new untracked modules and verifies all source/config hashes.
Do not modify or substitute a seed after learning starts, pool repeated questions
as independent data, or reuse DEV-011's discovery result as a new replication.

Keep scorer candidates separate from historical/default modules. Before implementation, fix the extraction contract, hashes, fitting/validation questions, compute budget and decision gates in the experiment record. Seal candidate and test hashes before viewing validation responses. Export reference-free opaque packets, lock short judgments before long views, and lock every judgment before prediction/reference comparison. Assistant annotation does not satisfy independent adjudication.

`research/audit_scorer_v3.py` implements the DEV-005 packet/freeze/evaluation procedure; [experiments.md](experiments.md) contains its exact commands and rejected-candidate result. Exports are restricted to `artifacts/`, existing freezes are never overwritten, and evaluation rejects source/packet/key drift or incomplete locks. Retain detailed generated JSON privately and publish only the source, tests, frozen settings and concise Markdown result. A candidate that fails validation stays frozen; a new implementation needs a new version and validation questions. Neither a scorer change nor a diagnostic rescore silently alters completed DEV-004 policy actions or gates.

## Full-eight target-cost screen

DEV-006 uses [the frozen protocol and result](dev006_budgeted_allocation.md). Fit costs on other questions; planning sees only observed counts, remaining tokens and remaining fresh-question count. Full-eight filtering is a collection control, distinct from the original unfiltered fixed-8 learner. Compare actual cost only for a common attained target and report every target failure. An incomplete cheap batch, including a zero-action plan, is not a saving.

`research/run_budgeted_allocation.py` seals the exact protocol, implementation and test identities before loading inputs, and enforces the whole 600-second CPU ceiling with a separate supervisor. Outputs require a new ignored artifact directory; incremental reservation/completion events survive interruption. Review labels annotate retained groups on fixed trajectories only. The implemented candidate failed its margins, so reproduction is diagnostic and does not authorize larger collection or training.

## Reproduce the gradient-value studies

Read the [final report](final_report.md) and the two frozen protocols before interpreting a replay as a learning comparison. Use Python 3.12 with PyTorch, the pinned study/control requirements, NumPy and Matplotlib. Run from the repository root. Use fresh output directories for each attempted study. The machine-readable public DEV-013 results include the 36 prediction/target pairs and allow rebuilding its figures without a private cache.

```bash
python -m pip install -r requirements-study.txt -r requirements-control.txt matplotlib
python -B -m unittest discover -s tests -v
python -m research.plot_dev013
python -m research.plot_dev014
```

**Replaying DEV-013.** Supply the locally retained A100 `rollouts.jsonl` with SHA256 `a4efe6183b39f5cef45edd3cda39f55b1e3c5d6cbb8776bc9b0bdf5990ee02ea`. The public tokenizer at the pinned checkpoint has SHA256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`. Downloads and raw audit packets belong under `artifacts/`.

```bash
mkdir -p artifacts/dev013-inputs
curl -fL -o artifacts/dev013-inputs/tokenizer.json \
  https://huggingface.co/Qwen/Qwen2.5-Math-1.5B/resolve/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2/tokenizer.json
python -m research.dev013_audit prepare artifacts/replay.VgSpgmeu/rollouts.jsonl artifacts/dev013-audit-NEW
python -m research.run_dev013 artifacts/replay.VgSpgmeu/rollouts.jsonl \
  artifacts/dev013-inputs/tokenizer.json artifacts/dev013-audit-NEW artifacts/dev013-screen-NEW
```

Compare `result.json` to the [committed summary](dev013_results.json), excluding wall-time fields. The historical cache was generated from `calibration_study.json`. Independent regeneration gives a new sample and must have its own manifest. Retaining the original hash is necessary for byte-identical replay.

**Blind adjudication.** Give a reviewer only `blind-review.zip`. Ask them to record the last complete answer to the original problem, abstain on ambiguity, leave unfinished arithmetic unfinished, and declare their independence and blinding on the form. After they return the complete locked extraction, run `python -m research.dev013_audit reveal AUDIT_DIR EXTRACTION_FORM`. Share only the gold packet and gold template for the second stage. `python -m research.finish_dev013_audit AUDIT_DIR GOLD_FORM` checks the lock, key and all cases, then writes a local adjudication summary. Neither stage modifies original rewards. Each independent reviewer needs a fresh copy of the original packet and seal. [Extraction and gold-stage contracts](audit_learning_scores.py)

**Executing DEV-014.** The runner uses the public Algebra calibration manifest and generates all 576 measurement responses on one GPU. Each attempt also includes the two-group fixed-8 smoke. The expected ceilings are 223,232 total new tokens and 5,400 worker seconds. Record the Colab quota and GPU/price first. A run requires the user's own authorized account and allowance. The deployment package contains only the registered study files. The launcher fetches the public upstream baseline at its pinned commit and verifies source bytes before execution.

```bash
mkdir -p artifacts/dev014-reproduction
colab usage
python scripts/colab_control.py ensure --session dev014-NEW --gpus T4
python scripts/package_dev014.py artifacts/dev014-reproduction/study.zip \
  --launch-file artifacts/dev014-reproduction/launch.py
colab upload -s dev014-NEW artifacts/dev014-reproduction/study.zip /content/dev014-public-code.zip
python scripts/colab_control.py exec --session dev014-NEW \
  --file artifacts/dev014-reproduction/launch.py \
  --receipt artifacts/dev014-reproduction/launch-receipt.json --idle-timeout 300
python scripts/watch_dev014.py dev014-NEW artifacts/dev014-reproduction/downloads
```

The watcher verifies every downloaded archive's SHA256 and ZIP CRCs. The initial clean boundary contains both CUDA checkpoints. Later even-numbered boundaries include the clean ledger and a hashed raw-response prefix. `final.zip` also includes the checkpoints and terminal worker log. A watcher restart only inspects and downloads. If the worker stops, inspect the final archive and live ledger before considering a clean-boundary resume. The worker's `--resume` option checks the existing source/runtime identity, original deadline, ledger and exact response prefix. An outstanding reservation or uncheckpointed response precludes a refund or automatic retry. To resume a genuinely clean interrupted worker, run `python -m research.run_dev014 run --resume` from the same remote project directory after confirming the old worker has exited. Retain all failed attempts.

```bash
python -m research.verify_dev014 artifacts/dev014-reproduction/downloads/final.zip \
  artifacts/dev013-inputs/tokenizer.json > artifacts/dev014-reproduction/verified.json
colab stop -s dev014-NEW
colab usage
```

The reconciliation re-scores every response, re-tokenizes every prompt, decodes every saved completion, verifies checkpoint and response-prefix hashes, reconciles role-specific costs and recomputes all registered statistical gates. The published aggregate can also be analyzed without the private archive by passing the nested `execution` object from the public result to `research.analyze_dev014.analyze` with the registered JSON protocol. A stale Colab 0.7.5 client requested new authorization on this machine. The pinned 0.8.0 client used the existing account successfully.

**Compute accounting.** The public [T4 summary](dev014_compute.json) records the worker wall time, peak PyTorch allocation, sampled board memory and utilization, sample coverage, and account balance before and after releasing the named runtime. To replicate utilization measurements, sample `nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits` every five seconds during execution. Write a CSV with columns `unix,utilization_pct,memory_mib,power_w` and record acquisition time in Unix seconds. The summarizer integrates adjacent samples by the trapezoid rule and omits gaps exceeding 30 seconds. It does not impute activity before sampling starts. Save the raw CLI readings as `usage-start.txt` and `usage-end.txt`, and provenance keys `archive_sha256`, `baseline` (upstream Git SHA), and `weight_sha256` in `final-proof.json` after checking the actual archive, checkout and weight bytes. With these receipts, the raw CSV as `gpu-samples.csv` and the verification output as `verified.json` in one directory, run `python -m research.dev014_compute DIRECTORY`. Public plots and allocation tables require only the committed summaries.

**Local Metal smoke.** The two smaller-model attempts are a separate systems check. Their SHA-verified public weight file can be reconstructed without private inputs. With the study dependencies installed and an available Metal GPU, these commands reproduce the successful profile. The original FP16 attempt and its failure are retained in the [protocol](dev013_smoke_protocol.md).

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987', allow_patterns=['*.json','model.safetensors'], local_dir='artifacts/dev013-mps-model')"
python -m research.dev013_mps_smoke artifacts/dev013-mps-model artifacts/dev013-mps-NEW --precision float32
```

## Reproduce DEV-015 probe-reusing learning

The [registered comparison](dev015_design.md) freezes three arms, three seeds, a fresh public Algebra training/development partition and actual-token evaluation checkpoints. The [preflight](dev015_preflight_results.json) used the old systems fixtures. The comparative worker executed public Git commit `d3e76288235e077d8644f01fcadacf027faaa00a`. The checkout identity is part of each checkpoint. Use a separate clean checkout of that commit to reproduce the worker, and the current branch for the verifier and reporting scripts.

From that checkout, install the study requirements on a CUDA GPU and download the pinned public Algebra *training* parquet. Run the following commands with unused output paths. Preparation checks the public dataset bytes, reconstructs the splits from the earlier tree and checks their identities on execution. Keep `data.json` and all generated records private.

```bash
python -m pip install -r requirements-study.txt
mkdir -p artifacts
curl -fL https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/33229490b016455e76e3bdf1a14249ce207bf8b6/algebra/train-00000-of-00001.parquet -o artifacts/dev015-public.parquet
python -m research.dev015_data artifacts/dev015-public.parquet research/dev015_protocol.json artifacts/dev015-data
cmp artifacts/dev015-data/manifest.json research/dev015_manifest.json
USE_TF=0 python -B -m unittest discover -s tests -p test_dev015.py -v
USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -B -m research.dev015_series artifacts/dev015-data/data.json artifacts/dev015-series
```

On Colab the study checkout used `/content/dev015`. Inspect the account allowance and hourly rate first. Run the preflight at commit `d90c385e8e52e7f3d687fb72da2b96b92a80c2a3` with `timeout 1200 python -m research.dev015_preflight`. Use the public pinned model revision and install study dependencies. The comparison uses a separate model/optimizer for every seed and arm. Keep one worker series running per output directory. The local watcher downloads immutable ZIPs at 0, 30k, 60k and 90k. Each contains the full raw-response prefix, live ledger, checkpoint tensors, optimizer/RNG state and prior checkpoint-manifest hashes. Verify the ZIPs privately before releasing the named runtime.

```bash
python scripts/watch_dev015.py SESSION artifacts/dev015-downloads --cli colab
python scripts/reconcile_dev015.py artifacts/dev015-downloads artifacts/dev015-data/data.json artifacts/dev013-inputs/tokenizer.json artifacts/dev015-verified --source d3e76288235e077d8644f01fcadacf027faaa00a
python -m research.dev015_analysis artifacts/dev015-verified artifacts/dev015-results.json
python -m research.plot_dev015 artifacts/dev015-results.json artifacts/dev015-figures
python -m research.dev015_audit artifacts/dev015-downloads artifacts/dev015-verified artifacts/dev015-data/data.json artifacts/dev015-audit
colab stop -s SESSION
colab usage
```

Use the pinned tokenizer from the DEV-013 reproduction section. When a process stops, compare its latest committed checkpoint, raw-prefix hash and actual ledger before resuming. In a clean directory boundary, `python -m research.run_dev015 DATA SEED ARM ORIGINAL_DIRECTORY --resume` verifies the source, runtime, checkpoint, ledger and raw prefix. A failed update with additional spend cannot rewind to the prior checkpoint. Running a fresh job from an old prefix would be a new experiment.

Send only the study's `blind-review.zip` to an independent reviewer. The DEV-015 gold and lock steps use `research.dev013_audit reveal` and `research.finish_dev013_audit` with the DEV-015 directory. Retain all source-view mappings to weight duplicate views when reporting source-population error. The 36-case DEV-013 packet remains a separate review.

**Rebuild the report.** The resource calculation reads the Colab usage transcripts before preflight and after release (`usage-preflight.txt` and `usage-end.txt`). In the same control directory, `proof.json` records the original series deadline in Unix seconds, verified Git commit, model-weight SHA256 and dataset SHA256 under `deadline`, `commit`, `weights` and `dataset`. The optional `gpu-samples.csv` has columns `unix,utilization_pct,memory_mib,power_w`, sampled every 15 seconds with `nvidia-smi`. The report integrates only adjacent samples at most 45 seconds apart inside the worker interval. The final watcher receipt supplies the series end time and failures.

```bash
python -m research.dev015_resources artifacts/dev015-results.json artifacts/dev015-control artifacts/dev015-downloads artifacts/dev015-compute.json
python -m research.dev015_policy_sensitivity artifacts/dev015-downloads artifacts/dev015-verified artifacts/dev015-policy-sensitivity.json
python -m research.build_dev015_report artifacts/dev015-results.json artifacts/dev015-compute.json artifacts/dev015-audit/summary.json artifacts/dev015-learning-results.md
```

The public [audit summary](dev015_audit_summary.json) records the extraction-packet and sealed-key hashes and all 36 sampling-cell counts. Compare these with the regenerated local audit summary before processing review forms.

The post-hoc sensitivity analysis compares greedy completion token IDs for the same question and computes the Frobenius norm of the change in the effective query/value weights from the initial adapter. This calculation uses saved CPU checkpoints. [Learning curves and cost tables](dev015_learning_results.md) · [Public learning summary](dev015_results.json) · [Resource accounting](dev015_compute.json) · [Policy sensitivity](dev015_policy_sensitivity.json)

## DEV-017 CPU allocator checks

The subsequent approved GPU execution is separately frozen in
[DEV-017 training registration](dev017_training_registration.md). Its explicit
source packager and single-runtime supervisor preserve the original local work
and do not publish Git changes. The earlier CPU commands below remain valid.

The first approved series is complete. [Learning results](dev017_allocation_results.md)
and [aggregate uncertainty](dev017_allocation_results.json) record all fifteen
trajectories. To verify the retained private archives and rebuild the public
report without starting a GPU:

```bash
.venv/bin/python -B -m research.dev017_analysis artifacts/dev017-training-20261206-v1 artifacts/dev017-training-20261206-v1/analysis-NEW.json --archives artifacts/dev017-training-20261206-v1/downloads --proof artifacts/dev017-training-20261206-v1/proof.json --manifest research/dev017_manifest.json
.venv/bin/python -B -m research.build_dev017_report artifacts/dev017-training-20261206-v1/analysis.json artifacts/dev017-training-20261206-v1 research/dev017_allocation_results.md
```

The analysis requires a fresh output path. Plotting uses Matplotlib 3.10.0 and
NumPy 2.5.5 in a separate ignored plotting environment; the original environment
is preserved. The figure command is:

```bash
MPLCONFIGDIR=artifacts/dev017-plot-cache/matplotlib artifacts/dev017-plot-env/bin/python -B -m research.plot_dev017 artifacts/dev017-training-20261206-v1/downloads artifacts/dev017-training-20261206-v1/analysis.json research/figures/dev017_learning.png
```

Use [the allocation design](dev017_allocation_design.md#validation-and-execution)
for unit, full-suite, official-code parity and optional named development-cache
replay commands. Diagnostics and downloaded reference code stay in ignored
`artifacts/dev017-cpu/` and `artifacts/dev017-sources/`. These commands do not load
a model or request a GPU. [Readiness and the DEV-016 integration boundary](dev017_allocation_readiness.md)
record the scoped evidence and prepared comparison protocol. The historical
DEV-015 runner and frozen protocols remain unchanged; any new GPU series needs
separate source integration, registration, resource agreement and approval.

## DEV-018 progressive allocation comparison

The [prospective design](dev018_progressive_allocation.md) and
[settings](dev018_protocol.json) fix three arms and six paired seeds on fresh
one-action development questions. Install `requirements-study.txt` and
`requirements-control.txt` in the existing Python environment. The examples use
`.venv/bin/python`; substitute that environment's interpreter if needed:

```bash
mkdir -p artifacts
.venv/bin/python -B -m unittest tests.test_vigor_allocation tests.test_dev018_data tests.test_dev018_runtime tests.test_dev018_supervisor tests.test_dev018_analysis -v
.venv/bin/python -B -m research.dev018_data
.venv/bin/python -B -m scripts.package_dev018 artifacts/dev018-training-NEW
.venv/bin/python -B -u -m scripts.dev018_execute --root artifacts/dev018-training-NEW --session dev018-t4-NEW
.venv/bin/python -B -m research.dev018_analysis artifacts/dev018-training-NEW/downloads artifacts/dev018-training-NEW/analysis.json --registration artifacts/dev018-training-NEW/registration.json --markdown artifacts/dev018-training-NEW/analysis.md
```

The packager uses an explicit allowlist, including the new progressive collector;
it verifies regular files and records their hashes even before they are tracked.
Inspect `registration.json` and the ZIP contents before execution. The supervisor
uses one T4, an absolute deadline, existing compute allowance and no purchase.
It downloads and verifies immutable archives, preserves incomplete state on an
error and releases the named runtime. The worker has no automatic resume path.
Do not rerun a notebook's old cells or silently replace a partial trajectory.
Keep generated responses, checkpoints, transport logs and detailed results under
ignored `artifacts/`; publish only reviewed aggregate records after reconciliation.
The analyzer independently reconstructs observed-prefix allocation and decimal
rewards, verifies saved checkpoint bytes, and requires the complete registered
family before inference. Saved probabilities and input-token ledgers are checked
for consistency; they are not independently recomputed model forwards or prompt
retokenizations. A missing run blocks efficacy reporting.
