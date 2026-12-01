# Reproducing the checkpointed fixed-eight study

The repository contains the learner, memory repair, checkpoint format, tests,
frozen protocols and public ID/hash manifests. The generator, advantages and GRPO
update reuse `smoke_fixed8.py` and `fixed8.py`; `warmup_fixed8.py` supplies the common
learning loop. Historical diagnostic modules remain dependencies of the sealed
execution source list. They are not additional successful allocation methods.

Read [the experiment status](experiments.md) and [DEV-012's registration and
results](dev012_seed_replication.md) before spending compute. The commands below
**reproduce the already inspected DEV-012 development study**. They do not create
fresh-data confirmation, change its failed/successful thresholds, or test an
adaptive allocator. A new comparison needs its own frozen protocol.

## Environment and input reconstruction

Run from the repository root on the experiment branch after a normal pull. Use
an existing Python environment or a local virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt -r requirements-control.txt
python -B -m unittest discover -s tests -v
```

Learning needs PyTorch. CPU tests were verified with PyTorch 2.11.0; the executed
Colab T4 environment used 2.14.1+cu130. Colab's CUDA-enabled PyTorch is retained,
while Transformers 4.57.6, PEFT 0.17.1 and Math-Verify 0.9.0 are checked by the
learner. Exact optimizer/RNG continuation requires the original runtime profile;
passing CPU tests does not establish cross-device bitwise reproducibility.

Choose unused local, remote and session names:

```bash
STUDY_PATH=artifacts/dev012-reproduction-NEW
STUDY_SESSION=dev012-reproduction-NEW
STUDY_REMOTE=dev012-reproduction-NEW
python -B scripts/prepare_fixed8_replication.py --download-input \
  --output "$STUDY_PATH" --remote-name "$STUDY_REMOTE"
```

Preparation downloads the public Algebra training parquet only if absent. Its
dataset revision and byte hash come from `replay_feasibility.json`; changed bytes
are rejected. An existing pinned file can instead be supplied with `--source`.
The command reconstructs the forty training/sixty-four development questions,
all prior exclusions, the OOM stress input, both seed configs and an explicit
execution package. No private response cache is needed and no model is run.

The base config SHA256 must be
`d78f1131b8c5283ed8148fe7e43bd7f61cdbef4671fec936d74d6bbb29540120`.
`preparation.json` records both seed config hashes, the current package hash and
the generated control-script hashes. ZIP timestamps can change a rebuilt package
hash; its individual source/config hashes still identify the executed bytes.
Existing output directories cannot be overwritten.

## Individual Colab steps

Authenticate the official CLI with your own account. Allocation checks for an
existing runtime and refuses silently creating another one:

```bash
python -B scripts/colab_control.py ensure \
  --session "$STUDY_SESSION" --gpus T4
colab upload -s "$STUDY_SESSION" \
  "$STUDY_PATH/package/execution-package.zip" /content/fixed8-replication.zip
python -B scripts/colab_control.py exec --session "$STUDY_SESSION" \
  --file "$STUDY_PATH/control/setup.py" \
  --receipt "$STUDY_PATH/setup-receipt.json" --idle-timeout 120
```

Setup checks the ZIP and every source/config file, installs the frozen learning
dependencies, runs the packaged tests, and confirms CUDA. It starts no learning.
Use one generated control script per call; do not run an old notebook's Run all.
Receipts are create-only. A transport timeout is an **unknown remote outcome**:
inspect `control/status.py`, the remote setup/job files and console before any
retry. It does not mean a worker stopped.

Launch the first registered seed, then keep its local backup watcher running:

```bash
python -B scripts/colab_control.py exec --session "$STUDY_SESSION" \
  --file "$STUDY_PATH/control/launch-seed-97.py" \
  --receipt "$STUDY_PATH/launch-seed-97-receipt.json" --idle-timeout 30
python -B scripts/watch_fixed8_replication.py --session "$STUDY_SESSION" \
  --remote-name "$STUDY_REMOTE" --run-id seed-97 \
  --plan "$STUDY_PATH/package" --output "$STUDY_PATH/downloads/seed-97" \
  --heartbeat-file "$STUDY_PATH/control/status.py"
```

Each run starts from a fresh pinned base model/adapter/optimizer, verifies the
memory repair, and performs at most twenty updates and 196,608 generated tokens
within 3,600 supervised seconds. The two-run ceiling is 393,216 tokens / 7,200
seconds. Synthetic memory fixtures use no generated tokens and are separate from
learning. The common worker retains reservations, all generated training answers,
uniform groups and actual consumption; a failed run receives no budget refund.

The watcher retrieves and verifies per-update adapter/optimizer/RNG/raw-prefix
snapshots, live response/ledger files, and the final archive. Its directory is
bound to the session, remote directory, seed and execution plan. Restart the
**local watcher** with exactly the same arguments if its terminal stops; it
rechecks retained snapshots and never starts or resumes remote learning.

After seed 97's worker exits and its archive is preserved, run the same launch
and watch commands with `113` in place of `97` and new receipt/download paths.
Keep both registered seeds irrespective of their scores. Launch scripts reject
duplicate job markers and refuse starting another seed before the preceding
attempt's remote archive is preserved. If a launch outcome is unknown, inspect
it; never delete the marker merely to retry.

Read-only inspection from another terminal uses a fresh receipt path:

```bash
python -B scripts/colab_control.py exec --session "$STUDY_SESSION" \
  --file "$STUDY_PATH/control/status.py" \
  --receipt "$STUDY_PATH/status-NEW-receipt.json" --idle-timeout 30
```

## Preservation, review and continuation

Once both attempts have final archives, verify remote source bytes and archive
hashes, retrieve the proof, and compare its archive hashes with the watcher's
locally verified hashes before releasing the named runtime:

```bash
python -B scripts/colab_control.py exec --session "$STUDY_SESSION" \
  --file "$STUDY_PATH/control/verify.py" \
  --receipt "$STUDY_PATH/preservation-receipt.json" --idle-timeout 30
colab download -s "$STUDY_SESSION" \
  "/content/$STUDY_REMOTE/artifacts/preservation-proof.json" \
  "$STUDY_PATH/preservation-proof.json"
colab stop -s "$STUDY_SESSION"
```

Hash/CRC verification establishes preservation, not mathematical correctness or
successful learning. Inspect each final `summary.json`, the complete logs and
the frozen endpoint rule. Do not choose step ten or a favorable seed. The source
audit exporter and staged independent-human workflow are documented in
[workflow.md](workflow.md). Review packets, reference keys and judgments remain
under ignored `artifacts/`; share only the blind review bundle with a reviewer.

**A Git pull contains no trained weights or live Colab session.** To inspect or
use an existing learned adapter, obtain the corresponding snapshot/result archive
through a separate private transfer and verify its recorded hashes. The snapshot
contains trainable weights, optimizer/RNG state, progress and response-prefix
identity; it also requires the pinned base model and matching source/config.
The DEV-012 launch entrypoint does not resume an interrupted trajectory or rewind
spend. The common loop's older planned clean-pause support is not automatic crash
recovery. Preserve incomplete attempts and define the next experiment explicitly.

Raw responses/caches, generated control scripts and source bundles, detailed
result JSON, reviewer/account metadata and checkpoint files are local artifacts.
Only reviewed source/tests/settings/manifests and concise research records belong
in Git.
