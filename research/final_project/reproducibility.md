# Reproducing the GSM8K qualification

Use the integration branch and a Python 3.12 environment with the repository requirements. The Colab job uses the runtime's native CUDA PyTorch build and pins Transformers and PEFT in colab_setup.py. Local CPU tests use the repository virtual environment. A clean checkout requires the following public input. The source license is MIT. The model download pins the exact Qwen safetensors and tokenizer revision.

```bash
mkdir -p artifacts/final-vigor
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl -o artifacts/final-vigor/train.jsonl
.venv/bin/python -B -m unittest discover -s tests
```

The split constructor verifies SHA-256 before splitting. The original training file supplies 7,473 unique questions, of which 64 are reserved for validation. The first four validation questions are engineering examples seen during scorer qualification. The official test file stays outside the pilot. Model pretraining contamination is unknown. [Dataset and license](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)

## Single GPU

The following reproduces the seed-815 engineering trajectory using a checkout of e6f0bdc on a CUDA machine. Each update saves adapter weights, optimizer state, CPU/CUDA RNG state, token ledger and a hash of the raw response prefix. Re-running the same command resumes from the last verified boundary. The trainer refuses a ledger or raw prefix that advanced after a checkpoint. Preserve such attempts separately and charge their cost. Rerunning in a fresh directory creates a distinct trajectory.

```bash
git archive --format=tar -o /tmp/vigor-smoke-source.tar e6f0bdc
mkdir -p /tmp/vigor-smoke-source
tar -xf /tmp/vigor-smoke-source.tar -C /tmp/vigor-smoke-source
project_root=$PWD
cd /tmp/vigor-smoke-source
"$project_root/.venv/bin/python" -m research.final_project.train "$project_root/artifacts/final-vigor/train.jsonl" "$project_root/artifacts/final-vigor/reproduction" --arm vigor --seed 815 --lr 0.00001 --steps 1 --budget 16384 --validation 4
cd "$project_root"
.venv/bin/python -m research.final_project.results_analysis artifacts/final-vigor/reproduction
```

To run the current explicit-answer-field protocol via the authenticated Colab CLI, start the bounded supervisor in one terminal and run the remaining commands in another after its active.json appears. The supervisor checks for existing assignments and balances before reserving a T4. Its conservative ceiling is 2.5 existing units per assignment and 1.5 hours. The token upper bound for the smoke is 16,384 training plus 2,048 evaluation. A four-step fixed-eight pilot has at most 65,536 training and 20,480 evaluation tokens. Full comparison has up to 1,179,648 training tokens across nine runs, plus evaluation. Estimate time from measured complete-update timings before allocating additional assignments.

```bash
.venv/bin/python -m scripts.dev016_lease .venv/bin/colab reproduce-vigor artifacts/final-vigor/repro-lease
```

```bash
.venv/bin/python scripts/colab_control.py exec --session reproduce-vigor --file research/final_project/colab_setup.py --receipt artifacts/final-vigor/repro-setup.json --idle-timeout 420
.venv/bin/python -m research.final_project.colab_stage artifacts/final-vigor/train.jsonl artifacts/final-vigor/repro815 vigor 815 0.00001 1 4 16384
.venv/bin/colab upload -s reproduce-vigor artifacts/final-vigor/repro815/source.zip /content/repro815.zip
.venv/bin/python scripts/colab_control.py exec --session reproduce-vigor --file artifacts/final-vigor/repro815/launch.py --receipt artifacts/final-vigor/repro815/launch.json
.venv/bin/colab ls -s reproduce-vigor /content/repro815/run
```

After the final checkpoint and trajectory.json exist, preserve the archive, compare the digest printed by archive.py with the local digest, and reconcile the downloaded records. Use the release file to close the lease, then check released.json and account usage.

```bash
.venv/bin/python scripts/colab_control.py exec --session reproduce-vigor --file artifacts/final-vigor/repro815/archive.py --receipt artifacts/final-vigor/repro815/archive.json
.venv/bin/colab download -s reproduce-vigor /content/repro815-result.zip artifacts/final-vigor/repro815/result.zip
shasum -a 256 artifacts/final-vigor/repro815/result.zip
unzip -q artifacts/final-vigor/repro815/result.zip -d artifacts/final-vigor/repro815/evidence
.venv/bin/python -m research.final_project.results_analysis artifacts/final-vigor/repro815/evidence/run
touch artifacts/final-vigor/repro-lease/release
```

Use a new output directory for each arm/rate. Full raw response text, sampled token IDs, billing logs and adapter archives are local in ignored artifacts. Only summaries, reproducible metadata and evidence hashes belong in the PR. Exact stochastic replay across different CUDA/PyTorch releases is unverified.

The exact seed-815 qualification source is in commit e6f0bdc and its transferred source.zip. The pilot path subsequently batches four greedy validation prompts and measures the post-update empirical behavior-to-current KL diagnostic on saved response tokens using exp(log-ratio) − 1 − log-ratio. It incurs a teacher-forced forward pass with zero additional generated tokens. Use the archived source for exact smoke replay. All pilot arms use the same revised learner.

## Registered fixed-eight learning-rate screen

At the final project revision, fetch the pinned data as above. Start one supervised T4, run colab_setup.py, and build both stage bundles below. The screen supervisor starts with one update per remote process, verifies and downloads each checkpoint and restarts from that exact boundary. It compares the generated token count to the loss token count and recomputes scores and hashes independently of the trainer. Use a fresh lease and root for reproduction. The commands below upload the low-rate bundle; the supervisor uploads the high-rate bundle after the low-rate trajectory finishes.

```bash
.venv/bin/python -m research.final_project.colab_stage artifacts/final-vigor/train.jsonl artifacts/screen-repro/field-low fixed8 821 0.00001 1 16 65536
.venv/bin/python -m research.final_project.colab_stage artifacts/final-vigor/train.jsonl artifacts/screen-repro/field-high fixed8 821 0.0001 1 16 65536
.venv/bin/colab upload -s reproduce-vigor artifacts/screen-repro/field-low/source.zip /content/field-low.zip
.venv/bin/python -m research.final_project.screen reproduce-vigor artifacts/screen-repro artifacts/final-vigor/repro-lease
touch artifacts/final-vigor/repro-lease/release
```

The per-trajectory ablation and the engineering plot rebuild from downloaded evidence. Plotting requires Matplotlib.

```bash
python -m research.final_project.plot_qualification artifacts/final-vigor/q815/evidence/run/responses.jsonl research/final_project/qualification.png
python -m research.final_project.pilot_replay artifacts/final-vigor/field-low/boundary-4/run/responses.jsonl
```

For the paired one-update systems checks, use the same active lease, setup, seed, lower rate and field protocol after the previous remote process finishes. Each systems_check invocation uploads a fresh bundle, runs one optimizer update, downloads the resulting archive and recomputes its evidence.

```bash
.venv/bin/python -m research.final_project.colab_stage artifacts/final-vigor/train.jsonl artifacts/screen-repro/field-vigor vigor 821 0.00001 1 16 65536
.venv/bin/python -m research.final_project.colab_stage artifacts/final-vigor/train.jsonl artifacts/screen-repro/field-ca ca_vigor 821 0.00001 1 16 65536
.venv/bin/python -m research.final_project.systems_check reproduce-vigor artifacts/screen-repro/field-vigor artifacts/final-vigor/repro-lease
.venv/bin/python -m research.final_project.systems_check reproduce-vigor artifacts/screen-repro/field-ca artifacts/final-vigor/repro-lease
```

Supply the path of the actual active lease in both commands. A fresh lease uses the existing supervisor, which checks the account and active assignments. Always retrieve and verify the archive before release. To reproduce the final low/high summaries, run:

```bash
.venv/bin/python -m research.final_project.summarize_screen artifacts/screen-repro artifacts/screen-repro/pilot_results.json
python -m research.final_project.plot_pilot artifacts/screen-repro/pilot_results.json artifacts/screen-repro/pilot.png
```

After both registered systems checks and lease releases, regenerate the per-arm evidence and incremental compute ledger. The ledger charges each completed step once and includes baseline evaluation in the first step of each fresh trajectory. Assignment time includes setup, checkpoint transfer and idle time. The observed billing balance is recorded at the precision exposed by Colab.

```bash
.venv/bin/python -m research.final_project.summarize_systems artifacts/final-vigor research/final_project/systems_results.json
.venv/bin/python -m research.final_project.compute_ledger artifacts/final-vigor research/final_project/compute_ledger.csv
```

The ledger command also needs the two preserved interrupted engineering archives, the seed-815 archive, all eight fixed-eight boundaries and the lease receipts described above. A checkout supplies the resulting ledger, manifests and summary data for reuse without a GPU. To rebuild the pilot plot from those tracked summaries, run:

```bash
python -m research.final_project.plot_pilot research/final_project/pilot_results.json research/final_project/pilot.png
```

The high-rate trajectory can cross an assignment boundary. Run the screen with `--pause-after field-high:3` to archive and validate the third update before releasing the old GPU. On the new GPU, repeat the pinned setup, upload the same field-high/source.zip to /content/field-high.zip, transfer boundary-3/result.zip and verify its SHA-256 against verified.json. Extract its run/ and training.log into /content/field-high/. Restart the screen with the original local stage root and the new lease path. It skips verified local boundaries and launches update four against the restored adapter, optimizer, raw response prefix and RNG state.

The paired allocation and calibration figure rebuilds from the committed per-slot data.

```bash
python -m research.final_project.plot_systems research/final_project/systems_results.json research/final_project/systems.png
```
