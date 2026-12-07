# Requalifying the long-form learner

[Audit and registration](protocol.md) · [Frozen-generation source](frozen.py) · [Historical pilot trajectories](historical_pilot.json) · [Archived probe replay](replay.json)

## Reproduction

From the repository root, the frozen study uses the pinned public GSM8K **training** file only. The Colab CLI must already be authenticated. Check available units and existing assignments before provisioning. The script downloads the exact model revision, runs one T4 in FP16 with SDPA and KV caching, and prints compressed response records. Each record contains the question hash, response IDs, EOS flag and decoded prefixes. Training and optimizer exposure for this stage are zero.

```bash
mkdir -p artifacts/requalification
.venv/bin/colab usage
.venv/bin/colab run --gpu T4 --session vigor-cap941 --timeout 600 research/requalification/frozen.py > artifacts/requalification/frozen.log 2>&1
.venv/bin/colab usage
uv pip install --target /tmp/vigor-mathverify 'math-verify[antlr4_13_2]==0.6.1'
PYTHONPATH=/tmp/vigor-mathverify .venv/bin/python -m research.requalification.caps artifacts/requalification/frozen.log research/requalification/caps.json
python -m research.requalification.replay artifacts/final-vigor research/requalification/replay.json
python -m research.requalification.trajectory_plot artifacts/final-vigor research/requalification
python -m research.requalification.figures
.venv/bin/python -m unittest discover -s tests
```

The replay and historical plots read the two original four-checkpoint archives described in [the pilot reproduction instructions](../final_project/reproducibility.md). Use NumPy, SciPy and Matplotlib for these commands. The tracked summaries support plot inspection without a paid assignment. Regenerating a stochastic trajectory on a newer Colab driver can change the sampled tokens.

## Historical diagnostic

The two rates produced the same 64 initial training responses. Removing that duplicate leaves seven batches and 56 prompt-snapshot observations. Later snapshots use overlapping questions and related policies. Of 36 uniform two-probe prefixes, 30 became mixed in the next six draws. Classifying a prompt as uninformative after observing two equal rewards would therefore discard six-draw evidence of informative variation on 30 occasions. Six later draws still provide a noisy proxy for latent variance.

| Predictor from two probes | MAE | RMSE | Mean predicted minus observed | Pooled Spearman |
| --- | ---: | ---: | ---: | ---: |
| Historical shrunken median | 33.17 | 41.65 | +20.71 | .394 |
| Mean | 41.70 | 51.77 | +17.93 | .401 |
| Shrunken mean | 32.75 | 40.55 | +17.93 | .407 |
| Common batch mean | 34.01 | 41.67 | +17.93 | .139 |

Each target is the mean length of draws 3–8 on the same prompt. The two-sample median equals the two-sample mean, so the difference between the shrunken estimators here comes entirely from the batch center. The common predictor varies between batches and has no within-batch ranking ability. All four estimators retained the same first-round membership as VIGOR in every batch. The replay includes actual next-four expenditures for each selection. The modest RMSE difference on constrained responses cannot select a transferable cost estimator for free-form reasoning. Seven correlated batches do not supply seven independent training seeds.

![Fixed-eight pilot and optimizer diagnostics](historical_pilot.png)

The eight pilot updates had nonzero gradient norms (0.0176–0.0217), zero observed clipping, and per-update sampled KL of approximately 1–4 × 10⁻⁸ or 1–4 × 10⁻⁶. Both rates remained at 11/16 greedy accuracy. Training time excludes evaluation and assignment setup. The accuracy curves overlap. With one training seed, the data cannot estimate a seed-level interval or a long-form treatment effect.

## Implementation changes

The optional paired-block path in the historical trainer keys each two-response block by training seed, collection, slot and absolute response offset. A fresh policy and identical prompts therefore receive the same initial RNG inputs and block shape across arms. The optional selection seed shuffles ties, while random-progressive shuffles the entire candidate set independently of the outcomes. Historical invocations retain their original block layout. GPU bitwise parity across devices is unverified.

The new collection optimizer verifies every behavior log probability before the first minibatch, then holds the saved denominator fixed across optimizer steps. It shuffles whole prompts within each pass, counts every optimized token on each pass, and uses the existing clipped equal-prompt loss. A two-action CPU regression checks the reward direction, active clipping after a real update, and rejection of corrupted log probabilities before any parameter moves. This is a mechanical test.

## Free-form base-model diagnostic

Across 32 sampled responses, 14 reached cap 256, nine reached 512, and five reached 1,024. The registered boxed-answer score rose from 15/32 to 17/32 at 512 and stayed there at 1,024. Greedy scores were 5/8, 6/8 and 6/8. At 1,024 every question had mixed sampled scores, but nine draws still had no parseable submission. Review of the eight greedy outputs and eight prespecified sampled outputs found four binary disagreements with the first-box scorer. Default Math-Verify on the full responses disagreed twice. The base model sometimes started a new problem after solving the first or emitted an empty box before answering correctly. Increasing the length cap reduced truncation while leaving these reward errors intact. The original constrained readout addressed a real measurement problem and changed the underlying task.

![Paired cap and archived allocation diagnostics](diagnostics.png)

Each capped reading reuses the same response IDs. Generated tokens are counted once at the longest cap. The eight questions are an engineering sample from the training file. Rewards derived from this scorer are unsuitable as a held-out estimate of semantic accuracy.

The tracked compressed response bank allows exact rescore without the GPU or ignored archives.

```bash
PYTHONPATH=/tmp/vigor-mathverify .venv/bin/python -m research.requalification.caps research/requalification/base.jsonl.gz /tmp/base-caps.json
PYTHONPATH=/tmp/vigor-mathverify .venv/bin/python -m research.requalification.review research/requalification/base.jsonl.gz /tmp/base-caps.json base /tmp/base-agreement.json
```

Reweighting the same observed systems-check batch gives the deepest VIGOR group 12.5% of the equal-prompt objective mass, 46.9% under equal-response weighting and 44.5% under equal-token weighting. The corresponding CA values are 12.5%, 46.9% and 48.4%. Each row in [the reduction analysis](reduction.json) also contains the sum of absolute loss derivatives with respect to sampled log probabilities at unit importance ratios. These are objective sensitivities. Parameter-gradient alignment and generalization require additional evidence. All historical arms used equal-prompt weighting. Rebuild with `python -m research.requalification.reduction artifacts/final-vigor research/requalification/reduction.json`.

## Instruction-tuned diagnostic

On eight fresh GSM8K training questions, a boxed-answer chat prompt with Qwen2.5-Math-1.5B-Instruct revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35` yielded the following paired-prefix measurements. The two model samples use different questions. Between-model differences combine checkpoint, prompt and question effects.

| Cap | Sampled correct | Sampled capped | Sampled unparseable | Greedy correct | Mixed groups |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 14/32 | 20/32 | 18/32 | 5/8 | 3/8 |
| 512 | 31/32 | 0/32 | 0/32 | 8/8 | 1/8 |
| 1,024 | 31/32 | 0/32 | 0/32 | 8/8 | 1/8 |

At 1,024 both first-box and default Math-Verify matched the separate reading for all 16 prespecified responses. All 16 semantic labels in that audit were positive, so specificity remains unvalidated by that sample. At 512 and 1,024, seven groups were uniformly correct and one was mixed. At 256 the parser frequently had no submitted answer yet. Choosing the short cap to create more mixed rewards would conflate finishing time with problem difficulty.

Reproduce generation by adding `--instruct` after `frozen.py` in the Colab command with a fresh session name and log path. [Fresh response IDs and decoded prefixes](instruct.jsonl.gz) · [All cap metrics](instruct_caps.json) · [Per-response review](instruct_agreement.json)

Enumerating all 70 possible first-round four-prompt survivor sets gives an exact random-control expectation on each archived bank. The 16 subsequent responses cost 2,767 tokens on average for random selection, 2,705 for the original VIGOR tie rule and 2,740 when averaging over tied VIGOR sets. The corresponding mean variance on independent draws 3–8 was 0.161, 0.153 and 0.151. These seven observed batches show no enrichment of the later variance proxy under the two-probe rule. They cannot establish a learning effect or resolve later rounds beyond the eight-response bank.

## Harder training-subset run

The registered difficulty amendment uses the reference calculator-operation count to select eight multi-step training questions, with answers withheld from the model. Build the transfer script from a clean commit. The staging helper packs only the research sources and fetches the pinned public training file inside Colab.

```bash
.venv/bin/python -m research.requalification.stage /tmp/overfit_remote.py
.venv/bin/colab run --gpu T4 --keep --session vigor-overfit-repro --timeout 4750 /tmp/overfit_remote.py
.venv/bin/colab download -s vigor-overfit-repro /content/overfit-evidence.zip /tmp/overfit-evidence.zip
shasum -a 256 /tmp/overfit-evidence.zip
.venv/bin/colab stop -s vigor-overfit-repro
.venv/bin/colab usage
```

Compare the printed archive hash before releasing the assignment. Preserve the archive even on a screen stop or runtime error. On an existing CUDA installation use `python -m research.requalification.overfit train.jsonl out --cap 1024 --hard`. The local runner preserves AdamW and RNG state at collection boundaries. To resume a verified boundary, restore its raw response prefix and checkpoint with the same source, package versions and device topology. Use fresh output directories for unsuccessful attempts with uncommitted generation. For the original run use commit 2119e55.

The first harder-subset collection generated 26,557 tokens. Two optimization passes exposed the learner to 53,114 tokens. The largest pre-update log-probability discrepancy was 0.000157 and the peak PyTorch allocation was 10.48 GiB. Collection plus optimization took 502.6 seconds. At that measured rate eight collections would take about 67 minutes before setup and terminal sampling. A 16-prompt, 16-collection qualification at the same mean length and per-token rate would take roughly 4.5 T4 hours for training alone. Evaluation costs depend on batching and sequence lengths. These are projections from one observation. The compute ledger records actual job usage separately.

The frozen validation IDs in `validation_split.json` exclude the prior 64, engineering and pilot prompts, both new cap cohorts, and the eight harder sanity-check questions. The selection depends only on identifiers. Train and validation roles are mutually exclusive. Rebuild with `python -m research.requalification.validation_split artifacts/final-vigor research/requalification/validation_split.json`. No official test data were opened.

The conditional held-out runner accepts `--qualification` with the same data and a fresh output directory. It writes raw evaluation responses, greedy labels and the four individual samples per question, and runs 64 optimizer steps when given the full horizon. Set `--stop-after N` to checkpoint at a complete collection before a lease boundary. The final evaluation is collection index 16, so a complete run has 17 boundaries. The held-out decision function consumes the question-level sample maps at all five checkpoints. The subset and qualification runs require separate output directories and fresh initial weights.

[Compute ledger](compute_ledger.csv) uses Colab session creation and termination timestamps. The account balance updates asynchronously. It displayed 122.52 immediately after the second release and 122.46 before the third assignment. Per-stage billed differences can lag the corresponding GPU work. Both cap studies released their assignments. [Earlier GPU ledger](../final_project/compute_ledger.csv)

For lease-boundary execution of the conditional held-out run, use `python -m research.requalification.segments artifacts/requalification/qualification959` with the authenticated repository environment. Each segment restores a digest-verified checkpoint and preserves both evaluation and training prefixes. Completed segments can be reused after interruption at the same Git commit. The supervisor checks the T4 rate, total concurrent assignments and release. A final held-out run is scientifically admissible only after the subset criterion passes.

The harder-subset run completed all 32 updates. Sampled pass@1 on the same eight questions rose from 45/64 at initialization to 56/64 at step 16 and 57/64 at step 32. On the seven unambiguous questions it rose from 45/56 to 54/56 at both checkpoints. The registered in-subset gate passed. The run generated 207,680 training tokens and exposed the optimizer to 415,360 tokens, then spent 26,385 additional tokens for terminal in-subset evaluation. [Reconciled metrics](overfit.json) · [Complete response bank](overfit.jsonl.gz)

## Held-out transfer

The original untouched 64-question panel had 64/64 greedy correct and 247/256 sampled correct at initialization. Fifty-seven questions had four correct samples, five had three and two had two. A five-percentage-point gain was impossible. Two collections on fresh training questions completed eight updates with 107,961 generated and 215,922 optimized tokens. The original panel has no post-training evaluation. A transport failure on the following assignment produced no recoverable archive. [Original panel measurements](unfiltered_baseline.json) · [Raw evaluation records](unfiltered_baseline.jsonl.gz)

Before inspecting any post-training held-out outcome, we froze a separate 64-question panel from the same harder population as training. Its questions exclude all 256 training IDs and previously exposed questions. Membership is a deterministic hash selection from the remaining 174 hard questions. The original eight-update checkpoint and SHA-256 identity remain available. A first attempt at baseline evaluation on the harder panel lost its GPU before retrieval. Its consumption is recorded with an unknown token count. [Panel identities](hard_panel.json) · [Amendment](protocol.md)

The harder panel passed its frozen gate with 230/256 sampled correct, 58/64 greedy correct, 15 mixed questions, two unparseable sampled submissions and zero sampled truncations. It used 127,892 generated tokens. The archived per-question scores and all 320 completions support independent regrading. [Hard panel baseline](hard_baseline.json) · [Raw bank](hard_baseline.jsonl.gz)

To resume the registered trajectory, reconcile the streamed frozen panel with the parent archive using `research.requalification.admit_panel`, then run `python -m research.requalification.foreground artifacts/requalification/hard-resume959`. The manager runs training in an active Colab kernel and verifies each complete checkpoint before advancing. Use `research.requalification.summarize_transfer` on the final evidence archive to rebuild the paired decision and response banks.

### Completed transfer decision

Seed 959 completed 16 collections, 64 optimizer updates and 2,048 training rollouts on 256 distinct questions. At updates 0, 16, 32, 48 and 64, sampled correct counts were **230, 230, 230, 232 and 234 out of 256**. Greedy counts were **58, 58, 58, 58 and 60 out of 64**. The two terminal greedy gains were on previously incorrect questions. There were no greedy losses. The sampled gain was +1.56 percentage points with a paired, whole-question 95% bootstrap interval of −0.78 to +4.30 points. The registered transfer gate failed and the five-point target remained unreached. This single seed estimates neither training-seed variability nor an allocator treatment effect. The official test stayed sealed.

Training generated 855,310 tokens and optimized 1,710,620 token exposures in 4.63 hours of collection plus optimization. The five hard-panel evaluations generated 647,034 tokens. Of the 256 training groups, 93 were mixed. The largest pre-update log-probability discrepancy was 0.000385. Only 19 optimized token exposures crossed the clipping interval. Fixed-initial-policy sampled KL reached 0.000132 at the start of the final collection. Clipping was still rare despite measurable movement. [Trajectory and decision](transfer.json) · [Training responses](transfer_training.jsonl.gz) · [Held-out responses](transfer_evaluation.jsonl.gz) · [Plots and replay](transfer_figures.py)

![Hard-panel accuracy by compute](heldout_learning.png)

A post hoc first-round replay used the first two of eight responses on each of the 256 qualification training prompts. Of 226 uniform prefixes, 63 became mixed on the following six draws. Of 30 mixed prefixes, 17 remained mixed. The selected half had mean later empirical variance 0.0612, compared with 0.0554 for a uniform random half in expectation. The historical cost rule changed membership in zero of 16 batches. Next-six mean-length RMSE was 60.61 tokens for the shrunken mean, 61.74 for the shrunken median, 64.64 for the raw mean and 84.01 for the common batch mean. These observations concern first-round decisions under fixed-eight data. Counterfactual deeper expansions and their learning effects are unavailable. [Replay statistics](transfer_replay.json)

![Variance probes and length calibration](heldout_probe_diagnostics.png)

Across the new studies, the ledger totals 9.02 T4 assignment-hours, 96 optimizer updates, 1,062,990 verified training tokens, 2,125,980 optimization-token exposures and 789,752 diagnostic and evaluation tokens. Two interrupted attempts have an additional unknown token count. The account showed 122.62 units initially and 110.59 after release. The earlier final-project ledger separately records 1.99 assignment-hours and 132,611 training tokens. The matched-token four-arm trial and its three-seed effects remain unmeasured. Further qualification would need a newly registered study with more independent evaluation questions or training seeds to resolve changes of this size.
