# Does adaptive rollout depth buy better GRPO updates?

## Abstract

Can a four-response history identify which math prompt should receive four more GRPO rollouts? We registered and tested two predictors before exposing their evaluation outcomes. On 36 development prompts, a signed first-token gradient predictor had a Spearman correlation of **0.187** with measured marginal value per token (95% prompt-bootstrap interval **−0.139 to 0.463**). On 16 prompts with fresh T4 draws, a predictor using all **1,089,536** trainable LoRA coordinates had a correlation of **−0.234** with measured reduction in fixed-eight gradient error per token (**−0.694 to 0.262**). Both lost to random allocation and round-robin on their respective paired extension tasks. History acquisition erased the apparent token saving from shorter groups in both experiments. Two genuine fixed-8 GPU updates verified the training path. Neither predictor qualified for a multi-seed learning trial. The effect on held-out accuracy at matched training-token budgets remains unestimated. [First-token results](dev013_results.json) · [Full-gradient results](dev014_results.json) · [Historical fixed-8 replication](dev012_seed_replication.md)

## Motivation and background

Fixed-eight GRPO spends eight responses on every training question. For binary rewards, eight successes or eight failures give zero standardized advantages. This provides a reason to investigate allocation. It leaves open whether the extra samples improve a policy. A scheduler can increase the number of mixed groups by repeatedly selecting familiar, cheap-to-grade questions. The resulting update can move the model away from the direction that improves performance on new questions.

At the behavior policy with the PPO ratio equal to one and KL coefficient zero, write the response score as $s_i=L_i^{-1}\nabla_\theta\log\pi_\theta(y_i\mid q)$. Here $L_i$ is the unpadded completion length including EOS when present. The repository's prompt contribution on ascent is

$$G_n(q)=\frac1n\sum_{i=1}^n \frac{r_i-\bar r}{\sqrt{\bar r(1-\bar r)}+10^{-6}}\,s_i.$$

A new response changes the denominator and the advantages of every existing response. The batch update averages $G_{n_q}$ over prompts. This gives each prompt the same explicit loss weight even when its group size differs. Its **expected** contribution can still depend on depth through finite-sample standardization and through any outcome-dependent selection. Both screens use fresh responses for the groups being compared. [GRPO in DeepSeekMath](https://arxiv.org/abs/2402.03300) · [Repository normalization](../fixed8.py) · [Prompt-balanced update](../smoke_fixed8.py)

## Related work and research contribution

| Approach | Evidence relevant to this experiment |
|---|---|
| Filtering and sequential sampling | DAPO uses dynamic sampling. SARA uses early reward observations to continue, commit or abandon a question. Adaptive sampling of uniform groups is established prior work. [DAPO](https://arxiv.org/html/2503.14476) · [SARA](https://arxiv.org/abs/2607.26253) |
| Variance and token-cost allocation | VIP predicts success probabilities to reduce gradient variance. DUET uses a pre-rollout surrogate for depth and also controls within-response stopping. Knapsack RL treats heterogeneous rollout budgets as a value-versus-cost problem. These mechanisms motivate simple controls and charging the predictor's own inputs. [VIP](https://arxiv.org/html/2602.01601v3) · [DUET](https://arxiv.org/html/2605.08441v2) · [Knapsack RL](https://proceedings.mlr.press/v306/li26v.html) |
| Down-sampling after generation | PODS selects a subset of already generated responses to reduce update cost. A saving in optimized tokens can coexist with unchanged generation expenditure. The two budgets are therefore recorded separately here. [PODS](https://arxiv.org/abs/2504.13818) |
| Estimator and selection bias | Dr. GRPO identifies normalization effects. The U-statistics analysis of group size studies the RLOO estimator, and PAIR studies inclusion under prefix selection. Their results depend on the objective and sampling rule. The equations above retain the existing standardized, response-mean loss. [Dr. GRPO](https://arxiv.org/abs/2503.20783) · [U-statistics analysis](https://arxiv.org/abs/2611.33064) · [PAIR](https://arxiv.org/abs/2608.11368) |
| Active learning and importance sampling | BADGE uses gradient embeddings to select diverse examples for labeling. Katharopoulos and Fleuret include an efficiency test for variance-reducing importance sampling. Gradient information can change sampling decisions in both settings. Neither establishes that another group-normalized on-policy response improves held-out math accuracy. [BADGE](https://arxiv.org/abs/1906.03671) · [Importance sampling](https://proceedings.mlr.press/v80/katharopoulos18a.html) |
| Other neighboring methods | Capability-dependent budgets, targeted exploration, Bayes-adaptive allocation and conformal stopping already appear in this literature. They involve different training dynamics, utilities or coverage assumptions. [CoBA-RL](https://arxiv.org/abs/2602.03048) · [XRPO](https://arxiv.org/abs/2510.06672) · [AdaRoll-GRPO](https://arxiv.org/abs/2610.37429) · [C-GRPO](https://arxiv.org/abs/2611.05591) |

The contribution here is a reproducible measurement of **which extra draws were worth their cost under explicitly defined gradient targets**. It includes disjoint evaluation instruments and a failure threshold registered before computing outcomes. No broad algorithmic novelty claim follows. The earlier source review documents additional distinctions between published methods and the local learner. [Prior source review](learning_utility_review.md)

## Problem formulation and method selection

For an allocation policy $a$ with cumulative generated training tokens $B$, the efficacy estimand is $E_s[\mathrm{Acc}_{\mathrm{heldout}}(\theta^a_s(B))-\mathrm{Acc}_{\mathrm{heldout}}(\theta^{8}_s(B))]$ over paired training seeds $s$. Hardware, prompt distribution, scorer, optimizer, update weighting and evaluation prompts must match. Earlier first-mix and budget-lookahead results address collection efficiency. For example, DEV-006's highest-budget A100 comparison attained its four-group target on all 25 trials with both filtering and lookahead, while consuming 250,156 and 270,359 aggregate tokens, respectively. A new rule must earn the expense of an online learning comparison. [DEV-006](dev006_budgeted_allocation.md)

### Signed update alignment in a realizable policy direction

Add a shared bias vector $b$ to the logits at the first generated token only. Its sequence score at $b=0$ is $e_t-p_q$, where $t$ is the first token and $p_q$ its conditional distribution. All later conditional token distributions remain those of the base model. For mean sampled reward $J$, the population derivative is $h=E_q\operatorname{Cov}_q(R,e_t)$. For small step size $\eta$, the reward difference between following two group updates is $\eta\,h^T(G_8-G_4)+O(\eta^2)$. A large gradient pointing against $h$ has negative first-order value.

For $k$ successes in $n$, let $v=(k/n)(1-k/n)$. Conditional on $k$, the expected projected update equals $v/(\sqrt v+10^{-6})$ times the difference in mean projected response scores between successes and failures. The candidate forecasts the change in this coefficient using a Beta-binomial predictive distribution after four historical responses. It estimates the class difference from those responses with one fitting-set pseudo-observation per class. Its score divides projected change by the estimated cost of four more responses. This construction explains both why the statistic might work and why a short history can produce an unstable ranking. [Full derivation and assumptions](dev013_design.md) · [Predictor](../methods/first_token_value.py)

### Full-gradient disagreement as an alternative

A distinct target is to approximate the original prompt's *expected fixed-eight LoRA update*. Let $\mu_q=E[G_8\mid q]$ and let $\hat\mu_q$ be the mean of three independent fixed-eight groups. The reference reduces evaluator noise while preserving the finite-eight normalization. The quantity

$$\widehat D=(G_8-G_4)^T(2\hat\mu_q-G_4-G_8)$$

estimates the reduction in squared Euclidean error to $\mu_q$. Conditional on the fresh four/eight responses it is unbiased over the independent reference, since the squared reference norm cancels. The candidate estimates prompt variability as half the squared difference of two disjoint, two-response history gradients divided by the four-response history token cost. This extrapolates across group sizes and uses every trainable q/v LoRA coordinate. For a locally $L$-smooth objective with gradient $\mu_q$, the ascent lower bound at step size $1/L$ is $J(\theta)+(\|\mu_q\|^2-\|G-\mu_q\|^2)/(2L)$. This gives MSE reduction an optimization interpretation under explicit assumptions. Even exact tracking of $\mu_q$ can be unhelpful when the baseline objective gives a poor update or Adam scales its coordinates differently. [Frozen alternative and pre-generation amendment](dev014_design.md) · [Gradient computation](run_dev014.py)

## Experimental methodology and baselines

**DEV-013.** One verified A100 cache contains 960 frozen Qwen2.5-Math-1.5B completions and 261,309 generated tokens on 60 previously inspected Algebra development questions. A seeded prompt split assigns 12 questions to fitting, 12 to a reference direction used exclusively for evaluation, and 36 to decisions. Within each decision prompt, indices 0–3 supply the history, 4–11 supply nested fresh groups, and 12–15 estimate first-token centering for measurement only. Sampling costs partition as follows. [Input identities and split](dev013_protocol.json)

| Role | Fitting | Reference direction | Decision history | Fresh groups | Centering instrument |
|---|---:|---:|---:|---:|---:|
| Cached completion tokens | 46,671 | 52,139 | 39,447 | 82,121 | 40,931 |

The evaluation role is protected by prompt and response identity. The online predictor sees a training-domain direction and four completed training responses. It never receives a grading key, future reward, centering draw or reference direction. The original draws came from one frozen checkpoint. Repeated sampling at changing checkpoints would change this distribution. The full cache represented 59,648 logical input tokens. DEV-013 generated and optimized zero new tokens.

The primary decision pairs questions and purchases one extension per pair. Round-robin picks the first, and random allocation has an analytic expected total gain divided by expected total cost. Coefficient-only and cost-only ablations test what the signed direction contributes. A separate deployment replay gives each arm a 90,000-token ceiling with worst-case reservations before dispatch. Fixed-8, random and round-robin need no history. Fitted costs and future evaluation draws never count as free online observations. [Replay and statistics](run_dev013.py)

**DEV-014.** A prespecified shuffle selected 16 of the 60 public Algebra development questions. The alternative requires no fit. For each question the T4 drew four history responses, committed the priority, drew eight fresh responses for a nested depth comparison, then drew three independent eight-response reference groups. Reference averages enter measurement only. The initial fixed-8 smoke used two separate public fixtures. The study restored the initial adapter before collecting any of the 576 measurement responses. The pre-generation amendment replaced a planned private-cache transfer with 24 fresh reference draws per question, and raised the hardware ceiling to 223,232 tokens and 5,400 seconds. All decision thresholds were registered before these draws. [Protocol and amendment](dev014_design.md) · [Exact settings](dev014_protocol.json)

Each of eight consecutive prompt pairs has one four-response extension to spend. The full-gradient priority competes with round-robin, the expected random coin, and a cheaper count of mixed history pairs per token. Extending every question gives the fixed-8 cost and allocation. The pairing holds the number of extensions fixed. Response lengths and the cost of obtaining a history still differ across policies. Prompt-bootstrap uncertainty and the two-reference-block sensitivity quantify two sources of measurement variability. [Statistical analysis](analyze_dev014.py)

## Results and statistical analysis

### First-token utility failed the prespecified screen

| Registered criterion | Observation | Decision |
|---|---:|---|
| Spearman rank correlation ≥0.20 | 0.187 | Failed |
| Lower 95% prompt-bootstrap bound >0 | −0.139 (upper 0.463) | Failed |
| Better than expected random gain/token | −0.035 versus +0.672, units of $10^{-8}$ | Failed |
| Better than round-robin gain/token | −0.035 versus +1.212, same units | Failed |
| At least four changed pairs | 8/18 | Passed |
| Mean online prediction <10 ms | 0.0028 ms | Passed |

All 4,000 bootstrap resamples had defined correlations. Resampling entire decision prompts preserves ties and within-prompt dependence. This interval conditions on the fitted and reference directions. Those directions had cosine **−0.141**, which makes instability of the cross-prompt direction a plausible explanation. The experiment cannot separate reference noise from genuinely different reward associations across prompts. [Machine-readable screen](dev013_results.json)

A post-hoc sensitivity independently resampled whole fitting, reference and decision prompts and re-estimated both directions on every draw. The 2.5th, 50th and 97.5th percentiles of rho were −0.378, 0.047 and 0.453. The analogous direction-cosine percentiles were −0.486, −0.066 and 0.381. The original cache contained 90 distinct first tokens. None of the 60 questions had the same first token on all 16 draws. The source of instability therefore extends beyond a constant first-token feature. This diagnostic changes no gate. [Sensitivity calculation](dev013_direction_sensitivity.py) · [Output](dev013_sensitivity.json)

![Signed value predictions and paired extension controls](figures/marginal_value.png)

*Figure 1.* Each point represents a decision prompt. The paired bars use total projected gain divided by total extra tokens. A correct ordering on a few high-value or low-cost prompts can change this aggregate even when rank correlation is small.

### Allocation and compute ablations

| Arm | Groups of 4 / 8 | History tokens | Loss-eligible tokens | Total charged | Logical input | Mixed groups | Sampled reward change, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-8 | 0 / 36 | 0 | 82,121 | 82,121 | 19,216 | 30 | +0.02511 |
| Random | 0 / 36 | 0 | 82,121 | 82,121 | 19,216 | 30 | +0.02511 |
| Round-robin | 0 / 36 | 0 | 82,121 | 82,121 | 19,216 | 30 | +0.02511 |
| Gradient predictor | 28 / 8 | 39,447 | 50,111 | 89,558 | 20,732 | 25 | +0.00614 |
| Coefficient only | 28 / 8 | 39,447 | 49,958 | 89,405 | 20,968 | 25 | +0.00003 |
| Cost only | 28 / 8 | 39,447 | 49,949 | 89,396 | 20,728 | 25 | +0.00106 |

All arms visited 36 prompts. The gradient predictor produced 0.279 mixed groups per 1,000 charged tokens, versus 0.365 for fixed-8. The three history-free arms could afford eight samples on every question in this finite pool, so their operational trajectories ended with the same groups. The paired screen still distinguishes random and round-robin when there is only one extension to spend. Coefficient and cost alone gave identical paired realized gain/token, −0.063 × $10^{-8}$. The signed component improved on these two ablations but failed the stronger simple controls.

The last column is a self-normalized importance estimate on 12 separate reference prompts following a fixed-size perturbation in the first-token head. It measures a restricted, one-step change in **sampled recorded reward**, with only 16 observations per reference prompt. No LoRA learning or greedy accuracy was measured in this replay. The candidate consumed 9.1% more replay tokens than fixed-8. Including the non-amortized fitting set would raise the candidate's acquisition cost to 136,229 tokens. Its 442 unused tokens and 39,447 previously generated history tokens have different meanings. All acquired history remains charged. The recorded CPU analysis took 0.54 s and fitting took 0.14 ms. [Raw numerical summaries](dev013_results.json)

![Group sizes and acquisition costs by replay arm](figures/allocation_cost.png)

*Figure 2.* The dashed line is the operational replay ceiling. The 4-response bars count prompts where charging history left insufficient budget to extend the group to eight. Loss-eligible tokens are counterfactual in this replay.

### Full-gradient disagreement failed the alternative screen

The full-gradient predictor had **rho −0.234** on all 16 decision prompts (95% prompt-bootstrap interval **−0.694 to 0.262**, all 4,000 replicates defined). Both the registered 0.25 point threshold and positive lower-bound requirement failed. Using two independent reference blocks in place of three gave rho −0.197 (−0.688 to 0.314). This sensitivity preserves the signs of all measured reductions, with ten positive, three zero and three negative. Buying more samples sometimes moved the realized estimate farther from its reference. A positive measurement on most individual prompts did not guarantee positive aggregate gain for the selected portfolio.

| One extension per pair | Aggregate MSE reduction per extra token, ×10⁻⁶ | Groups of 4 / 8 | Fresh loss-eligible tokens | History | Total charged | Mixed groups / 1k charged tokens |
|---|---:|---:|---:|---:|---:|---:|
| Gradient disagreement | −6.519 | 8 / 8 | 25,176 | 16,062 | 41,238 | 0.315 |
| Random expectation | −2.276 | 8 / 8 | 26,018 | 0 | 26,018 | 0.480 |
| Round-robin | +2.981 | 8 / 8 | 25,705 | 0 | 25,705 | 0.467 |
| Mixed history pairs per token | −6.337 | 8 / 8 | 24,947 | 16,062 | 41,009 | 0.293 |
| Fixed-8, extends both | −2.276 | 0 / 16 | 34,265 | 0 | 34,265 | 0.379 |

Every arm visits 16 prompts. The table gives counterfactual collection costs from common draws. Fixed-8 spends on all extensions so its gain/cost ratio equals the ratio of expected totals for a fair coin in every pair. The gradient predictor produced 13 mixed groups, the same count as fixed-8, at 20.4% higher charged cost. Round-robin produced 12, and the fair coin produces 12.5 in expectation. No gradients from these counterfactual arms were applied to the policy. [Verified full-gradient results](dev014_results.json) · [Paired analysis and table generation](plot_dev014.py)

The predictor changed **2/8** decisions from round-robin, below the required three. Seven of sixteen priorities were exactly zero. When both two-response history pairs have uniform rewards, their difference is identically zero even if a fresh group will have a useful gradient. The mixed-pair count alone selected the same extension in seven of eight pairs as gradient disagreement. Knowing all LoRA coordinates added little decision information in this sample. The history forward/backward and priority calculation used **19.33 s**, or **6.13%** of the estimated 315.54 s to generate four extra responses per prompt. This passed the 20% threshold. Acquiring the history itself took another **320.30 s**. Adding it raises the observed time to 107.6% of that comparator.

A descriptive analysis resampled the eight whole decision pairs 4,000 times, retaining the common realizations for each arm. The 95% percentile intervals for candidate minus control, in units of 10⁻⁶ MSE reduction per token, were [−19.92, +2.97] against random and [−34.45, 0.00] against round-robin. The atom at zero arises because the candidate changed only two pairs. This post-hoc analysis is conditional on the observed prompt sample and reference draws. The results support stopping this candidate under the original rules. They do not establish that its population correlation is negative.

![Full-LoRA history priority against marginal gradient-error reduction and controls](figures/full_gradient_value.png)

*Figure 3.* Midranks display ties at zero priority. The right panel uses total realized reduction in squared error divided by total extension tokens. Positive values mean moving closer to the independent fixed-eight reference.

## Historical learning performance across seeds

The development comparison that actually changed group size trained fixed-4, fixed-8 and fixed-16 from a common initial checkpoint, one seed and four updates per arm. Terminal recorded scores were 34, 34 and 35 out of 64, respectively, at 18,315, 17,095 and 17,915 training tokens. Fixed-4 used 7.14% more training tokens for the same score. Fixed-16 used 4.80% more for one extra credited answer. Neither cleared the frozen improvement gate. [DEV-007](dev007_learning_controls.md)

| Fixed-8 run | Recorded correct at 0 / 10 / 20 | Training / optimized tokens | Evaluation tokens | Change, pp | Normalized trapezoidal AUC bounds |
|---|---|---:|---:|---:|---:|
| Seed 83, discovery | 26 / 31 / 32 | 90,019 | 53,683 | +9.375 | 0.4602–0.4773 |
| Seed 97, replication | 26 / 26 / 25 | 92,733 | 56,525 | −1.563 | 0.4011–0.4036 |
| Seed 113, replication | 26 / 25 / 25 | 89,961 | 56,210 | −1.563 | 0.3931–0.3960 |

At the predeclared terminal checkpoint, discovery had six wins and zero losses on paired questions (one-sided exact $p=0.015625$). Both replication seeds had zero wins and one loss ($p=1$ each). The sample SD of final scores across all three seeds is 6.31 percentage points, descriptive only because discovery was selected first. Across the two registered replications the final scores coincide. Pooling question-seed rows would give spuriously narrow uncertainty. The original question of a paired **adaptive-minus-fixed** effect remains separate. [Discovery](dev011_memory_repair.md) · [Seed repetitions](dev012_seed_replication.md)

![Historical fixed-eight development learning measurements at generated-token checkpoints](figures/fixed8_learning.png)

*Figure 4.* Blue points show the known initial and terminal token coordinates. The green interval locates the recorded step-10 accuracy within provable token bounds. Each ten-update half contained 160 answers of length 1–384. With terminal spend $T$, step-10 spend lies in $[\max(160,T-61{,}440),\min(61{,}440,T-160)]$. The shading spans possible linear connections through these measurements. The table bounds normalized trapezoidal AUC under the same convention. Exact step-10 spends require the private ledgers. The three seeds do not constitute a token-matched adaptive learning curve. [Figure code](plot_dev013.py)

## Scoring reliability

All **960/960** historical v2 rewards and statuses were independently recomputed by running the same software. There were 471 credited, 208 incorrect, 281 unparseable and 377 truncated responses. A separate deterministic extractor ignores the gold answer and accepts only a single terminal, closed numeric box on an untruncated response passing original-task boundary checks. It uses exact rational arithmetic for integers, decimals and rational literals. Of 53 numeric-reference prompts, 199/960 responses met this rule. V2 and the literal check agreed on 155 correct and 44 incorrect answers. The other 761 responses fall outside this cross-check. A valid box can still answer an intermediate or different question.

The narrower reference endpoint asks whether an answer *both* satisfies the literal format and matches its numeric reference. On 11 eligible reference prompts the predictor correlation was 0.091 (95% interval −0.253 to 0.408). This sensitivity retains abstentions as failures of the narrow event. It supplies no mathematical verdict on other formats. DEV-005 had found seven extraction mismatches in 31 clear targeted views for **each** of v2 and v3, including six missed correct answers. DEV-008's non-independent audit found 12 complete correct answers recorded as unparseable among 43 clear targeted views. Neither audit estimates prevalence across the corpus. Historical rewards are preserved. [Scoring audit](dev013_audit.py) · [DEV-005 and DEV-008](experiments.md)

The fresh CUDA archive contained 288 recorded correct, 145 incorrect and 159 unparseable answers, with 247 truncated responses across categories. The same v2 software reproduced all 592 scores. Exact terminal-literal comparison covered 132 answers (100 correct, 32 incorrect), with zero disagreements. None of the 16 decision prompts had all 36 history, fresh and reference labels covered by this rule. Restricting the full-gradient experiment to wholly cross-checked groups therefore leaves no prompt on which to estimate its registered endpoint. [Fresh scoring reconciliation](dev014_results.json)

Verifier studies also distinguish systematic category-dependent errors from random label noise. A low disagreement rate on closed numeric boxes cannot resolve the parser’s behavior on unfinished or prose-valued answers. [Category-level verifier audit](https://arxiv.org/abs/2609.01354) · [Systematic verification error](https://arxiv.org/abs/2605.02909)

A shuffled packet contains 36 original problems and responses. The sealed key maps the cases to references and recorded labels. A reviewer first locks original-task extraction, including ambiguity, before the separate gold stage. All 36 cases await independent review. This includes partial arithmetic, alternative formatting and truncated answers wherever sampled. Only the blind bundle is intended for the first reviewer. [Reviewer workflow](workflow.md)

## Implementation and numerical checks

The work began at `c20a8bc7acce24ddd341d2528f680691cc6d634f`, the merge of Emily’s continuation branch. We retained the existing generator, standardization, reward scorer, optimizer, fixed-8 learner, and historical records. The common update accepts unequal group sizes with `group_size=None` and uses $1/(B n_q)$ per completion before its token mean. Tests compare gradients and Adam parameters against an explicitly prompt-averaged objective and compare default fixed-8 with explicit eight. The existing activation-checkpointing wrapper uses the fixed-eight path. The two proposed priorities have separate research implementations with no access to gold keys, pending responses or endpoint instruments. [Updates](../smoke_fixed8.py) · [Learning-control tests](../tests/test_learning_controls.py) · [First-token predictor](../methods/first_token_value.py) · [Full-gradient statistic](../methods/gradient_disagreement.py)

The full-gradient measurement differentiates mean completion log-probability and then combines scores with the advantages for the complete group. A mixed eight-response group needs at most eight backward passes even when both depths are evaluated. A uniform group contributes an exact zero. CUDA runs with the previous memory repair and zero dropout. The tests compare both signed, flattened gradient vectors to the common learner, verify the historical log-probability tolerance, and check that a bad behavior-policy log-probability aborts. Other tests cover group-specific normalization, equal prompt weighting, checked per-chunk reservations, deterministic placement of observations into roles, and optimizer/RNG checkpoint recovery. [Gradient parity tests](../tests/test_dev014_score_gradients.py) · [Recovery tests](../tests/test_warmup_fixed8.py)

The alternative CUDA worker logs prompt IDs, phases, seeds, every completion token, behavior log-probabilities, truncation and v2 reward. It hashes source and configuration, writes both smoke checkpoints, restores the initial policy exactly, and publishes each finished question together with its ledger and response-prefix hash. The watcher downloads clean boundaries and verifies the terminal archive. The retrieval scripts keep the private completion text and adapter weights under ignored `artifacts/`. Hashes and per-question statistics support independent reanalysis. [Worker](run_dev014.py) · [Watcher](../scripts/watch_dev014.py) · [Reconciliation](verify_dev014.py)

### Local systems check

The 8 GiB Apple M3 reported a recommended GPU working set of 5.33 GiB. For this separate compatibility test we used the smaller pretrained Qwen2.5-0.5B model, two fixed public prompts, two groups of eight responses, and cap 128. The FP16 base produced two mixed groups but differed from its training forward by **0.040953** log-probability units. Training stopped before an optimizer step. A single registered FP32 repair retained the seed, questions, optimizer, cap and original 0.01 threshold. It finished one actual LoRA update with maximum discrepancy **0.0000520**, a nonzero adapter change and a verified checkpoint. Neither attempt measures held-out learning efficacy. [Smoke protocol](dev013_smoke_protocol.md)

| Metal attempt | Generated | Optimized | Logical input | Evaluation | Worker s | Sampled peak active / driver GiB |
|---|---:|---:|---:|---:|---:|---:|
| FP16, numerical failure | 1,650 | 0 | 616 | 0 | 43.72 | 1.09 / 1.16 |
| FP32, completed | 1,758 | 1,758 | 616 | 0 | 72.54 | 2.06 / 2.94 |

The unsuccessful generation remains charged. For both the older optimizer metrics and the new smoke reports, the outer generator ledger owns generation and input-token counts. Inner optimizer metrics give the loss/optimized count. The monitor sampled Metal memory at 100 ms resolution. [FP16 record](dev013_mps_fp16.json) · [FP32 record](dev013_mps_fp32.json)

### Colab execution and total new compute

A Tesla T4 with 14.56 GiB and PyTorch 2.14.1+cu130 completed a genuine FP32 fixed-8 LoRA update on Qwen2.5-Math-1.5B. Both smoke groups were mixed. The update took 7.11 s within the 42.85 s smoke, changed the saved adapter and optimized all 1,865 generated tokens. Maximum old/current log-probability error was 0.0000458 in the smoke and 0.0001002 during subsequent gradient measurements (tolerance 0.01). The worker restored and rechecked the initial adapter. All 592 generated responses, logical input lengths, role-specific completion costs, source hashes, final response prefix and both smoke checkpoints reconciled locally. The upstream checkout and 1.5B weight file were SHA-verified on the GPU machine. [Results and execution identities](dev014_results.json) · [Hardware and provenance](dev014_compute.json)

| Device and role | Generated completions, tokens | Logical input tokens | Optimized tokens | Sampling or worker time |
|---|---:|---:|---:|---|
| T4 fixed-8 smoke | 1,865 | 616 | 1,865 | 42.85 s smoke overall |
| T4 history | 16,062 | 3,412 | 0 | 320.30 s sampling |
| T4 fresh counterfactual groups | 34,265 | 6,824 | 0 | 631.09 s sampling |
| T4 independent reference only | 107,854 | 20,472 | 0 | 2,038.49 s sampling |
| **T4 worker total** | **160,046** | **31,324** | **1,865** | **3,475.30 s worker** |
| M3 both attempts | 3,408 | 1,232 | 1,758 | 116.27 s worker |
| **All new GPU attempts** | **163,454** | **32,556** | **3,623** | **3,591.56 s worker** |

The total comprises 3,623 optimizer-used tokens, 158,181 frozen-screen tokens and 1,650 generated tokens from the failed Metal smoke. New held-out greedy evaluation consumed zero tokens. The T4 separately performed 462 frozen response-gradient backward passes covering 124,619 completion tokens, including 22 history passes over 5,779 tokens. These were diagnostic computations on already generated responses. Input counts are logical prompt tokens summed over responses. Training repeats and decode-cache operations do not create additional generated tokens. Reference responses incur real research cost and supply no information to the allocation decision.

Peak T4 PyTorch allocation was **6.79 GiB**. Board-memory sampling peaked at 8,835 MiB. The 647 utilization samples covered 3,257.26 s of the worker and averaged 79.19%, equivalent to 2,579.32 fully active GPU seconds over the observed intervals. Board energy integrated over those intervals was 0.0591 kWh. The worker occupied the T4 for 57.92 minutes. The account balance moved from 138.71 to 137.33 existing Colab compute units at the displayed 1.32 units/hour, including allocation outside worker execution. The final usage check showed zero active assignments. The Metal timings are wall time on a different device. The historical A100 cache and prior T4 training runs are excluded from new compute. [Resource summary](dev014_compute.json)

## Limitations and future research

The frozen population is 60 Algebra development problems. All 60 normalized problem texts are distinct, but earlier studies have inspected the population. A held-out fold within these questions assesses generalization of a priority statistic across prompts at a fixed checkpoint. It cannot estimate performance on a fresh task population or the distribution produced by an evolving policy. Neither estimator has a history-free cold start. The cost of obtaining prompt history matters even if the final scalar ranking takes microseconds.

The first-token intervention is a deliberately narrow direction available from real cached sequences. The full-gradient alternative uses all trainable adapter coordinates, but the Euclidean distance to a fixed-eight gradient weights directions differently from AdamW. Its high-sample reference still contains only three separately normalized groups. Both targets can diverge from greedy mathematical accuracy. With 36 or 16 decision prompts, bootstrap intervals are descriptive development uncertainty. Repeated responses within a question do not increase the number of independent prompts.

For a future candidate, the empirical bridge would be a signed validation loss or reward change after an actual update on a separate development population, with the training-domain selector blinded to that evaluation. Independent adjudication of answer extraction would make the held-out endpoint more interpretable. A learning trial requires a fresh split excluding previously inspected questions, the shared scorer and optimizer, prompt-balanced loss, matched cumulative generated training tokens, and all prespecified seeds. The registered target is five paired seeds, with three as an exploratory minimum, a 90,000-token terminal endpoint and a three-percentage-point meaningful difference. Intermediate 30k and 60k evaluations, AUC and compute instrumentation belong to that trial. Its evidentiary standard cannot be met by selecting a favorable seed or increasing mixed-group yield. [Endpoint design](dev013_design.md)

## Conclusion

Neither four-response statistic identified a reliable way to buy useful extra GRPO responses on these development questions. The signed predictor was inexpensive but depended on an unstable cross-prompt direction. The full-gradient alternative used the actual learner's parameters and passed its timing criterion, yet offered few distinct decisions and lost to both simple controls. The prespecified stopping rules ended the investigation after the one alternative. The fixed-8 learner remains the tested baseline. An adaptive-minus-fixed held-out learning curve, paired seed effect and accuracy AUC difference require a qualifying allocator and a fresh efficacy experiment.

## Reproducibility and research assistance

The original fixed-8 baseline, historical thresholds and failed studies remain available on `main`. The research branch contains the two registrations, source and configuration hashes, aggregate numerical results, scripts and tests. The frozen-policy replay independently reproduced every non-timing result and the complete decision ledger byte for byte (`bd29abe25c32c218dd053748ae3fd10a20172b2255dfcb97d6b083be59628bf0`). The complete local suite passed 220 tests with zero skips. The Git repository excludes raw responses, reference keys, credentials and trained weights. Source-selected packages and review instructions are documented in the workflow. [Execution instructions](workflow.md#reproduce-the-gradient-value-studies) · [Historical fixed-8 handoff](fixed8_handoff.md)

Codex assisted with the research design, primary-source review, implementation, execution, numerical analysis and writing. The automated scoring checks and computational reproduction recorded here are distinct from independent human mathematical judgments.
