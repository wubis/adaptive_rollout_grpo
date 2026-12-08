# DEV-017: Adaptive rollout mechanisms and reproduction scope

Source check: 6 December 2026. This review distinguishes the papers' stated
objectives from the endpoint of this project: held-out learning accuracy at the
same actual cumulative number of generated training tokens. A rollout-count
constraint does not itself match tokens, wall time, or optimizer exposure.

## Source identity and publication status

- **VIP:** Hieu Trung Nguyen et al., *Adaptive Rollout Allocation for Online
  Reinforcement Learning with Verifiable Rewards*. The current arXiv version is
  **2602.01601v3**, revised **5 March 2026**, following v1 on 2 February and v2
  on 3 February. The authors' arXiv record states **accepted at ICLR 2026**.
  [Version history](https://arxiv.org/abs/2602.01601) and
  [author-linked official code](https://github.com/HieuNT91/VIP).
- **VIGOR:** Heyang Jiang, Henry Liu and Baharan Mirzasoleiman, *Learning as
  Reasoning Unfolds: Progressive Rollout Allocation for Efficient Reinforcement
  Learning*. ArXiv **2607.22002v1**, **24 July 2026**. It is a **COLM 2026
  conference paper**, independently confirmed in the
  [official conference record](https://proceedings.colm.cc/paper_files/paper/2026/hash/be977d7809d28c42634fc32a893dee23-Abstract-Conference.html).
  The proceedings volume calls itself final pre-proceedings pending DOI
  assignment. No author-linked implementation was verified in the paper,
  proceedings entry, or [author publication page](https://redredsheep.github.io/).
- **SARA:** Pixel Nomand et al., *Early Verdicts, Better Budgets: Sequential
  Adaptive Rollout Allocation for Compute-Efficient RLVR*. ArXiv
  **2607.26253v1**, **28 July 2026**. The checked record is an **arXiv preprint**;
  a peer-reviewed venue was not verified. Its reproducibility statement says
  code will be released upon publication; no official repository was verified.
  [Record](https://arxiv.org/abs/2607.26253),
  [reproducibility statement](https://arxiv.org/html/2607.26253v1#S5).
- **CoBA-RL:** Zhiyuan Yao et al., *CoBA-RL: Capability-Oriented Budget
  Allocation for Reinforcement Learning in LLMs*. ArXiv **2602.03048v3**,
  **6 February 2026**, following v1 on 3 February and v2 on 4 February. The
  checked record is an **arXiv preprint**; no peer-reviewed acceptance was
  verified. [Version history](https://arxiv.org/abs/2602.03048) and
  [author-linked official code](https://github.com/Within-yao/CoBA-RL).

The term “paper mechanism” below includes publicly released preprints. It is
not a claim that every selected method has undergone peer review.

## VIP: Predict variance before allocating the incumbent batch

VIP predicts success probabilities from prompt embeddings and past training
rewards using a recursively updated Gaussian process. It chooses bounded,
variable rollout counts before current generation, minimizing a sum of
per-prompt variance proxies under a fixed **rollout-count** budget. It does
not require a fresh probe or replace uniform groups with fresh prompts.
Historical training observations update the predictor; embedding and kernel
computation remain additional costs.

For binary rewards coded as minus/plus one, its Dr. GRPO proxy has variance
`4 sigma_Z^2 p(1-p) (n-1)/n^2`; its stated RLOO counterpart is
`4 sigma_Z^2 p(1-p)/(n-1)`. The derivation assumes independent identically
distributed draws and reward/score-norm uncorrelation through second order.
Crucially, it studies a scalar assembled from **score norms**, rather than the
full vector gradient. Our standardized GRPO adds a random reward-standard-
deviation denominator, so these formulas and allocation optimality do not
transfer unchanged. Loss-specific fixed controls would be necessary if that
denominator were removed.

Experiments include Qwen2.5-Math-1.5B/7B and Llama-3.2-3B on DAPO-MATH-17k,
with AIME24/25 evaluation; tool-use experiments are also reported. Improvements
are metric- and setting-dependent. Unlike DEV-015, dispatch uses past predictive
state rather than the current four-response prefix. A faithful port needs GP,
embedding and loss work beyond the chosen allocator scope.
[Method, assumptions and experiments](https://arxiv.org/html/2602.01601v3#S4).

## VIGOR: Repeatedly expand high-variance prompts

VIGOR starts with small current-policy groups, ranks active prompts by empirical
reward variance, retains a top fraction, and increases the next generation
amount multiplicatively. New responses join existing responses before advantage
calculation; pruned prompts receive no further generation within the step.
There is no historical predictor, separate prediction rollout, or replacement
with fresh prompts. Uniform prefixes may be pruned; ties require an implementation
rule. All generated responses still incur cost.

The default schedule is `m0=2`, four rounds, selection fraction `0.5` and
expansion factor `2`, matched to eight rollouts per original prompt on average.
Its theoretical gradient-norm **upper bound** assumes binary rewards, bounded
importance-ratio gradients and a KL-free objective. This is not a variance-
minimization theorem or a guarantee of better gradient direction. Its timescale
calculation additionally assumes a Pareto variance model.

Reported math experiments use Qwen2.5-1.5B/3B/7B and Phi-4-Mini; coding uses
Qwen3-8B and LiveCodeBench v6. The paper reports up to 2.3 times fewer math
rollouts to a target accuracy. That is not a matched-generated-token result
for our learner. The DEV-017 mixed-priority pair rule reverses DEV-015's
recipient, but omits VIGOR's repeated ranking schedule. It is therefore a
**VIGOR-inspired adaptation**. A full schedule is feasible on one GPU, subject
to generation batching and explicit variable-group weighting.
[Algorithm 1 and experiments](https://arxiv.org/html/2607.22002v1#S4).

## SARA: Stop saturated prefixes and admit fresh prompts

SARA optimizes effective-group yield per rollout, collecting a target batch of
mixed groups. It updates a Beta belief from current binary rewards and uses
the posterior probability that a size-`k` group will become mixed. With a
uniform prior, an all-same prefix of size `n>0` has probability
`(k-n)/(k+1)`; an already mixed prefix has probability one. A threshold
abandons unlikely groups, and saved capacity admits fresh prompts. Probes are
reused in retained groups; abandoned probes still cost generation.

Defaults are `k=8`, probe size two, abandonment threshold `0.45`, commit floor
eight, and safety ceiling `6Bk`. Optional earlier commits introduce variable
group size; optional history warm-start introduces stale-policy assumptions.
This differs from DEV-015's fixed prompt pair and retention of every probe.
The posterior reliability claim requires the Beta/Bernoulli model; gradient
claims additionally require energy and cross-alignment assumptions. Neither
equal group weights nor mixed-group yield establishes an unbiased gradient.

Single-GPU 1.5B/3B math and planning experiments report about 22% fewer rollouts
than dynamic sampling; the combined SARA+DPS treatment changes prompt ordering
as well. Outcome-conditioned admission would require a new collector and
separate controls in our project. SARA is feasible but less directly verifiable
without released code and with important stopping assumptions.
[Predictor, algorithm and appendices](https://arxiv.org/html/2607.26253v1#S3).

## CoBA-RL: Maximize a capability-dependent utility

CoBA-RL gives each incumbent prompt a bounded rollout count to maximize an
explicit surrogate, not measured downstream improvement:

`V(n,p) = [1 - exp(-n p(1-p)/tau)] BetaPDF(p;alpha,beta)`.

Its capability-dependent Beta preference shifts with recent global failure
rate. The heap allocates the largest marginal utility first. For fixed
probabilities and positive temperature, marginal utilities decrease; the
separable equal-unit-cost problem has a greedy optimum. This statement does
not establish optimal training, token efficiency, or unbiased gradients.

The original information is prior training rewards, with no current-step
prediction probes. Variable groups remain in the incumbent batch, including
uniform groups; there is no sequential stopping or fresh-prompt replacement.
Historical responses train when collected, rather than becoming new on-policy
responses when revisited. Any separately generated warm-start would add cost.

Experiments use DAPO-Math-17k, 16 average rollouts, 4096-token response cap,
GRPO with clip-higher and bounds `[2,128]`, across Qwen2.5-7B and Qwen3-1.7B/4B.
The five-benchmark average for Qwen2.5-7B-Instruct rises from 42.24 to 46.78 in
the reported setup. This does not certify performance under our token budget,
LoRA learner or evaluator. Unlike DEV-015, utility varies continuously with
estimated success and global capability.
[Equations 4–10 and experimental setup](https://arxiv.org/html/2602.03048v3#S2).

## Official CoBA implementation and selected reproduction

The selected mechanism is the **official CoBA allocation decision kernel**,
including its wrapper, rather than only the paper's heap. The pinned revision
is `3baa16ffd2d0fec434fdd9bc7a85a9db11a07156` (5 April 2026).
The [allocator source](https://github.com/Within-yao/CoBA-RL/blob/3baa16ffd2d0fec434fdd9bc7a85a9db11a07156/recipe/coba_rl/budget_allocators.py)
has SHA256 `6336fdf22fd59faa8971c13c1a221f5387dec85bbefb9db5894cd23233b799f5`.
The checked download remains under ignored `artifacts/dev017-sources/`.

The wrapper adds base allocations, probability buckets below `0.05`, within
`[0.05,0.99]`, and above `0.99`, a partly reserved exploration budget, and
ordered weighted fallbacks. Heap ties use input index. Temperature depends on
clipped within-batch probability dispersion. These operations exceed the
paper's simple Algorithm 1 and must be included in decision parity.

The [official trainer](https://github.com/Within-yao/CoBA-RL/blob/3baa16ffd2d0fec434fdd9bc7a85a9db11a07156/recipe/coba_rl/coba_rl_ray_trainer.py)
allocates before generation and updates task history after scoring. Per-task
rates pool the last observed steps. Capability averages per-prompt rates within
each step and then averages recent steps equally; this is a sliding window,
not an exponential moving average. Unknown histories have explicit fallbacks.
The [launch script](https://github.com/Within-yao/CoBA-RL/blob/3baa16ffd2d0fec434fdd9bc7a85a9db11a07156/examples/coba_rl/run_qwen2.5_7b_coba_rl.sh)
uses window one and Beta parameter sum eleven; class defaults use three and
seven. These configurations must not be conflated.

DEV-017 preserves the decision logic but adapts its inputs: current four-response
training probes estimate each `p`; minimum/maximum groups are four/twelve, with
eight responses on average. Every probe trains. Capability uses only earlier
completed updates, with window three and parameter sum seven. This prevents
future-reward access but introduces current-prefix selection dependence.
It is **decision-kernel reproduction with a probe adaptation**, not reproduction
of the original training experiment or its historical estimator.

CoBA was selected for inspectable official code, a clear mathematical surrogate,
cheap CPU scheduling and a loss-independent interface. Its scheduler does not
require another model, gold access or a backward pass. One-GPU feasibility here
means allocator feasibility; learner readiness remains DEV-016's responsibility.
Parity tests address software behavior, not efficacy or publication quality.

## Interpretation for DEV-017

All five arms use the same learner. Fixed-8, uniform priority, mixed priority
and random depth separate allocation direction from variable group size.
CoBA adds a capability-dependent decision rule. No new gradient predictor is
introduced, and no method is promoted on mixed yield, Brier score or a gradient
proxy. Selection and finite-group normalization remain part of each treatment.

Variable-group weighting is an explicit integration choice. VIP's optimization
sums per-prompt proxies; that does not define our standardized loss. VIGOR and
CoBA preserve their training pipelines, and SARA specifies grouping/masking;
none licenses silently interchanging per-token, per-response and per-prompt
averages. DEV-017 retains DEV-015's equal-prompt, within-prompt response mean
with token means inside responses. This convention must be fixed across arms
and reported as a departure wherever the original trainer uses another mean.

DEV-015's three paired seeds have identical recorded terminal scores across
fixed, uniform-priority and randomized arms. That observation is preserved;
it neither establishes equivalence nor rules out allocation gains under a
validated learner. See [DEV-015 design](dev015_design.md) and
[recorded learning results](dev015_learning_results.md).
Mathematical caveats and the integration protocol are documented separately in
[DEV-017 mathematical analysis](dev017_mathematical_analysis.md) and
[allocation design](dev017_allocation_design.md).
