# DEV-017: mathematical scope and CPU validation

Status: allocator analysis and implementation checks; no DEV-017 learning result.
The estimand is held-out accuracy at matched cumulative generated training tokens.
Mixed-group yield, prediction calibration, and gradient proxies are secondary quantities.

## 1. Binary rewards and the value of another draw

For independent rewards $R_1,\ldots,R_n\sim\operatorname{Bernoulli}(p)$ at a fixed policy,

$$M_n=P(\text{mixed})=1-p^n-(1-p)^n.$$

The two excluded events are all correct and all incorrect. For $n\geq1$,

$$M_{n+1}-M_n=p^n(1-p)+(1-p)^n p.$$

Both terms decrease with $n$ for $0<p<1$; hence marginal mixed-group gains diminish.
For an additional block of $b$ responses, the gain is

$$M_{n+b}-M_n=p^n(1-p^b)+(1-p)^n\{1-(1-p)^b\}.$$

These are unconditional IID identities, not guarantees for a policy changing during collection.
Conditional on an observed uniform probe, the relevant continuation probability differs.
For example, after $n$ failures and known $p$, $b$ further draws mix with probability $1-(1-p)^b$.
When $p$ is unknown, integrating this expression requires an explicit inferential model.
Extending an already mixed group cannot increase its mixed indicator, although it can change its gradient.
Uniform priority and mixed priority therefore address different collection considerations.

## 2. What the existing learner averages

At the synchronized main revision, `fixed8.group_advantages` uses

$$A_i=\frac{R_i-\bar R}{s+\epsilon},\qquad
s^2=\frac1n\sum_i(R_i-\bar R)^2,\qquad\epsilon=10^{-6}.$$

Uniform groups have zero reward advantages. `smoke_fixed8.update_policy` averages token losses
within each completion, completions within each prompt, and then prompts within the update.
For $B$ prompts with sizes $n_q$, a response coefficient contains $1/(B n_q)$.
The existing `group_size=None` path permits unequal sizes without a new optimizer or loss.
All retained probes and extensions must be used when recomputing the final group's advantages.

Equal prompt weights avoid giving twelve-response groups three times the aggregate weight
of four-response groups. They do not fix dependence between observed rewards and chosen group size.
The completion token mean also differs from a sequence-score sum when lengths vary.
Changing length normalization or removing standardization changes the learner and needs a same-loss baseline.

For a fixed $n$, write $h_r=E[H\mid R=r]$ for a response score vector and $K=\sum_iR_i$.
Under IID sampling, conditioning on $K=k$ gives

$$E\!\left[\frac1n\sum_i A_iH_i\mid K=k\right]
=\frac{(k/n)(1-k/n)}{\sqrt{(k/n)(1-k/n)}+\epsilon}(h_1-h_0).$$

Consequently the expected standardized coefficient is a binomial average of the displayed factor.
It depends on $n$ even before any adaptive selection. At large $n$ and negligible $\epsilon$ it
approaches $\sqrt{p(1-p)}$, rather than the unstandardized coefficient $p(1-p)$.
For fixed-size unstandardized centering the coefficient is $(n-1)p(1-p)/n$.
Multiplication by $n/(n-1)$ yields the familiar RLOO/sample-covariance correction for fixed $n$.
This unbiased covariance identity does not justify a reward-dependent random $n$.

## 3. Reward variance is not gradient variance

Binary reward variance is $p(1-p)$. Gradient covariance additionally depends on score magnitude,
direction, reward-score association, response length, baseline dependence, and clipping.
Consider the valid one-token policy $p=\sigma(c\theta)$ at $\theta=0$.
Its reward variance is always $1/4$, whereas its score is $c(R-1/2)$.
Gradient covariance scales with $c^2$ although reward variance is unchanged.
Thus high reward variance is a useful description of observed outcomes, not a measured vector-gradient variance.

VIP's [v3 analysis, Sections 3–5](https://arxiv.org/html/2602.01601v3) studies the scalar
$\widetilde G=n^{-1}\sum_j A_j\|H_j\|_2$, using IID samples and reward/norm uncorrelation through
second-order moments. Its experiments additionally approximate norm variances as equal across prompts.
For rewards in $\{-1,+1\}$, its Dr. GRPO and RLOO scalar variances are respectively
$4\sigma_Z^2p(1-p)(n-1)/n^2$ and $4\sigma_Z^2p(1-p)/(n-1)$.
The relaxed Dr. GRPO allocation uses a lower bound of at least three responses.
The [author repository](https://github.com/HieuNT91/VIP) implements the associated prediction/allocation workflow.
These results concern unstandardized advantages and a rollout-count budget.

The scalar signed sum of norms is not the norm of the vector sum, nor its covariance trace.
A direct counterexample is the Bernoulli logit policy at $p=1/2$: $H=R-1/2$ and $\|H\|=1/2$.
The norm surrogate is identically zero because $\sum_i A_i=0$.
The actual signed standardized gradient is $s^2/(s+\epsilon)$, which is random and generally positive.
Constant norms satisfy the stated reward/norm uncorrelation requirements.
This separates the surrogate from actual gradient variance without making an empirical claim against VIP.

For standardized advantages an independent calculation is possible under the stronger assumption
that IID scalar norms are independent of the entire reward vector. Conditional variance then gives

$$\operatorname{Var}(\widetilde G)=\frac{\sigma_Z^2}{n}
E\!\left[\frac{s^2}{(s+\epsilon)^2}\right].$$

With $\epsilon=0$ and uniform groups defined as zero, this becomes $\sigma_Z^2M_n/n$.
Neither expression is VIP's Dr. GRPO/RLOO objective or a theorem for this repository's vector gradients.

## 4. Exact outcome-dependent selection counterexample

Use two identical one-token Bernoulli prompts with $p=1/2$ and score $H=R-p$.
Each receives four probes. If precisely one probe is uniform, assign eight extra responses
to the uniform group, mixed group, or randomly selected group according to the arm.
Otherwise assign four extras to each. Fixed-8 always assigns four extras to each.
Every arm generates sixteen responses and averages the two prompt gradients equally.

For final count $k$ among $n$ draws, define $v=(k/n)(1-k/n)$.
The current standardized gradient is $v/(\sqrt v+10^{-6})$; the RLOO gradient is $nv/(n-1)$.
Exact enumeration, with extension rewards independent of the decision, yields:

- Fixed-8: standardized expectation **0.46391299521697793**; RLOO **0.25000000000000006**.
- Uniform priority: standardized **0.468698941863867**; RLOO **0.2564427759740259**.
- Mixed priority: standardized **0.42128952106607653**; RLOO **0.22803368506493504**.
- Random recipient under the same trigger: standardized **0.4449942314649718**; RLOO **0.24223823051948046**.

These values are estimator expectations, not accuracy results or evidence favoring an allocation direction.
The true Bernoulli reward gradient is $p(1-p)=0.25$; fixed-size RLOO recovers it here.
Outcome-dependent allocation with probe reuse changes even that expectation.
Standardization adds its own group-size dependence, so fixed-8 standardized GRPO need not equal $0.25$.

An independent enumeration needs only probe counts $a,b\in\{0,\ldots,4\}$:
weight each pair by $\binom4a\binom4b/256$; apply the arm to choose extra counts $m_1,m_2$;
sum each final group's gradient over $J_q\sim\operatorname{Binomial}(m_q,1/2)$;
average the two group expectations; average both random recipients with probability $1/2$.
No model, gradient reference, or inspected response cache enters this calculation.

A simpler stopping example uses two probes and draws two more only after two failures.
Its expected final sample mean is $p+\tfrac12p(1-p)^2$, or $0.5625$ at $p=1/2$.
Equal prompt averaging cannot remove this within-prompt selection effect.

## 5. Scope of the selected CoBA-RL decision kernel

[CoBA-RL v3, Sections 2.3–2.4](https://arxiv.org/html/2602.03048v3) defines a nonnegative
capability-dependent Beta density $w_i$ and the surrogate
$V_i(n)=w_i(1-e^{-a_i n})$, where $a_i=p_i(1-p_i)/\tau$ and $\tau>0$.
The one-draw marginal is $w_ie^{-a_i n}(1-e^{-a_i})$, nonnegative and nonincreasing in $n$.
For fixed inputs, common integer bounds, and equal unit costs, taking the largest available marginal
solves this separable concave integer allocation problem. An exchange argument proves this:
an allocation containing a smaller selected marginal while excluding a feasible larger one can be improved.
Heap operations require $O((N+R)\log N)$ time and $O(N)$ memory for $N$ prompts and $R$ extra draws.

The [official implementation](https://github.com/Within-yao/CoBA-RL) is the parity reference.
Its complete wrapper reserves an exploration share and uses ordered weighted fallbacks
for hard, exploratory, and easy buckets. That wrapper is a heuristic: the inner heap's
separable-utility optimality statement does not apply to the full wrapper.
DEV-017 preserves the decision kernel while using empirical rates from four reused current probes,
bounds four and twelve, and capability history from the preceding three completed training steps.
Those information and scale choices are adaptations, not a reproduction of the paper's full training system.
Kernel parity does not establish that four observations accurately estimate a policy's pass rate.
The greedy guarantee optimizes the stated surrogate conditional on its estimates; it does not optimize
actual generated tokens, wall time, vector-gradient variance, or downstream accuracy.
Variable response lengths violate the equal-cost interpretation, and noisy rates do not become known probabilities.

## 6. Accounting, information, and interpretation

Reserve worst-case obligations before sampling: for a request of $m$ responses at cap $L$, reserve $mL$.
Then charge the actual generated lengths, including EOS, before releasing unused reservation capacity.
The outer coordinator must reserve the entire update and required evaluation separately.
All probes, abandoned answers, uniform groups, extra history, and failed partial generations consume budget.
Generated and optimized tokens coincide only when every generated training response is retained.
Pending generation must remain unreconciled after interruption until its actual spend is recovered.

The decision function receives observed binary training rewards, independent random bits,
and permitted completed training-reward history. Lengths and opaque completions remain in the bridge.
Gold answers, future rewards, evaluation outcomes, reference gradients, and reserved final data stay outside its API.
Lengths enter accounting rather than turning the selected rollout-count mechanism into a token-optimal method.
Deterministic tie order and persisted random state are part of the method, not implementation trivia.
Repeatedly inspected caches support development diagnostics only; they provide no independent efficacy validation.
CPU tests establish the identities, decisions, accounting, and declared information boundaries.
The allocator's learning effect remains an empirical question for the separately approved DEV-016 integration.
