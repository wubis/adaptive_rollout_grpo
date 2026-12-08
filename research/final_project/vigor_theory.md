# Why rank prompts by reward variance?

Jiang, Liu and Mirzasoleiman presented *Learning as Reasoning Unfolds* at COLM 2026. Its two theoretical results concern a gradient bound and a distributional model of optimization time. COLM publishes research on language models. The paper gives a theoretical RL contribution within that venue. The course's own venue approval is a separate determination. [Conference paper](https://proceedings.colm.cc/paper_files/paper/2026/hash/be977d7809d28c42634fc32a893dee23-Abstract-Conference.html)

## From a sampled group to an update

Fix a prompt $x$ and sample $G$ responses from the behavior policy. Let $r_j$ be the reward of response $j$, $\bar r$ the group mean and $\sigma^2=G^{-1}\sum_j(r_j-\bar r)^2$ the population variance. Use $A_j=(r_j-\bar r)/(\sigma+\epsilon)$ at each token of that response, where $\epsilon$ stabilizes division. A uniform group has zero centered rewards. It can still incur generation and optimization cost.

At token $t$ of response $j$, let $\rho_{jt}$ be the current policy probability of the sampled token divided by its behavior-policy probability, conditional on the same prefix. For clip width $c$, the contribution to the maximized objective is $\min(\rho_{jt} A_j,\mathrm{clip}(\rho_{jt},1-c,1+c)A_j)$. Here training averages over tokens within a response, responses within each original prompt, then prompts. We use one on-policy update, KL coefficient zero. Consequently a deeper group refines a prompt estimate while that prompt's total coefficient stays fixed. Sample-dependent group sizes can still bias the estimate.

## A bound on the signal

Code rewards as $-1,+1$ and let $p$ be the **observed** positive fraction. Then $\bar r=2p-1$ and $\sigma=2\sqrt{p(1-p)}$. For $0<p<1$ and zero stabilizer, positive and negative advantages are $\sqrt{(1-p)/p}$ and $-\sqrt{p/(1-p)}$. Averaging their absolute values gives exactly $2\sqrt{p(1-p)}$. If every ratio gradient has norm at most $M$, clipping removes or retains each local gradient and the triangle inequality gives $\|\nabla J_x\|\le M\sigma$. A positive stabilizer only shrinks the bound. With our zero/one encoding the same limiting advantages result, and the right side expressed in that encoding is $2M\sigma_{01}$. The gradient can cancel even when the bound is large. Neither its direction nor the improvement on unseen questions follows from this inequality. [Theorem 1 and Appendix D.1](https://arxiv.org/html/2607.22002v1#S4)

## A rollout budget spent in four rounds

Round $i=0,1,2,3$ generates $2\cdot2^i$ **new** responses for each surviving prompt. Every prompt starts active. Between rounds rank the active set by the variance of all its rewards so far and keep its top half. All responses, including the last responses of eliminated groups, enter the update. For eight prompts the active counts are 8, 4, 2, 1. Every round costs 16 responses. The final group sizes are four groups of 2, two of 6, one of 14 and one of 30. The schedule costs exactly as many draws as fixed-eight. Sorting ties on batch slot fixes an unspecified implementation detail. Within a round all candidates have equal group size, so changing the variance divisor from $G$ to $G-1$ would preserve the ordering. [Algorithm 1](https://arxiv.org/html/2607.22002v1#S4.SS2)

## Where the timescale ratio comes from

Let $u$ represent a prompt's underlying reward variance. Assume its upper tail obeys $P(u>z)=(u_{min}/z)^k$ for $z\ge u_{min}>0$ and $k>1$. Retaining a fraction $\alpha^i$ puts the threshold at $u_{min}\alpha^{-i/k}$. The mean variance among survivors is $\alpha^{-i/k}$ times the initial mean. With expansion $\gamma$ and $T$ rounds, round $i$ accounts for a share proportional to $(\alpha\gamma)^i$ of all draws. Thus rollout-weighted variance amplification is

$$\eta=\frac{\sum_{i=0}^{T-1}(\alpha\gamma)^i\alpha^{-i/k}}{\sum_{i=0}^{T-1}(\alpha\gamma)^i}.$$

The authors use a characteristic time proportional to the inverse cube root of effective variance, motivated by a reward hitting-time lower bound. For $\alpha\gamma=1$, the modeled speed ratio is $[\sum_{i=0}^{T-1}\alpha^{-i/k}/T]^{1/3}$. Shortening a model timescale gives no guarantee on observed wall time. Binary variance is bounded, so an unbounded Pareto law can at most approximate a finite range. Substituting ideal rankings for noisy probe rankings is consequential. With two binary probes, even a true 50% success prompt appears uniform half the time. [Theorem 2 and Appendix D.2](https://arxiv.org/html/2607.22002v1#A4)

## What the experiments measured

The authors report a best-checkpoint six-benchmark mean of 30.1 for VIGOR and 29.5 for GRPO on Qwen2.5-1.5B. Individual benchmarks move in both directions. Their Qwen2.5-3B efficiency result measures rollout count to target. Their math pipeline uses verl, vLLM and a much larger prompt batch, with up to 2,560 response tokens for Qwen models. This project's LoRA learner, eight-prompt batches, GSM8K and short cap change the experimental setting. The conference PDF, arXiv version and senior author's publication entry supplied no identifiable VIGOR code link. Algorithm 1 is the reference for schedule fidelity. Official code parity remains unverified. [Experiments](https://arxiv.org/html/2607.22002v1#S5) · [Author publication list](https://baharanm.github.io/publications/)
