# Which quantity does each allocator optimize?

| Method | Evidence available at decision time | Decision |
|---|---|---|
| Fixed-eight GRPO | Batch membership | Give every prompt eight responses. |
| VIGOR | Current nested rollout prefixes | Rank by within-group reward variance and expand the top fraction. [Algorithm 1](https://arxiv.org/html/2607.22002v1#S4) |
| DAPO | Rewards of sampled groups | Dynamic sampling filters uniform groups and samples more prompts to fill a training batch. [DAPO](https://arxiv.org/abs/2503.14476) |
| VIP | Embeddings and past rewards | Estimate success probabilities with a Gaussian process and distribute rollout counts to reduce a loss-dependent gradient variance proxy. [Paper](https://arxiv.org/abs/2602.01601) · [Author code](https://github.com/HieuNT91/VIP) |
| CoBA-RL | Historical success and aggregate failure | Assign draws by the marginal increase in a saturating capability-weighted utility. [Paper](https://arxiv.org/abs/2602.03048) · [Author code](https://github.com/Within-yao/CoBA-RL) |
| SARA | Current binary prefix | Estimate the posterior chance of a mixed group, stop saturated groups and admit fresh prompts. [Paper](https://arxiv.org/abs/2607.26253) |
| Dr. GRPO | Rewards and response lengths at optimization | Changes normalization in the loss to reduce length and difficulty biases. It supplies no prompt-expansion schedule. [Paper](https://arxiv.org/abs/2503.20783) |

The intervention here holds the VIGOR round sizes and survivor counts fixed and changes only their ranking. Its utility proxy comes from the rollout-weighted variance calculation in VIGOR. Its cost proxy uses observed response lengths within the current batch. VIP's constrained optimization and CoBA's marginal-value calculation motivate comparisons of objective functions, but neither establishes optimality for this ratio. Prior DEV-017 used a single pairwise decision and adapted CoBA's published decision kernel. Its outcomes describe those earlier arms. [Historical source and mechanism audit](../dev017_literature_methods.md)

Two closer precedents limit the novelty claim. DUET explicitly estimates token costs in a cost-weighted Neyman allocation and couples that allocation to a within-response abort mechanism. Knapsack RL models prompt-budget choices with a predicted learning value and cost. Both already study heterogeneous generation costs. Our contrast is an ablation inside VIGOR's nested active sets with fixed round sizes. We claim neither first use of cost-sensitive RLVR nor optimal budget allocation. [DUET §3](https://arxiv.org/html/2605.08441#S3) · [Knapsack RL, ICML 2026](https://proceedings.mlr.press/v306/li26v.html)
