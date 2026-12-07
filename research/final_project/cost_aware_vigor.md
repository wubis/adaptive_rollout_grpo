# Cost-aware progressive rollout allocation

VIGOR's timescale model averages reward variance over acquired rollouts. Consider a local planning surrogate that holds a prompt's variance fixed over the next round. For a candidate receiving $m$ new draws, its predicted contribution to the variance sum is $m\hat u_i$. Its predicted generated tokens are $m\hat c_i$. The ratio simplifies to $\hat u_i/\hat c_i$. This is a density heuristic for an indivisible, fixed-cardinality selection problem. Greedy density ranking need not maximize total value under the constraint. A marginal change in test accuracy cannot be inferred from either input.

$\hat u_i=\hat p_i(1-\hat p_i)$ uses every currently available zero/one reward. Let $h_i$ be the median length of that prompt's observed completions, $n_i$ its count, and $b$ the median of $h_i$ across all original prompts. Length includes the first EOS. Set $\hat c_i=(n_i h_i+2b)/(n_i+2)$. Shrinkage has its greatest influence at the two-response probe. The cap bounds all observations and a positive minimum length keeps the denominator nonzero. With two observations the median is their average, so an outlier can still influence the first decision. At later rounds medians resist isolated extremes. Medians can underpredict mean token cost for right-skewed distributions. Record the forecast before sampling and compare against the next block's realized mean length.

```text
Admit the complete 8B-response update only if 8B × cap tokens remain.
Start every prompt with an empty group.
For each new-block size in [2, 4, 8, 16]:
    For each active prompt reserve, generate, debit and append its new block.
    Before the next round, compute variance and shrunken cost from this prefix.
    Retain the half with the highest variance / cost, breaking ties by slot.
Normalize rewards within each finished group and update on all original prompts.
```

An update costs $8B$ draws. Sorting costs $O(B\log B)$ across the geometrically shrinking active sets for the fixed four-round schedule. Computing medians and retaining outputs adds length processing and memory proportional to the sampled data. The hard ledger uses the response cap as a worst-case reservation. It may leave a terminal balance unused. All arms use the same admission rule.

A shorter trajectory may enable more updates per token. It may also favor brevity, penalize genuinely valuable hard problems, or lose the opportunity to discover mixed outcomes among uniform prefixes. The selection rule is outcome-dependent and its estimates reuse the responses that determined survival. A high observed variance in a surviving group can reflect sampling noise. The policy changes after each update. A gain in logical tokens can disappear in wall time when batching pads to the longest completion or rounds serialize generation. The project tests this one substitution in the published schedule. Priority for the broader idea of compute-aware selection is unestablished.

## Finite-probe uncertainty

With $n$ independent binary outcomes and true success probability $p$, the plug-in variance has expectation $(1-1/n)p(1-p)$. At fixed depth this factor is common to the active set. Ranking and retaining the largest estimates introduces a separate selection bias. A uniform two-draw probe has score zero under both rules even when its true variance is large. The shrunken median stabilizes only the cost term. It does not correct this uncertainty or remove correlation between correctness and response length. Equal per-prompt loss weights also mean the rollout-weighted variety of the data differs from the prompt-weighted gradient actually optimized.

DUET and Knapsack RL already incorporate heterogeneous cost. The ablation examined here is the particular choice to divide the existing VIGOR ranking by an observed-prefix cost while preserving its four-round schedule. [DUET](https://arxiv.org/html/2605.08441#S3) · [Knapsack RL](https://proceedings.mlr.press/v306/li26v.html)

## When can cost change the first decision?

For binary rewards and two probes, empirical variance takes only two values: 0 for equal outcomes and 1/4 for unequal outcomes. Both rules always prefer a mixed prefix to a uniform prefix when costs are finite and positive. Write $K$ for the number of mixed prefixes among eight prompts. If $K\le4$, both rules keep every mixed prefix and fill any remaining positions with uniform prefixes in the same slot order. They must select identical sets. If $K>4$, the original tie rule uses slot order within the mixed set and CA-VIGOR favors lower estimated cost within that set. The two selections may still coincide.

For fixed per-prompt success probabilities $p_i$ and independent draws, the mixture indicator has probability $2p_i(1-p_i)\le1/2$. If draws across slots are also independent conditional on the prompt batch, the count is stochastically dominated by a binomial with parameters 8 and 1/2. Thus the probability that the cost rule can change membership in the first round is at most $(56+28+8+1)/256=93/256$, even before allowing for ties in length. This finite-batch observation belongs to the course project. It is separate from VIGOR's gradient and Pareto results. Later rounds can have several positive variance levels and need a different calculation.
