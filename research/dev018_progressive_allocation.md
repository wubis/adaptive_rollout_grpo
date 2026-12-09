# DEV-018: progressive allocation and selective third probes

Registered on 2026-12-09 before model execution. The [frozen settings](dev018_protocol.json)
and [fresh manifest](dev018_manifest.json) define this development study. No outcomes
have been inspected. DEV-017's fifteen completed learning runs did not establish an
adaptive improvement; its mixed-priority arm was not the full progressive schedule.

## Question and scope

Does collecting one additional response for initially uniform two-response groups
before pruning improve learning at the same generated and optimized token budget?
The comparator implements the allocation semantics of [VIGOR Algorithm 1](https://arxiv.org/html/2607.22002v1).
That paper already discusses missed informative groups in Appendix E.2; this study
does not claim to discover that problem or reproduce the paper's entire trainer.
The learner is the unchanged, qualified DEV-016 one-action product-tens task.
An improvement here would support further investigation, not establish an Algebra
reasoning improvement or superiority to historical models.

## Frozen comparison

Each update uses the same eight prompts and exactly 64 new one-token responses.
Every acquired prefix, including those of pruned prompts, enters the unchanged
prompt-balanced GRPO objective. One frozen behavior-policy forward supplies every
round; the optimizer runs only after collection is complete.

- **Fixed8:** two initial responses per prompt, followed by six more for each.
- **VIGOR:** draw two for eight prompts; retain the highest-variance half and add
  four, retain half and add eight, retain half and add sixteen. Final sorted group
  counts are 2,2,2,2,6,6,14,30.
- **Selective third:** after the initial two, draw one extra for every uniform
  group. If there are `z` such groups, use the same halving schedule, adding four,
  eight and finally `16-z`. Total draws remain 64 for every `z=0..8`.

Decisions use only already observed binary training rewards. Rank exact rational
population variance, breaking ties by common slot index. The modified first cut
uses unequal prefixes: a mixed two-response group has variance 1/4, a mixed
three-response group 2/9. This and the reduced final expansion make the treatment
a composite modification; the experiment cannot isolate one causal mechanism.

The three arms share an identical count-two sampling call and seed coordinates
at the first update. Later samples need not match because learned policies differ.
Independent model/optimizer initialization, prompt order, task, precision, sampler,
loss and learning rate remain matched within each seed. Nothing is fitted on
held-out responses. Only the allocator changes.

## Data, replication and costs

Use six paired seeds **401,419,443,461,487,503**, with cyclic arm order. The fresh
384 training, 96 held-out development and 16 functional-preflight questions exclude
all **2,130** previously assigned unordered operand pairs, including every DEV-017
role. Reserved Algebra final data remain unused. Run 48 updates per trajectory,
exactly **3,072 generated and optimized training tokens**. Evaluate at training
tokens 0,768,1536,3072 with greedy and eight sampled one-token answers per question.

Eighteen trajectories cost 55,296 training plus 62,208 evaluation tokens. A separate
one-update selective-third preflight, seed389, costs 352 tokens. Expected total is
**117,856 generated tokens**, with a hard ceiling of **120,000**. The common envelope
is one T4, two hours, at most three existing compute units, rate at most 1.5 units
per hour and no purchase. The supervisor reserves time for preservation and release.
Report actual training, optimized and evaluation tokens; physical and logical
input tokens; generation/update time; peak memory; and account consumption separately.

## Endpoints and decisions

Primary: held-out mean exact one-action success probability at 3,072 training tokens,
**selective-third minus VIGOR**. A favorable gate requires all six valid paired seeds,
mean gain at least **3 percentage points**, lower two-sided 95% paired-seed t bound
above zero, and exhaustive two-sided sign-flip p at most .05. Only if this primary
gate passes may selective-third minus Fixed8 be tested by the same rule. This
prospective fixed sequence controls family error when the local tests are valid.
VIGOR minus Fixed8 is descriptive. Report every registered arm and seed.

Sign-flip inference assumes symmetry/exchangeability of paired differences under
the null; it is not automatically exact for an arbitrary mean-null. Six seeds give
low power and a minimum two-sided p of .03125. A point gain of 3pp with a CI lower
bound above zero does not prove a population gain of at least 3pp. Also report a
10,000-replicate whole-question bootstrap, seed1801801, conditional on the trained
policies; this does not replace seed uncertainty. Greedy accuracy, sampled reward,
pass@4, reward contrast, allocation and policy-change metrics are secondary.

Token-matched efficacy is the principal comparison. Report paired training-time
ratios with uncertainty. A wall-time efficiency claim additionally requires a mean
selective-third/control ratio at most 1.05 and the applicable efficacy gate.

Stop on source/data/scorer mismatch, nonfinite values, OOM, behavior-logprob error
above .01, dirty checkpoints, unresolved spend, exhausted prompts, or a resource
ceiling. No outcome-based stopping, seed replacement, sample extension or lowered
gate is allowed. A missing registered trajectory makes the comparison inconclusive.
Infrastructure failure is not a method failure. Preserve raw responses, live ledger
and the latest complete checkpoint; charge uncheckpointed or pending generation.
Any later technical retry requires a separately identified, prospectively bounded
execution and cannot silently replace a failed run.

## Verification and sharing

Before execution, verify CPU collector invariants, learner parity and identical
first-two token IDs, then hash the explicit execution allowlist. Confirm new modules
are present in the ZIP. The functional preflight may verify memory and parameter
changes, but cannot select an allocator or tune a threshold. Afterward, verify archive
and checkpoint hashes, reconcile every raw reward through independent decimal-string
arithmetic, and recompute costs and all registered gates before interpreting efficacy.

Keep raw tokens, logs, checkpoints and result archives under ignored `artifacts/`.
Publish only reviewed source, tests, settings, deterministic manifest and concise
aggregate research records. No new scorer, long-form method or default allocator is
promoted by this study. Results and the next decision belong in a separate record
after execution; this prospective design remains frozen.
