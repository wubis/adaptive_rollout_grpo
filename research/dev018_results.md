# DEV-018: progressive allocation results

**No qualifying improvement; no method promotion.** All 18 registered trajectories
and the functional preflight completed on one T4. The candidate's mean gain over
VIGOR was below the frozen 3pp margin, its paired-seed interval included zero, and
its sign-flip test failed. This is a completed gate-negative development study,
with limited seed-level efficacy evidence; it does not prove no benefit or general
method failure. [Frozen design](dev018_progressive_allocation.md) ·
[Settings](dev018_protocol.json) · [Aggregate results](dev018_results.json).

## Registered endpoints

The six seed means of exact one-action success probability at 3,072 generated and
optimized training tokens were **Fixed8 38.42%**,
**VIGOR 27.30%**, and
**selective-third 29.65%**.
All arms started at 13.72%. These are probabilities on the
product-tens diagnostic, not long-form Algebra accuracy or a ranking of historical
models. Greedy terminal means were respectively
41.84%, 34.55% and
35.07%.

- **Primary, selective-third minus VIGOR:** +2.353pp;
  paired-seed 95% t interval [-1.209, +5.915]pp;
  two-sided sign-flip p=0.18750. Four of six seed differences
  were positive. The registered favorable gate fails all three numerical conditions.
- **Secondary, selective-third minus Fixed8:** -8.763pp;
  interval [-19.898, +2.372]pp;
  descriptive p=0.12500. The hierarchical test is ineligible
  because the primary failed; no secondary success claim is permitted.
- **Descriptive, VIGOR minus Fixed8:** -11.117pp;
  interval [-23.723, +1.490]pp;
  descriptive p=0.09375. Fixed8 has the highest observed
  endpoint; six seeds do not establish its population dominance.

In seed order 401,419,443,461,487,503, primary differences were
`+6.554, -1.817, -0.449, +5.345, +0.550, +3.937` pp.
The whole-question bootstrap conditional on these trained policies gives a
primary interval [+1.162, +3.617]pp.
It cannot override the failed training-seed gate. Sign-flip inference retains its
registered null-symmetry assumption. The seed interval includes both zero and the
3pp target, so neither equivalence nor exclusion of a meaningful benefit follows.

## Actual costs and verification

Each trajectory generated and optimized exactly **3,072 training tokens**, with
3,456 evaluation tokens. The comparative totals were **55,296 training/optimized**
and **62,208 evaluation tokens**. Preflight added 64 training and 288 evaluation
tokens. Actual total was **117,856 generated tokens**, below 120,000; no trajectory
or seed was replaced. Physical/logical input ledgers were identical across arms:
170,496 / 1,449,216 tokens per arm across six seeds. These are recorded counters,
not independent retokenizations.

The T4 reservation lasted **1593.48 seconds (26.56 minutes)**,
using **0.55 displayed existing compute units**.
Peak PyTorch allocation was **5.914 GiB**. No purchase occurred;
final account checks confirmed **zero active assignments**. The candidate's mean
paired generation-plus-update time ratio was 1.016 against VIGOR
(95% seed interval [0.999, 1.034]) and
1.011 against Fixed8
([0.965, 1.057]). There is no efficacy or wall-time
improvement claim. Reservation time also includes setup, loading, checkpoints and
archive transport.

All **19 immutable ZIPs and 74 archived milestone checkpoints** passed raw-event,
independent decimal-reward, allocation-plan, source/protocol/data, response-prefix,
weight and checkpoint-hash verification. A second read-only implementation agreed
on all paired statistics and independently checked every raw training reward.
All 25 runtime files and 11 frozen host files stayed unchanged. The new collector
was present in the execution package. Every acquired group was retained in the
unchanged shared learner; all adapters changed.

Actual runtime was Torch **2.14.1+cu130**, CUDA **13.0**,
Transformers 4.57.6, PEFT 0.17.1 and Math-Verify 0.9.0. All arms shared that runtime.
Torch/CUDA are recorded runtime versions, not a promise of bitwise reproduction
under a future default Colab image. The shared learner code is unchanged; this
fresh-data comparison does not isolate cross-study software effects. Saved
probabilities/logps and checkpoint identity were checked, without fresh independent
model forwards. Independent original-task scorer adjudication remains separate.

The complete local suite passed 378 tests, including preserved unpublished
historical tests. A source export containing only existing tracked files and this
publication's explicit additions passed all 57 related tests. Raw tokens,
checkpoints, logs, private narrative notes and detailed archives remain ignored.
[Reproduction commands](workflow.md#dev-018-progressive-allocation-comparison).

## Interpretation and next decision

Keep Fixed8 as the reference and close DEV-018 without additional seeds or altered
thresholds. The selective third probe did not supply the registered improvement.
Post-hoc mixed-group totals were Fixed8 1,422, VIGOR 797 and selective-third 914
out of 2,304 prompt-groups per arm. Those totals describe different learned-policy
trajectories and do not identify the cause of the endpoint differences.

The next bounded step is a separately labeled CPU mechanism audit of the saved
training records: contrast availability, initially uniform recovery and allocation
concentration. Its observations may motivate a new preregistered hypothesis;
they cannot change DEV-018's decision. A long-form improvement claim still needs
a qualified responsive learner, independent original-task scoring and a fresh
matched-budget learning comparison. Reserved final Algebra data were unused.
