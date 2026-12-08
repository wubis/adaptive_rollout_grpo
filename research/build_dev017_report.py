"""Build a compact public report from reconciled DEV-017 learning archives."""
import argparse
import json
from pathlib import Path

from research.dev017_analysis import verify_archive
from research.plot_dev017 import verified_runs


LABELS = {'fixed8': 'Fixed-8', 'uniform': 'Uniform priority', 'mixed': 'Mixed priority',
          'random': 'Random depth', 'coba': 'CoBA adaptation'}


def build(analysis_path, execution, destination):
    analysis = json.loads(analysis_path.read_text())
    release = json.loads((execution / 'release.json').read_text())
    registration = json.loads((execution / 'registration.json').read_text())
    if (not analysis['raw_draws_independently_verified'] or not release['completed']
            or release['final']['active'] != 0 or analysis['completed_trajectories'] != 15):
        raise ValueError('Require fifteen verified trajectories and confirmed GPU release')
    if registration['proof'] != analysis['proof']:
        raise ValueError('Execution provenance differs from verified analysis')
    learning = list(verified_runs(execution / 'downloads', analysis).values())
    spec = json.loads(Path('research/dev017_protocol.json').read_text())
    preflight = verify_archive(execution / 'downloads/preflight-317-coba.zip', spec,
                               expected_proof=registration['proof'])
    runs = [*learning, preflight]
    generated = sum(r['ledger']['generated'] for r in runs)
    training = sum(r['ledger']['training'] for r in learning)
    evaluation = sum(r['ledger']['evaluation'] for r in learning)
    logical_input = sum(r['ledger']['logical_input'] for r in learning)
    shared_input = sum(r['ledger']['shared_input'] for r in learning)
    peak = max(r['peak_bytes'] for r in runs) / 2**30
    fixed = [r for r in learning if r['arm'] == 'fixed8']
    initial = sum(r['curve'][0]['expected'] for r in fixed) / len(fixed) * 100
    terminal = sum(r['curve'][-1]['expected'] for r in fixed) / len(fixed) * 100
    favorable_arms = [LABELS[a] for a, v in analysis['comparisons'].items() if v['exploratory_favorable']]
    verdict = ('No non-fixed arm met the registered exploratory improvement criterion.'
               if not favorable_arms else ', '.join(favorable_arms) + ' met the exploratory criterion.')
    lines = ['# DEV-017: matched-token allocation learning results', '',
        'This experiment completed **15 actual Qwen2.5-Math-1.5B LoRA training trajectories**',
        'on DEV-016’s qualified one-action multiplication tens-digit task. Every arm',
        'used the same learner and exactly **3,072 generated training tokens**.',
        'The endpoint is exact one-action success probability on 96 fresh held-out',
        'development prompts. It is not long-form Algebra reasoning accuracy.', '',
        f'Fixed-8 learned: its mean held-out success probability increased from **{initial:.2f}%**',
        f'to **{terminal:.2f}%**. **{verdict}** Uniform priority and random depth had small',
        'positive mean differences; mixed priority and the CoBA adaptation had lower',
        'terminal means in all three paired seeds. All four 95% paired seed intervals',
        'include zero, so this study does not establish a reliable allocation gain.', '',
        '## Primary comparisons', '',
        'All differences below are percentage points against Fixed-8 at the final',
        'registered token coordinate. Seed order is 331, 353, 379.', '',
        '| Arm | Paired seed differences, pp | Mean, pp | 95% paired seed t interval | 95% conditional question interval | Exact sign-flip p | Holm p | Registered exploratory margin met |',
        '| --- | --- | ---: | --- | --- | ---: | ---: | --- |']
    for arm, result in analysis['comparisons'].items():
        interval = result['seed_t_interval_pp']
        favorable = result['exploratory_favorable']
        question_interval = result['conditional_question_interval_pp']
        differences = ', '.join(f'{v:+.3f}' for v in result['paired_seed_differences_pp'])
        lines.append(f"| {LABELS[arm]} | {differences} | {result['mean_pp']:+.3f} | "
                     f"{interval[0]:+.3f} to {interval[1]:+.3f} | "
                     f"{question_interval[0]:+.3f} to {question_interval[1]:+.3f} | {result['sign_flip_p']:.3f} | "
                     f"{result['holm_adjusted_sign_flip_p']:.3f} | {'Yes' if favorable else 'No'} |")
    lines += ['', 'The prespecified practical margin is at least three points with a positive',
        'lower paired seed t bound. Three paired seeds permit a minimum two-sided',
        'sign-flip p-value of 0.25. This is an exploratory family of four comparisons;',
        'a favorable t-based descriptive rule does not overcome that limited',
        'randomization-test resolution or establish a confirmatory discovery.', '',
        f"Uniform priority averaged **{analysis['comparisons']['uniform']['mean_pp'] - analysis['comparisons']['random']['mean_pp']:+.3f} pp**",
        'above randomized depth. This descriptive specificity contrast does not',
        'establish a benefit from intelligent recipient selection. The conditional',
        'question intervals hold the three trained model pairs fixed; they do not',
        'replace seed uncertainty or support treating question-seed rows as independent.', '',
        '## Learning trajectories', '',
        '![Matched-token one-action learning curves](figures/dev017_learning.png)', '',
        '| Seed | Arm | Initial exact success, % | Terminal exact success, % | Terminal greedy, % | Training / evaluation tokens |',
        '| ---: | --- | ---: | ---: | ---: | --- |']
    for run in sorted(learning, key=lambda r: (r['seed'], list(LABELS).index(r['arm']))):
        lines.append(f"| {run['seed']} | {LABELS[run['arm']]} | {run['curve'][0]['expected']*100:.3f} | "
                     f"{run['curve'][-1]['expected']*100:.3f} | {run['curve'][-1]['greedy']*100:.3f} | "
                     f"{run['ledger']['training']:,} / {run['ledger']['evaluation']:,} |")
    lines += ['', '## Allocation diagnostics', '',
        'These pooled counts describe collection and group size, not learning efficacy.',
        'Each arm trains 1,152 prompt groups across its three seeds. Trigger counts',
        'use each trajectory’s own contemporaneous rewards; CoBA does not use the pair trigger.', '',
        '| Arm | Final groups at 4 / 8 / 12 responses | Other depths | Final mixed groups | Discordant probe pairs |',
        '| --- | --- | ---: | ---: | ---: |']
    for arm in LABELS:
        sizes = [n for r in learning if r['arm'] == arm for u in r['updates'] for n in u['counts']]
        mixed = sum(u['mixed'] for r in learning if r['arm'] == arm for u in r['updates'])
        triggered = 0
        for run in learning:
            if run['arm'] != arm:
                continue
            for update in run['updates']:
                uniform = [len(set(row)) == 1 for row in update['probe_rewards']]
                triggered += sum(uniform[i] != uniform[i + 1] for i in range(0, 8, 2))
        pattern = ' / '.join(str(sizes.count(n)) for n in (4, 8, 12))
        other_depths = sum(n not in (4, 8, 12) for n in sizes)
        lines.append(f"| {LABELS[arm]} | {pattern} | {other_depths} | {mixed} | "
                     f"{triggered if arm != 'coba' else 'not used'} |")
    lines += ['', '## Compute and verification', '',
        f'- Comparative learning generated **{training:,} training tokens**, all optimized,',
        f'  and **{evaluation:,} evaluation tokens**. Including the separately reported',
        f'  engineering preflight, total generation was **{generated:,} tokens**.',
        f'- Comparative generation input counters total **{logical_input:,} logical**',
        f'  and **{shared_input:,} physically shared prompt tokens**. These count',
        '  sampling/evaluation forwards; optimization forwards and backward compute',
        '  are outside these input counters and remain included in wall time.',
        f"- The owned T4 reservation lasted **{release['seconds']/60:.2f} minutes**; displayed",
        f"  account consumption was **{release['displayed_units_used']:.2f} existing compute units**.",
        f'- Peak measured PyTorch allocation was **{peak:.2f} GiB**. Release reconciliation',
        '  confirmed **zero active assignments**. No compute was purchased.',
        '- All fifteen trajectories and the preflight were checked against frozen',
        '  source/protocol/data identities, raw token IDs, independent decimal-product',
        '  rewards, decision timing, seeded allocation, exact role costs, checkpoint',
        '  file hashes and response-prefix hashes.',
        f"- **{sum(r['initial_parameters_changed'] for r in analysis['summaries'])}/15** trained adapters changed.",
        '- Stored exact probabilities are reconciled for finite values, question',
        '  aggregation and checkpoint identity. They were not independently recomputed',
        '  through a second model-forward implementation.', '',
        '## Scope and limitations', '',
        'The learner’s loss, optimizer, scorer, model loader and evaluation functions',
        'are shared with DEV-016. Outcome-dependent probe reuse and group size still',
        'change estimator expectations; equal prompt weights do not remove selection',
        'bias. Mixed priority is VIGOR-inspired. CoBA reproduces the official decision',
        'kernel with an explicitly changed current-probe rate estimator and bounds.',
        'The random arm matches the simple pair rules, not CoBA’s complete depth',
        'distribution. These are effects of complete allocation policies under the',
        'same learner, not proof of variance optimality or unmodified paper reproduction.', '',
        'The finite arithmetic population, single model/configuration, small token',
        'horizon and three seeds limit generalization. The experiment does not identify',
        'the cause of earlier flat Algebra learning curves. DEV-015’s scoped negative',
        'result remains unchanged, and reserved final Algebra data were not used.', '',
        'Sampling is unrestricted over the full vocabulary. One-action correctness',
        'therefore combines producing a valid digit and choosing the correct digit;',
        'it is not a chain-of-thought reasoning endpoint. The shared evaluator also',
        'retains digit mass and conditional digit accuracy in the private curves.', '',
        '## Provenance and reproduction', '',
        f"- Protocol SHA256: `{registration['proof']['protocol_sha256']}`.",
        f"- Source manifest digest: `{registration['proof']['source_digest']}`.",
        f"- Fresh data SHA256: `{registration['proof']['data_sha256']}`.", '',
        '[Frozen registration](dev017_training_registration.md) ·',
        '[Machine-readable protocol](dev017_protocol.json) ·',
        '[Aggregate results and uncertainty](dev017_allocation_results.json) ·',
        '[Allocation design](dev017_allocation_design.md) ·',
        '[Mathematical assumptions](dev017_mathematical_analysis.md)', '',
        'Raw responses, token IDs, models, optimizer checkpoints, transport records',
        'and immutable archives remain in ignored `artifacts/`. Public summaries',
        'contain aggregate learning outcomes and provenance rather than raw draws.', '']
    destination.write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', type=Path)
    parser.add_argument('execution', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.analysis, args.execution, args.output)
