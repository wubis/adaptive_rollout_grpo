"""Post-hoc attribution of recorded-label batch replay gaps; no fitting or generation.

Repeated orders share prompts. Contributions are descriptive, not causal effects,
independent replications, or estimates of actual GRPO training improvement.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def diagnose(root, label):
    folder = root / label
    report_path = folder / 'batch-reproduction/report.json'
    report = json.loads(report_path.read_text())
    raw = (folder / 'rollouts.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == report['input_sha256']
    answers = defaultdict(dict)
    for line in raw.splitlines():
        row = json.loads(line)
        answers[row['prompt_id']][row['completion_index']] = row
    values = defaultdict(list)
    examples = []
    for fold in report['folds']:
        for trial in fold['trials']:
            for checkpoint in (0.5, 0.75, 1.0):
                states = {}
                for arm in ('uncertainty', 'round_robin'):
                    run = trial['runs'][arm]
                    snapshots = [s for s in run['snapshots']
                                 if s['generated_tokens'] <= fold['budget'] * checkpoint]
                    assert snapshots
                    states[arm] = {g['prompt_id']: g for g in snapshots[-1]['groups']}
                gaps = []
                for pid in fold['evaluation_ids']:
                    targets = [answers[pid][i]['reward'] for i in range(12, 16)]
                    u, r = states['uncertainty'][pid], states['round_robin'][pid]
                    loss = lambda g: mean((g['posterior_mean'] - y) ** 2 for y in targets)
                    gap = loss(r) - loss(u)
                    gaps.append(gap)
                    values[(pid, checkpoint)].append(dict(gain=gap,
                        uncertainty_count=u['count'], round_robin_count=r['count']))
                    if checkpoint == 1 and trial['seed'] == 53 and pid in (
                            'math-algebra-train-164', 'math-algebra-train-198'):
                        examples.append(dict(cache=label, prompt_id=pid, fold=fold['fold'],
                            order_seed=trial['seed'], rewards=[answers[pid][i]['reward'] for i in range(16)],
                            uncertainty=u, round_robin=r, brier_gain=gap,
                            selected_chunks={arm: [dict(prompt_id=a['prompt_id'], start=a['start'])
                                for a in trial['runs'][arm]['actions'] if a['phase'] == 'extra']
                                for arm in ('uncertainty', 'round_robin')}))
                expected = []
                for arm in ('round_robin', 'uncertainty'):
                    run = trial['runs'][arm]
                    state = [s for s in run['snapshots']
                             if s['generated_tokens'] <= fold['budget'] * checkpoint][-1]
                    expected.append(state['hidden_target_brier'])
                assert abs(mean(gaps) - (expected[0] - expected[1])) < 1e-12
    rows = []
    for (pid, checkpoint), samples in sorted(values.items()):
        rows.append(dict(cache=label, prompt_id=pid, budget_fraction=checkpoint,
            mean_brier_gain=mean(x['gain'] for x in samples),
            mean_uncertainty_count=mean(x['uncertainty_count'] for x in samples),
            mean_round_robin_count=mean(x['round_robin_count'] for x in samples),
            diagnostic_correct=sum(answers[pid][i]['reward'] for i in range(12, 16)),
            repeated_orders=len(samples)))
    final = [r for r in rows if r['budget_fraction'] == 1]
    summaries = {r['arm']: r for r in report['summary']}
    expected = summaries['round_robin']['mean_hidden_target_brier'] - summaries['uncertainty']['mean_hidden_target_brier']
    assert abs(mean(r['mean_brier_gain'] for r in final) - expected) < 1e-12
    return report, rows, examples, dict(cache=label, final_brier_gain=expected,
        improved_prompts=sum(r['mean_brier_gain'] > 1e-12 for r in final),
        worsened_prompts=sum(r['mean_brier_gain'] < -1e-12 for r in final),
        tied_prompts=sum(abs(r['mean_brier_gain']) <= 1e-12 for r in final),
        same_state_changes=summaries['uncertainty']['same_state_changes'],
        total_extra_actions=summaries['uncertainty']['total_extra_actions'],
        largest_losses=sorted(final, key=lambda r:r['mean_brier_gain'])[:5],
        largest_gains=sorted(final, key=lambda r:r['mean_brier_gain'], reverse=True)[:5],
        input_sha256=report['input_sha256'],
        report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    all_rows, examples, summaries, reports = [], [], [], []
    for label in ('historical-a100', 'colab-l4'):
        report, rows, sample, summary = diagnose(args.root, label)
        reports.append(report); all_rows.extend(rows); examples.extend(sample); summaries.append(summary)
    assert reports[0]['config'] == reports[1]['config']
    assert reports[0]['source_sha256'] == reports[1]['source_sha256']
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'per-prompt.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(all_rows)
    record = dict(scope='post-hoc recorded-label development diagnosis', summaries=summaries,
        decision_examples=examples, source_sha256=reports[0]['source_sha256'],
        diagnosis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Same 60 prompts in both caches; no independent confirmation split.',
            'Only four hidden diagnostic rewards per prompt; labels include known scoring errors.',
            'Order repetitions are dependent; per-prompt contributions are descriptive.',
            'Shared budget ceilings do not imply exactly equal realized token spend.',
            'No causal attribution, new generation, optimizer update, or training-accuracy endpoint.'])
    (args.output / 'diagnosis.json').write_text(json.dumps(record, indent=2) + '\n')
    lines = ['# Batch replay cache diagnosis', '',
        'Post-hoc development analysis using recorded verifier rewards. Positive Brier gain favors uncertainty.', '',
        '| Cache | Final Brier gain | Improved prompts | Worsened prompts | Tied | Same-state allocation changes |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for s in summaries:
        lines.append(f"| {s['cache']} | {s['final_brier_gain']:+.6f} | {s['improved_prompts']} | {s['worsened_prompts']} | {s['tied_prompts']} | {s['same_state_changes']}/{s['total_extra_actions']} |")
    lines += ['', 'The allocator changes actions in both caches. The sign of its final prediction advantage reverses.',
        'This does not establish robust prediction benefit or improved GRPO learning.', '',
        'All prompt-level contributions at 50%, 75%, and 100% token ceilings are in per-prompt.csv.',
        'Selected seed-53 decision traces and input/source hashes are in diagnosis.json.', '',
        '## Limitations', '']
    lines.extend('- ' + x for x in record['limitations'])
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(args.output / 'summary.md')


if __name__ == '__main__':
    main()
