"""Bounded batch-first allocation screen on a fixed-policy calibration cache.

No GPU generation, model updates, held-out project split or parameter sweep.
Indices 0..11 may be allocated; 12..15 are hidden diagnostic prediction targets.
This changes the legacy first-mix environment; it is not a drop-in replay arm.
"""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from analyze_replay_strategies import prompt_folds
from replay_strategies import load_rows
from methods.batch_uncertainty import ARMS, CHUNK, ObservedGroup, select
from replay_feasibility import load_plan

VERSION = 'batch-uncertainty-v1'
MAX_ALLOCATED = 12
TARGET_START = 12


def fit_costs(training, cap):
    """Pool all training groups by next chunk index, including mixed groups."""
    if not training:
        raise ValueError('Empty cost-fit split')
    result = {}
    for start in (4, 8):
        chunks = [values[start:start + CHUNK] for values in training.values()]
        if any(len(c) != CHUNK for c in chunks):
            raise ValueError('Incomplete training chunk')
        total = sum(tokens for chunk in chunks for tokens, _ in chunk)
        if not CHUNK * len(chunks) <= total <= cap * CHUNK * len(chunks):
            raise ValueError('Invalid training token counts')
        result[str(start)] = dict(tokens=total, observations=len(chunks), mean_tokens=total / len(chunks))
    return result


def simulate_batch(order, reveal, costs, *, cap, budget, arm, seed=53):
    """Only reveal selected chunks, after a worst-case reservation is recorded.

    All initial probes must fit under worst-case costs before any cache access.
    One optional chunk is dispatched at a time. There is no legacy 6,144-token
    window or fresh-prompt offer after the probe phase in this environment.
    """
    if (arm not in ARMS or not order or len(set(order)) != len(order)
            or type(cap) is not int or cap <= 0 or type(budget) is not int):
        raise ValueError('Invalid batch settings')
    reserve = CHUNK * cap
    if budget < len(order) * reserve:
        raise ValueError('Entire initial probe must fit under worst-case reservation')
    rng = Random(seed)
    observed, actions, snapshots = {}, [], []
    total = 0

    def dispatch(pid, position, start, phase, different=False):
        nonlocal total
        if total + reserve > budget:
            raise ValueError('Reservation would exceed budget')
        before = total
        chunk = tuple(reveal(pid, start))
        if len(chunk) != CHUNK or any(
            type(t) is not int or not 1 <= t <= cap or type(r) is not int or r not in (0, 1)
            for t, r in chunk
        ):
            raise ValueError('Invalid revealed chunk')
        previous = observed.get(pid)
        if (previous.count if previous else 0) != start:
            raise ValueError('Revealed prefix is not contiguous')
        tokens, successes = sum(t for t, _ in chunk), sum(r for _, r in chunk)
        observed[pid] = ObservedGroup(pid, position, start + CHUNK,
            (previous.successes if previous else 0) + successes,
            (previous.tokens if previous else 0) + tokens)
        total += tokens
        actions.append(dict(prompt_id=pid, start=start, phase=phase, tokens=tokens,
            rewards=[r for _, r in chunk], tokens_before=before, reserved_tokens=reserve,
            tokens_after=total, differs_from_round_robin_same_state=different,
            selected_group_already_mixed=(0 < previous.successes < previous.count) if previous else False,
            expected_variance_reduction=float(previous.expected_reduction) if previous else None))

    def snapshot():
        states = [observed[pid] for pid in order]
        snapshots.append(dict(generated_tokens=total,
            mean_posterior_variance=float(sum((g.variance for g in states), Fraction()) / len(states)),
            groups=[asdict(g) | {'posterior_mean': float(g.mean)} for g in states]))

    for position, pid in enumerate(order):
        dispatch(pid, position, 0, 'probe')
    snapshot()
    limit = 8 if arm == 'fixed8_reference' else MAX_ALLOCATED
    while True:
        eligible = [observed[pid] for pid in order if observed[pid].count < limit]
        if not eligible or total + reserve > budget:
            break
        chosen = select(eligible, costs, arm, rng)
        reference = min(eligible, key=lambda g: (g.count, g.position))
        dispatch(chosen.prompt_id, chosen.position, chosen.count, 'extra', chosen != reference)
        snapshot()
    return dict(arm=arm, budget=budget, generated_tokens=total, unused_tokens=budget-total,
        stop_reason='group_cap' if not eligible else 'reservation',
        group_cap=limit, actions=actions, snapshots=snapshots,
        groups=snapshots[-1]['groups'])


def annotate(run, cache, rows):
    """Post-run diagnostics only. Hidden target rewards never enter selection."""
    for snapshot in run['snapshots']:
        errors = []
        for group in snapshot['groups']:
            targets = cache[group['prompt_id']][TARGET_START:TARGET_START + CHUNK]
            if len(targets) != CHUNK:
                raise ValueError('Need four held-aside diagnostic answers per prompt')
            errors.append(mean((group['posterior_mean'] - r) ** 2 for _, r in targets))
        snapshot['hidden_target_brier'] = mean(errors)
    contrasts = Counter(mixed=0, parseable_negative=0, unparseable_only_negative=0)
    for group in run['groups']:
        prefix = rows[group['prompt_id']][:group['count']]
        if 0 < group['successes'] < group['count']:
            contrasts['mixed'] += 1
            negatives = [r for r in prefix if r['reward'] == 0]
            contrasts['parseable_negative'] += any(r['verifier_status'] == 'incorrect' for r in negatives)
            contrasts['unparseable_only_negative'] += all(r['verifier_status'] == 'unparseable' for r in negatives)
    run['contrast_sources'] = dict(contrasts)
    run['group_sizes'] = dict(Counter(str(g['count']) for g in run['groups']))
    run['hidden_target_brier'] = run['snapshots'][-1]['hidden_target_brier']
    run['mean_posterior_variance'] = run['snapshots'][-1]['mean_posterior_variance']


def screen(cache, rows, *, cap=384, folds=5, fold_seed=307, seeds=(53, 59, 61, 67, 71)):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be distinct and nonempty')
    comparisons, reports = [], []
    for number, ids in enumerate(prompt_folds(cache, folds, fold_seed)):
        test_ids = set(ids)
        training = {pid: cache[pid] for pid in sorted(cache) if pid not in test_ids}
        costs = fit_costs(training, cap)
        budget = len(ids) * 8 * cap  # Declared before reading evaluation outcomes/costs.
        trials = []
        for seed in seeds:
            order = sorted(ids)
            Random(seed).shuffle(order)
            def reveal(pid, start):
                if start >= TARGET_START:
                    raise AssertionError('Diagnostic target leaked into allocation')
                return cache[pid][start:start+CHUNK]
            runs = {arm: simulate_batch(order, reveal, costs, cap=cap, budget=budget, arm=arm, seed=seed)
                    for arm in ARMS}
            for run in runs.values():
                annotate(run, cache, rows)
            for arm, run in runs.items():
                checkpoints = []
                # Fixed ex-ante token thresholds; use only completed states.
                for numerator in (2, 3, 4):
                    threshold = budget * numerator // 4
                    candidates = [s for s in run['snapshots'] if s['generated_tokens'] <= threshold]
                    state = candidates[-1] if candidates else None
                    checkpoints.append(dict(token_threshold=threshold,
                        actual_tokens=state['generated_tokens'] if state else None,
                        hidden_target_brier=state['hidden_target_brier'] if state else None))
                baseline = runs['round_robin']
                comparisons.append(dict(fold=number, order_seed=seed, arm=arm, budget=budget,
                    generated_tokens=run['generated_tokens'], unused_tokens=run['unused_tokens'],
                    stop_reason=run['stop_reason'], hidden_target_brier=run['hidden_target_brier'],
                    mean_posterior_variance=run['mean_posterior_variance'],
                    brier_gain_vs_round_robin=baseline['hidden_target_brier']-run['hidden_target_brier'],
                    token_gap_vs_round_robin=run['generated_tokens']-baseline['generated_tokens'],
                    comparable_to_round_robin=(abs(run['generated_tokens']-baseline['generated_tokens']) <= CHUNK*cap//2
                        and max(run['unused_tokens'],baseline['unused_tokens']) < CHUNK*cap),
                    extra_actions=sum(a['phase']=='extra' for a in run['actions']),
                    same_state_changes=sum(a['differs_from_round_robin_same_state'] for a in run['actions']),
                    extras_to_mixed=sum(a['selected_group_already_mixed'] for a in run['actions']),
                    trajectory_differs_from_round_robin=(
                        [(a['prompt_id'],a['start']) for a in run['actions']] !=
                        [(a['prompt_id'],a['start']) for a in baseline['actions']]),
                    group_sizes=run['group_sizes'], contrasts=run['contrast_sources'],
                    checkpoints=checkpoints))
            trials.append(dict(seed=seed, runs=runs))
        reports.append(dict(fold=number, train_ids=list(training), evaluation_ids=sorted(ids),
            pooled_chunk_costs=costs, budget=budget, trials=trials))
    summary = []
    for arm in ARMS:
        values = [r for r in comparisons if r['arm']==arm]
        summary.append(dict(arm=arm, fold_order_rows=len(values),
            generated_tokens=sum(r['generated_tokens'] for r in values),
            mean_hidden_target_brier=mean(r['hidden_target_brier'] for r in values),
            mean_posterior_variance=mean(r['mean_posterior_variance'] for r in values),
            median_brier_gain_vs_round_robin=median(r['brier_gain_vs_round_robin'] for r in values),
            comparable_pairs=sum(r['comparable_to_round_robin'] for r in values),
            same_state_changes=sum(r['same_state_changes'] for r in values),
            extras_to_mixed=sum(r['extras_to_mixed'] for r in values),
            different_trajectories=sum(r['trajectory_differs_from_round_robin'] for r in values),
            positive_brier_pairs=sum(r['brier_gain_vs_round_robin']>1e-12 for r in values),
            negative_brier_pairs=sum(r['brier_gain_vs_round_robin']<-1e-12 for r in values),
            total_extra_actions=sum(r['extra_actions'] for r in values)))
    return dict(version=VERSION, scope='calibration_batch_allocation_screen_only',
        config=dict(prior=[1,1], chunk=CHUNK, max_allocated=MAX_ALLOCATED,
            diagnostic_indices=list(range(12,16)), budget_rule='evaluation_prompt_count * 8 * max_new_tokens',
            cap=cap, folds=folds, fold_seed=fold_seed, order_seeds=list(seeds),
            extra_dispatch_width=1, legacy_window_constraint=False),
        folds=reports, comparisons=comparisons, summary=summary, caveats=[
            'Prediction uncertainty and hidden-target Brier are not GRPO gradient variance or learning gains.',
            'Recorded verifier labels include known errors; corrected scenarios are sensitivities only.',
            'All selected prompts are probed; already-mixed groups remain eligible. This differs from legacy first-mix replay.',
            'Twelve answers can be allocated; the final four cached answers are hidden diagnostic targets, not a fresh project test split.',
            'Budgets, dispatch width and prompt-pool structure differ from legacy replay; do not compare its historical yields as matched arms.',
            'Fixed8_reference is cached generation of eight answers per prompt, not an online training run; inspect actual spend.',
            'Order-seed repeats reuse prompts and fits; rows are not independent replications.',
            'No efficacy gate, significance claim, new generation, optimizer step or held-out accuracy is reported.',
        ])


def checkpoint_summary(report):
    results=[]
    for index in range(3):
        for arm in ARMS:
            rows=[r['checkpoints'][index] for r in report['comparisons'] if r['arm']==arm]
            observed=[r for r in rows if r['actual_tokens'] is not None]
            results.append(dict(budget_fraction=(index+2)/4,arm=arm,rows=len(observed),
                mean_hidden_target_brier=mean(r['hidden_target_brier'] for r in observed) if observed else None,
                generated_tokens=sum(r['actual_tokens'] for r in observed)))
    return results


def write_report(report, output):
    serialized = json.dumps(report, indent=2, allow_nan=False) + '\n'
    output.mkdir(parents=True, exist_ok=False)
    (output/'report.json').write_text(serialized)
    fields = [k for k in report['comparisons'][0] if k not in ('group_sizes','contrasts','checkpoints')]
    with (output/'comparison.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(report['comparisons'])
    text = ['# Batch allocation development screen', '', '**Frozen-policy replay, not GRPO training.**', '',
        '| Arm | Tokens (repeated prompts) | Hidden-target Brier ↓ | Median Brier gain vs round-robin ↑ | Comparable pairs |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in report['summary']:
        text.append(f"| {r['arm']} | {r['generated_tokens']} | {r['mean_hidden_target_brier']:.6f} | "
            f"{r['median_brier_gain_vs_round_robin']:.6f} | {r['comparable_pairs']}/{r['fold_order_rows']} |")
    text += ['', 'Raw totals reuse each prompt across order seeds. Smaller Brier is a prediction diagnostic, not learning improvement.', '',
        '## All predeclared token checkpoints', '',
        '| Budget fraction | Arm | Actual tokens | Hidden-target Brier ↓ |', '| --- | --- | ---: | ---: |']
    for r in checkpoint_summary(report):
        brier=f"{r['mean_hidden_target_brier']:.6f}" if r['mean_hidden_target_brier'] is not None else 'N/A'
        text.append(f"| {r['budget_fraction']} | {r['arm']} | {r['generated_tokens']} | {brier} |")
    text.append('')
    text.extend('- '+c for c in report['caveats'])
    (output/'summary.md').write_text('\n'.join(text)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('calibration_study.json'))
    p.add_argument('--rollouts', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args=p.parse_args()
    if args.output_dir.exists():
        p.error('Choose a new output directory')
    plan=load_plan(args.plan)
    if not plan.get('calibration_only') or plan['held_out']:
        p.error('Only the calibration-only development manifest is allowed')
    cache,rows,coverage,digest=load_rows(args.rollouts,plan['calibration'],plan['max_new_tokens'])
    report=screen(cache,rows,cap=plan['max_new_tokens'])
    source_names=('batch_allocation_replay.py','methods/batch_uncertainty.py','analyze_replay_strategies.py',
                  'replay_strategies.py','replay_feasibility.py')
    root=Path(__file__).resolve().parent
    report.update(input_sha256=digest, answer_format_coverage=coverage,
        input_kind='response-cache-or-derived-metadata; see provenance note',
        plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in source_names})
    write_report(report,args.output_dir)
    print(args.output_dir/'summary.md')


if __name__=='__main__':
    main()
