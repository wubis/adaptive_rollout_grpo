"""Prompt-disjoint development evaluation using ONLY an existing calibration cache.

No GPU, collection, final held-out access, or hyperparameter search. Order repeats
are sensitivity checks. All outcomes are exploratory until fresh confirmation.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from replay_strategies import (
    ARMS, compare, feature, fit_strategies, load_rows, run_strategy,
)
from replay_feasibility import CHUNK, load_plan, state_key, transitions


def prompt_folds(cache, count=5, seed=307):
    if not 2 <= count <= len(cache):
        raise ValueError("Need 2 <= folds <= number of prompts")
    ids = sorted(cache)
    Random(seed).shuffle(ids)
    return [ids[i::count] for i in range(count)]


def scaled_plan(plan, fraction):
    reserve = CHUNK * plan['max_new_tokens']
    budget = max(2 * reserve, int(plan['run_tokens'] * fraction))
    return dict(plan, run_tokens=budget, window_tokens=min(plan['window_tokens'], budget))


def select_control(cache, rows, frozen, plan, seeds):
    yields = {str(cap): [] for cap in (4, 8, 12, 16)}
    for seed in seeds:
        order = sorted(cache)
        Random(seed).shuffle(order)
        for cap in yields:
            result = run_strategy(cache, rows, order, frozen, plan, int(cap))
            yields[cap].append(result['yield_per_1000_tokens'])
    # Insertion order resolves ties toward the smaller cutoff, without evaluation data.
    return max(yields, key=lambda cap: median(yields[cap])), yields


def prediction_rows(cache, rows, frozen, fold):
    result = []
    for pid, count, outcome, _, following in transitions(cache):
        if not count:
            continue
        estimate = frozen['estimates'].get(state_key(count, outcome))
        item = dict(prompt_id=pid, fold=fold, count=count, outcome=outcome,
                    actual_mix=int(any(reward != outcome for _, reward in following)),
                    supported=estimate is not None)
        if estimate is not None:
            key = state_key(count, outcome) + ':' + feature(rows[pid][:count])
            cell = frozen['feature_tables'].get(key, {})
            item.update(pooled_probability=estimate['mix_probability'],
                        candidate_probability=cell.get('mix_probability', estimate['mix_probability']),
                        feature_supported=cell.get('supported', False), feature_cell=key)
        result.append(item)
    return result


def prediction_summary(records):
    supported = [r for r in records if r['supported']]
    summary = dict(states=len(records), supported_states=len(supported),
                   supported_prompts=len({r['prompt_id'] for r in supported}),
                   feature_supported_states=sum(r['feature_supported'] for r in supported))
    for name, field in (('pooled', 'pooled_probability'), ('candidate', 'candidate_probability')):
        by_prompt = defaultdict(list)
        bins = defaultdict(list)
        for row in supported:
            q = row[field]
            by_prompt[row['prompt_id']].append((q - row['actual_mix']) ** 2)
            bins[min(4, int(q * 5))].append(row)
        summary[name + '_equal_prompt_brier'] = mean(mean(v) for v in by_prompt.values()) if by_prompt else None
        summary[name + '_reliability_bins'] = [dict(
            bin=i, states=len(values), prompts=len({r['prompt_id'] for r in values}),
            predicted=mean(r[field] for r in values), observed=mean(r['actual_mix'] for r in values),
        ) for i, values in sorted(bins.items())]
    return summary


def develop(cache, rows, plan, seeds=(53, 59, 61, 67, 71), folds=5, fold_seed=307):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Order seeds must be nonempty and distinct')
    manifests = prompt_folds(cache, folds, fold_seed)
    results, predictions, comparisons = [], [], []
    for number, test_ids in enumerate(manifests):
        test_set = set(test_ids)
        train = {pid: cache[pid] for pid in sorted(cache) if pid not in test_set}
        test = {pid: cache[pid] for pid in sorted(test_set)}
        train_rows = {pid: rows[pid] for pid in train}
        test_rows = {pid: rows[pid] for pid in test}
        train_plan = scaled_plan(plan, len(train) / len(cache))
        test_plan = scaled_plan(plan, len(test) / len(cache))
        frozen = fit_strategies(train, train_rows, max(6, plan['min_continuation_prompts']))
        control, control_scores = select_control(train, train_rows, frozen, train_plan, seeds)
        records = prediction_rows(test, test_rows, frozen, number)
        predictions.extend(records)
        paired = compare(test, test_rows, frozen, test_plan, seeds)
        for trial in paired['reports']:
            baseline = trial['runs']['pooled_cost']
            simple = trial['runs'][control]
            for arm, run in trial['runs'].items():
                # Predeclared inherited tolerances; no post-hoc budget adjustment per arm.
                def comparable(other):
                    return (max(run['unused_tokens'], other['unused_tokens']) <= plan['gates']['max_unused_tokens']
                            and abs(run['generated_tokens'] - other['generated_tokens']) <= plan['gates']['max_arm_token_gap'])
                decisions = run.get('selection_diagnostics', [])
                comparisons.append(dict(
                    fold=number, order_seed=trial['seed'], arm=arm, selected_control=control,
                    budget=test_plan['run_tokens'], generated_tokens=run['generated_tokens'],
                    unused_tokens=run['unused_tokens'], stop_reason=run['stop_reason'],
                    mixed_groups=run['mixed_groups'], yield_per_1000_tokens=run['yield_per_1000_tokens'],
                    parseable_contrast=run['contrast_sources']['parseable_contrast'],
                    unparseable_only_negative=run['contrast_sources']['unparseable_only_negative'],
                    truncated_negative_groups=run['contrast_sources']['truncated_negative_groups'],
                    gain_over_pooled=run['yield_gain_over_pooled'],
                    gain_over_selected_control=run['yield_per_1000_tokens'] - simple['yield_per_1000_tokens'],
                    comparable_to_pooled=comparable(baseline), comparable_to_control=comparable(simple),
                    same_state_changed_rounds=sum(r['changed'] for r in decisions) if decisions else None,
                    same_state_type_switches=sum(r['changed_action_type'] for r in decisions) if decisions else None,
                    coavailable_rounds=sum(r['both_action_types'] for r in decisions) if decisions else None,
                ))
        results.append(dict(fold=number, train_ids=list(train), evaluation_ids=list(test),
                            train_run_tokens=train_plan['run_tokens'], evaluation_run_tokens=test_plan['run_tokens'],
                            selected_control=control, control_train_yields=control_scores,
                            fit=frozen, prediction_summary=prediction_summary(records), paired=paired))
    summary = []
    for arm in map(str, ARMS):
        values = [r for r in comparisons if r['arm'] == arm]
        tokens = sum(r['generated_tokens'] for r in values)
        groups = sum(r['mixed_groups'] for r in values)
        summary.append(dict(
            arm=arm, fold_order_comparisons=len(values), generated_tokens=tokens, mixed_groups=groups,
            aggregate_yield_per_1000_tokens=1000 * groups / tokens if tokens else 0,
            median_paired_gain_over_pooled=median(r['gain_over_pooled'] for r in values),
            comparable_pairs=sum(r['comparable_to_pooled'] and r['comparable_to_control'] for r in values),
            note='Descriptive totals reuse each evaluation prompt across order seeds.',
        ))
    return dict(scope='cross_fitted_calibration_development_only', version='development-v1',
                fold_seed=fold_seed, order_seeds=list(seeds), folds=results,
                prediction_rows=predictions, prediction_summary=prediction_summary(predictions),
                comparisons=comparisons, summary=summary,
                caveats=[
                    'Calibration prompts informed the project hypotheses; cross-fitting is exploratory, not a fresh final test.',
                    'All chunks from a prompt stay in one fold; each fit and simple-control selection excludes that fold.',
                    'Per-fold budgets scale with prompt count, floored at two worst-case actions; inspect stream exhaustion.',
                    'Order repetitions and fold fits overlap; do not treat fold-order rows as independent replications.',
                    'Parseable contrast is verifier metadata, not independently adjudicated correctness.',
                    'No automatic winner, significance claim, online accuracy or compute speedup is reported.',
                ])


def write_report(report, directory):
    # Validate serializability before creating any output. Create-only prevents overwrites.
    serialized = json.dumps(report, indent=2, allow_nan=False) + '\n'
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'report.json').write_text(serialized)
    with (directory / 'comparison.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(report['comparisons'][0]))
        writer.writeheader()
        writer.writerows(report['comparisons'])
    lines = ['# Replay strategy development report', '', '**Exploratory calibration development only.**', '',
             'Input cache SHA-256: `' + report.get('cache_sha256', 'synthetic') + '`', '',
             '| Arm | Aggregate groups/1,000 tokens | Median fold/order gain vs pooled | Comparable pairs |',
             '| --- | ---: | ---: | ---: |']
    for row in report['summary']:
        lines.append(f"| {row['arm']} | {row['aggregate_yield_per_1000_tokens']:.4f} | "
                     f"{row['median_paired_gain_over_pooled']:.4f} | {row['comparable_pairs']}/{row['fold_order_comparisons']} |")
    lines += ['', 'Aggregate totals repeat prompts across orders; fold/order rows are not independent experiments.',
              'Budget comparability is descriptive and is not a passed efficacy gate.', '',
              '## Out-of-fold probability prediction', '',
              'Brier score is mean squared probability error (lower is better), averaged equally by prompt.', '']
    ps = report['prediction_summary']
    lines += [f"- Supported prompts: {ps['supported_prompts']}",
              f"- Feature-supported states: {ps['feature_supported_states']}/{ps['supported_states']}",
              f"- Pooled Brier: {ps['pooled_equal_prompt_brier']}",
              f"- Prefix-probability Brier: {ps['candidate_equal_prompt_brier']}", '', '## Limits', '']
    lines.extend('- ' + value for value in report['caveats'])
    (directory / 'summary.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('calibration_study.json'))
    parser.add_argument('--rollouts', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Output directory exists; choose a new path')
    plan = load_plan(args.plan)
    if not plan.get('calibration_only') or plan['held_out']:
        parser.error('Development requires the calibration-only plan; reserved held-out data must not be loaded')
    cache, rows, coverage, digest = load_rows(args.rollouts, plan['calibration'], plan['max_new_tokens'])
    report = develop(cache, rows, plan)
    report.update(plan=plan, cache_sha256=digest, answer_format_coverage=coverage,
                  plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                  source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ('analyze_replay_strategies.py', 'replay_strategies.py', 'replay_feasibility.py')})
    write_report(report, args.output_dir)
    print(args.output_dir / 'summary.md')


if __name__ == '__main__':
    main()
