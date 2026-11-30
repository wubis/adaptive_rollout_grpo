"""DEV-003: fixed-protocol status-aware acquisition on two development caches.

No scorer changes, model calls, reserved questions or hyperparameter search.
Review labels are used only to annotate an already completed trajectory.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from random import Random
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyze_replay_strategies import prompt_folds, scaled_plan
from methods.status_contrast import ARMS, PRIOR, CategoryCounts, choose
from replay_feasibility import CHUNK, dispatch, fit_estimates, load_plan, simulate
from replay_strategies import load_rows, signature


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(order, cache, rows, estimates, plan, arm):
    visible, decisions = {}, []

    def reveal(pid, start):
        position = positions[pid]
        before = visible.get(position, CategoryCounts())
        if before.count != start:
            raise AssertionError('Noncontiguous metadata reveal')
        chunk = cache[pid][start:start + CHUNK]
        metadata = rows[pid][start:start + CHUNK]
        if len(metadata) != CHUNK or any(
                row['reward'] != reward or row['generated_tokens'] != tokens
                or (row['verifier_status'] == 'correct') != bool(reward)
                for row, (tokens, reward) in zip(metadata, chunk)):
            raise ValueError('Metadata/cache mismatch')
        visible[position] = before.add(row['verifier_status'] for row in metadata)
        return chunk

    def selector(actions, slots):
        chosen = choose(actions, visible, estimates, arm, slots)
        reference = dispatch(actions, estimates, 'pooled_cost', slots)
        selected = [(order[a.position], a.count) for a in chosen]
        baseline = [(order[a.position], a.count) for a in reference]
        decisions.append(dict(selected=selected, pooled_same_state=baseline,
                              changed=set(selected) != set(baseline)))
        return chosen

    positions = {pid: i for i, pid in enumerate(order)}
    result = simulate(order, reveal, estimates, plan,
                      arm if type(arm) is int else 'pooled_cost', selector=selector)
    result.update(arm=str(arm), decisions=decisions)
    return result


def validate_review(path, rows, cache_hash):
    review = json.loads(path.read_text())
    if review['cache_sha256'] != cache_hash:
        raise ValueError('Review is for a different cache')
    found = set()
    for item in review['rows']:
        key = (item['prompt_id'], item['completion_index'])
        if key in found or item['reviewed_reward'] not in (None, 0, 1):
            raise ValueError('Duplicate or invalid review entry')
        found.add(key)
        row = rows[key[0]][key[1]]
        if (row['reward'] != item['recorded_reward']
                or hashlib.sha256(row['completion'].encode()).hexdigest() != item['completion_sha256']):
            raise ValueError('Review answer/reward hash mismatch')
    return { (r['prompt_id'], r['completion_index']): r for r in review['rows'] }


def metrics(trajectory, rows, review=None, scenario='recorded'):
    counts = Counter(raw_mixed=0, parsed_contrast=0, unparseable_only=0,
                     erased_mixed=0, fully_reviewed_retained=0,
                     retained_with_review=0, all_fail_probed=0, all_fail_retained=0)
    for group in trajectory['groups']:
        pid, n = group['prompt_id'], group['rollouts']
        prefix = rows[pid][:n]
        all_fail = all(r['reward'] == 0 for r in prefix[:CHUNK])
        counts['all_fail_probed'] += all_fail
        if group['reason'] != 'mixed':
            continue
        counts['all_fail_retained'] += all_fail
        current = []
        covered = 0
        for index, row in enumerate(prefix):
            item = (review or {}).get((pid, index))
            covered += item is not None
            reward, status = row['reward'], row['verifier_status']
            if item is not None and scenario != 'recorded':
                value = item['reviewed_reward']
                if value is None and scenario == 'unresolved_assumed_correct':
                    value = 1
                if value is not None and value != reward:
                    reward, status = value, 'correct' if value else 'incorrect'
            current.append((reward, status))
        counts['retained_with_review'] += covered > 0
        counts['fully_reviewed_retained'] += covered == n
        mixed = len({reward for reward, _ in current}) == 2
        counts['raw_mixed'] += mixed
        counts['erased_mixed'] += not mixed
        if mixed:
            parsed = any(status == 'incorrect' for reward, status in current if reward == 0)
            counts['parsed_contrast'] += parsed
            counts['unparseable_only'] += not parsed
    tokens = trajectory['generated_tokens']
    return dict(counts, generated_tokens=tokens,
                unused_tokens=trajectory['unused_tokens'], stop_reason=trajectory['stop_reason'],
                parsed_yield=1000 * counts['parsed_contrast'] / tokens if tokens else 0,
                raw_yield=1000 * counts['raw_mixed'] / tokens if tokens else 0)


def comparable(a, b, protocol):
    return (max(a['unused_tokens'], b['unused_tokens']) <= protocol['max_unused_tokens']
            and abs(a['generated_tokens'] - b['generated_tokens']) <= protocol['max_arm_token_gap'])


def aggregate(values):
    tokens = sum(v['generated_tokens'] for v in values)
    parsed = sum(v['parsed_contrast'] for v in values)
    raw = sum(v['raw_mixed'] for v in values)
    return dict(rows=len(values), generated_tokens=tokens, parsed_contrast=parsed, raw_mixed=raw,
                parsed_yield=1000 * parsed / tokens if tokens else 0,
                raw_yield=1000 * raw / tokens if tokens else 0,
                unused_tokens=sum(v['unused_tokens'] for v in values),
                erased_mixed=sum(v['erased_mixed'] for v in values),
                fully_reviewed_retained=sum(v['fully_reviewed_retained'] for v in values),
                retained_with_review=sum(v['retained_with_review'] for v in values),
                all_fail_probed=sum(v['all_fail_probed'] for v in values),
                all_fail_retained=sum(v['all_fail_retained'] for v in values),
                stream_exhausted=sum(v['stop_reason'] == 'stream_exhausted' for v in values))


def select_cutoff(training, rows, estimates, plan, seeds):
    candidates = {}
    for cutoff in (4, 8, 12, 16):
        values = []
        for seed in seeds:
            order = sorted(training)
            Random(seed).shuffle(order)
            values.append(metrics(run(order, training, rows, estimates, plan, cutoff), rows)['parsed_yield'])
        candidates[cutoff] = median(values)
    # Dictionary insertion order breaks ties toward the smaller cutoff.
    return max(candidates, key=candidates.get), candidates


def screen(cache, rows, plan, protocol, *, review=None, deadline=float('inf')):
    comparisons, traces, manifests = [], [], []
    for fold, ids in enumerate(prompt_folds(cache, protocol['folds'], protocol['fold_seed'])):
        test_ids = set(ids)
        training = {pid: cache[pid] for pid in sorted(cache) if pid not in test_ids}
        train_rows = {pid: rows[pid] for pid in training}
        test_cache = {pid: cache[pid] for pid in sorted(test_ids)}
        test_rows = {pid: rows[pid] for pid in test_cache}
        assert not set(training) & set(test_cache)
        estimates = fit_estimates(training, max(6, plan['min_continuation_prompts']))
        cutoff, cutoff_scores = select_cutoff(training, train_rows, estimates,
                                            scaled_plan(plan, len(training)/len(cache)),
                                            protocol['order_seeds'])
        manifests.append(dict(fold=fold, fitting_ids=list(training), evaluation_ids=sorted(ids),
                              estimates=estimates, selected_cutoff=cutoff,
                              fitting_cutoff_parsed_yield=cutoff_scores))
        scenarios = ('recorded', 'clear_corrections_only', 'unresolved_assumed_correct') if review else ('recorded',)
        for seed in protocol['order_seeds']:
            order = sorted(ids)
            Random(seed).shuffle(order)
            for fraction in protocol['checkpoint_fractions']:
                if time.monotonic() > deadline:
                    raise TimeoutError('Predeclared CPU wall-time ceiling exceeded')
                current_plan = scaled_plan(plan, len(ids)/len(cache)*fraction)
                runs = {str(arm): run(order, test_cache, test_rows, estimates, current_plan, arm) for arm in ARMS}
                for arm, result in runs.items():
                    values = {scenario: metrics(result, test_rows, review, scenario) for scenario in scenarios}
                    decisions = result['decisions']
                    changes = sorted({json.dumps((d['selected'], d['pooled_same_state']), sort_keys=True)
                                      for d in decisions if d['changed']})
                    comparisons.append(dict(fold=fold, seed=seed, fraction=fraction, arm=arm,
                        budget=current_plan['run_tokens'], selected_cutoff=cutoff,
                        comparable_to_pooled=comparable(result, runs['pooled_cost'], protocol),
                        comparable_to_selected=comparable(result, runs[str(cutoff)], protocol),
                        changed_signatures=changes, scenarios=values))
                    traces.append(dict(fold=fold, seed=seed, fraction=fraction, arm=arm, run=result))
                selected = next(v for v in comparisons[-len(ARMS):] if v['arm'] == str(cutoff))
                comparisons.append(dict(selected, arm='selected_cutoff'))
    summary = []
    for fraction in protocol['checkpoint_fractions']:
        for scenario in scenarios:
            for arm in [str(a) for a in ARMS] + ['selected_cutoff']:
                values = [v for v in comparisons if v['fraction'] == fraction and v['arm'] == arm]
                stats = aggregate([v['scenarios'][scenario] for v in values])
                stats.update(arm=arm, fraction=fraction, scenario=scenario,
                    comparable_to_pooled=sum(v['comparable_to_pooled'] for v in values),
                    comparable_to_selected=sum(v['comparable_to_selected'] for v in values),
                    changed_signatures=len(set(s for v in values for s in v['changed_signatures'])))
                summary.append(stats)
    return dict(manifests=manifests, comparisons=comparisons, summary=summary), traces


def gate(report, protocol):
    final = {(r['arm'], r['scenario']): r for r in report['summary'] if r['fraction'] == 1.0}
    candidate = final[('status_aware', 'recorded')]
    checks = dict(changed=candidate['changed_signatures'] >= protocol['min_changed_signatures'],
                  comparable_to_pooled=candidate['comparable_to_pooled'] >= protocol['min_comparable_pairs'],
                  comparable_to_selected=candidate['comparable_to_selected'] >= protocol['min_comparable_pairs'])
    for arm in ['pooled_cost', 'selected_cutoff']:
        baseline = final[(arm, 'recorded')]
        checks['margin_vs_' + arm] = (baseline['parsed_yield'] > 0
            and candidate['parsed_yield'] >= baseline['parsed_yield'] * (1 + protocol['min_relative_gain']))
        for scenario in {s for _, s in final}:
            checks['positive_' + arm + '_' + scenario] = (
                final[('status_aware', scenario)]['parsed_yield'] > final[(arm, scenario)]['parsed_yield'])
    checks['raw_yield_preserved'] = candidate['raw_yield'] >= (
        final[('selected_cutoff', 'recorded')]['raw_yield'] * (1-protocol['max_raw_yield_loss']))
    budget_ok = checks['comparable_to_pooled'] and checks['comparable_to_selected']
    return dict(checks=checks, decision='advance_to_fresh_development' if all(checks.values()) else
                ('inconclusive_budget_comparability' if not budget_ok else 'stop_fixed_rule'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if protocol['version'] != 'status-contrast-v1' or tuple(map(str, PRIOR)) != tuple(protocol['prior']):
        raise ValueError('Unknown protocol or changed prior')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source_names = ['methods/status_contrast.py', 'research/run_status_contrast.py',
                    'replay_feasibility.py', 'replay_strategies.py', 'analyze_replay_strategies.py',
                    'research/scorer_review.json', 'verifier_v2.py', 'verifier.py']
    provenance = dict(protocol_sha256=digest(args.protocol),
                      source_sha256={n:digest(ROOT/n) for n in source_names},
                      python=platform.python_version(),
                      source_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                      note='Source hashes identify the executed working-tree files independently of the recorded HEAD.')
    (args.output_dir/'protocol.json').write_text(json.dumps(dict(protocol=protocol, provenance=provenance), indent=2)+'\n')
    started = time.monotonic()
    reports = {}
    for name, expected in protocol['inputs'].items():
        directory = args.input_root/name
        plan_path, raw_path = directory/'config.json', directory/'rollouts.jsonl'
        if digest(plan_path) != protocol['config_sha256'] or digest(raw_path) != expected:
            raise ValueError('Input identity mismatch')
        plan = load_plan(plan_path)
        if not plan.get('calibration_only') or plan['held_out'] or plan['verifier'] != protocol['scorer_version']:
            raise ValueError('Requires the original calibration-only scorer contract')
        cache, rows, coverage, cache_hash = load_rows(raw_path, plan['calibration'], plan['max_new_tokens'])
        review = validate_review(ROOT/protocol['review'], rows, cache_hash) if name == 'colab-l4' else None
        report, traces = screen(cache, rows, plan, protocol, review=review,
                                deadline=started+protocol['wall_seconds'])
        report.update(input_sha256=cache_hash, coverage=coverage, gate=gate(report, protocol),
                      review_entries=len(review or {}), source=provenance)
        (args.output_dir/(name+'-report.json')).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        (args.output_dir/(name+'-traces.json')).write_text(json.dumps(traces, separators=(',',':'), allow_nan=False)+'\n')
        reports[name] = dict(summary=report['summary'], gate=report['gate'],
                             input_sha256=cache_hash, review_entries=len(review or {}))
        print(name, json.dumps(report['gate']), flush=True)
    elapsed = time.monotonic()-started
    result = dict(version=protocol['version'], scope='exploratory_cross_fitted_metadata_proxy',
                  elapsed_seconds=elapsed, new_model_tokens=0, optimizer_updates=0,
                  reports=reports, provenance=provenance)
    (args.output_dir/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    lines = ['# DEV-003 status-aware contrast screen', '',
             'Development replay only. Parsed contrast is verifier metadata, not learning accuracy.', '',
             '| Cache | Arm | Tokens, repeated orders | Parsed groups / 1000 tokens | Raw groups / 1000 tokens |',
             '| --- | --- | ---: | ---: | ---: |']
    for name, report in reports.items():
        for r in report['summary']:
            if r['fraction'] == 1 and r['scenario'] == 'recorded':
                lines.append(f"| {name} | {r['arm']} | {r['generated_tokens']} | {r['parsed_yield']:.6f} | {r['raw_yield']:.6f} |")
        lines += ['', name+': `'+report['gate']['decision']+'`.', '']
    (args.output_dir/'summary.md').write_text('\n'.join(lines)+'\n')
    with (args.output_dir/'summary.csv').open('w', newline='') as f:
        values = [dict(cache=name, **r) for name, report in reports.items() for r in report['summary']]
        writer = csv.DictWriter(f, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    print(f'Completed in {elapsed:.2f}s; {args.output_dir}/summary.json', flush=True)


if __name__ == '__main__':
    main()
