"""Retrospective headroom diagnostics on saved calibration metadata; CPU only.

Oracles deliberately access future metadata. They are diagnostics, not deployable
methods, independent validation, or evidence of improved training accuracy.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyze_replay_strategies import develop, scaled_plan
from replay_feasibility import CHUNK, is_mixed, load_cache, run_arm, simulate, token_count


def oracle_run(cache, order, estimates, plan, mode):
    def reveal(pid, count):
        return cache[pid][count:count + CHUNK]

    def select(actions, slots):
        eligible = [a for a in actions if a.key in estimates]

        def rank(action):
            estimate = estimates[action.key]
            following = cache[order[action.position]][action.count:action.count + CHUNK]
            q = Fraction(estimate['mixed'], estimate['observations'])
            cost = Fraction(estimate['next_tokens'], estimate['observations'])
            if mode == 'continuation_cost_oracle' and action.count:
                cost = token_count(following)
            elif mode == 'all_action_cost_oracle':
                cost = token_count(following)
            elif mode == 'immediate_outcome_and_cost_heuristic':
                outcome = cache[order[action.position]][0][1]
                q = int(any(reward != outcome for _, reward in following)) if action.count else int(is_mixed(following))
                cost = token_count(following)
            return (-q / cost, action.position)

        return sorted(eligible, key=rank)[:slots]

    return simulate(order, reveal, estimates, plan, 'pooled_cost', selector=select)


def relaxed_bound(cache, budget, fresh_only=False):
    # Unit value per raw mixed group. Relax stream order, dispatch width, windows,
    # and worst-case reservation. Sorting first-hit costs is optimal in this
    # relaxed unit-value problem, but its solution need not be executable.
    items = []
    for pid, values in cache.items():
        for n in (4,) if fresh_only else (4, 8, 12, 16):
            if is_mixed(values[:n]):
                items.append((token_count(values[:n]), pid, n))
                break
    total, selected = 0, []
    for cost, pid, n in sorted(items):
        if total + cost > budget:
            break
        selected.append(dict(prompt_id=pid, rollouts=n, tokens=cost))
        total += cost
    return dict(groups=len(selected), tokens=total, selected=selected,
                bound_type='relaxed_unit_value_group_count_upper_bound')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    run = args.run_dir
    exported = json.loads((run / 'audit-export.json').read_text())
    report = exported['report']
    plan = exported['config']
    if not plan.get('calibration_only') or plan['held_out']:
        raise ValueError('Calibration-only diagnostics required')
    cache, _, metadata_digest = load_cache(run / 'metadata.jsonl', plan['calibration'], plan['max_new_tokens'])
    rows = defaultdict(list)
    for row in exported['metadata']:
        rows[row['prompt_id']].append(row)
    for values in rows.values():
        values.sort(key=lambda row: row['completion_index'])

    records, bounds = [], []
    for fold in report['folds']:
        test = {pid: cache[pid] for pid in sorted(fold['evaluation_ids'])}
        if set(fold['train_ids']) & set(test):
            raise ValueError('Prompt leakage in saved fold')
        settings = scaled_plan(plan, len(test) / len(cache))
        estimates = fold['fit']['estimates']
        fresh_bound = relaxed_bound(test, settings['run_tokens'], fresh_only=True)
        all_bound = relaxed_bound(test, settings['run_tokens'])
        assert all_bound['groups'] >= fresh_bound['groups']
        bounds.append(dict(fold=fold['fold'], budget=settings['run_tokens'],
                           fresh_only=fresh_bound, all_first_mix=all_bound))
        for trial in fold['paired']['reports']:
            order = list(test)
            Random(trial['seed']).shuffle(order)
            base = run_arm(test, order, estimates, settings, 'pooled_cost')
            # Reconcile local metadata with the original saved report before
            # interpreting any oracle results.
            saved = trial['runs']['pooled_cost']
            for key, value in base.items():
                assert value == saved[key], (fold['fold'], trial['seed'], key)
            assert base['mixed_groups'] <= all_bound['groups']
            runs = {'pooled_cost': base}
            for mode in ('continuation_cost_oracle', 'all_action_cost_oracle',
                         'immediate_outcome_and_cost_heuristic'):
                runs[mode] = oracle_run(test, order, estimates, settings, mode)
            for name, result in runs.items():
                assert result['generated_tokens'] <= settings['run_tokens']
                assert result['mixed_groups'] <= all_bound['groups']
                assert all(w['tokens'] <= settings['window_tokens'] for w in result['windows'])
                records.append(dict(fold=fold['fold'], seed=trial['seed'], method=name,
                    groups=result['mixed_groups'], tokens=result['generated_tokens'],
                    yield_per_1000_tokens=result['yield_per_1000_tokens'],
                    unused_tokens=result['unused_tokens'], stop_reason=result['stop_reason'],
                    gain_vs_pooled=result['yield_per_1000_tokens']-base['yield_per_1000_tokens'],
                    comparable_to_pooled=(max(base['unused_tokens'], result['unused_tokens']) <= plan['gates']['max_unused_tokens']
                        and abs(base['generated_tokens']-result['generated_tokens']) <= plan['gates']['max_arm_token_gap']),
                    continuation_actions=sum(a['start']>0 for w in result['windows'] for r in w['rounds'] for a in r['actions'])))
    aggregates = []
    for name in dict.fromkeys(r['method'] for r in records):
        values = [r for r in records if r['method']==name]
        groups, tokens = sum(r['groups'] for r in values), sum(r['tokens'] for r in values)
        aggregates.append(dict(method=name, groups=groups, tokens=tokens,
            yield_per_1000_tokens=1000*groups/tokens,
            median_paired_yield_gain=median(r['gain_vs_pooled'] for r in values),
            comparable_pairs=sum(r['comparable_to_pooled'] for r in values),
            continuation_actions=sum(r['continuation_actions'] for r in values),
            stop_reasons=dict(Counter(r['stop_reason'] for r in values))))

    # One transparent, preliminarily reviewed correction; not a scorer revision.
    # All other labels remain recorded, including unreviewed possible errors.
    pid, index = 'math-algebra-train-537', 5
    original = rows[pid][index]
    assert original['verifier_status']=='unparseable' and original['reward']==0
    corrected_cache = dict(cache)
    changed = list(cache[pid])
    changed[index] = (changed[index][0], 1)
    corrected_cache[pid] = tuple(changed)
    corrected_rows = {p: [dict(r) for r in values] for p, values in rows.items()}
    corrected_rows[pid][index].update(reward=1, verifier_status='correct', answer='41',
                                     answer_source='review_override')
    sensitivity = develop(corrected_cache, corrected_rows, plan)
    output = dict(scope='post_hoc_calibration_headroom_and_partial_audit_sensitivity',
        original_cache_sha256=exported['cache_sha256'], metadata_sha256=metadata_digest,
        export_sha256=hashlib.sha256((run/'audit-export.json').read_bytes()).hexdigest(),
        saved_baseline_reconciled=True, records=records, oracle_summary=aggregates,
        relaxed_bounds=bounds,
        correction=dict(prompt_id=pid, completion_index=index, old_reward=0, new_reward=1,
            rationale='Explicit answer to the original operation is 41 before an unrelated problem; original question independently evaluates to 3*2+5*7=41.',
            review='Preliminarily reviewed; team adjudication pending. No deployed scorer or original cache was modified.'),
        partial_correction_summary=sensitivity['summary'],
        partial_correction_comparisons=sensitivity['comparisons'],
        caveats=[
            'Oracles access future outcomes and/or token costs; no oracle is a deployable improvement.',
            'The feasible outcome oracle is a greedy diagnostic, not an optimal upper bound.',
            'Relaxed bounds ignore stream/dispatch/window/reservation constraints and are not achievable guarantees.',
            'Order repetitions share prompts; aggregate results are descriptive.',
            'One corrected label is a partial post-hoc sensitivity, not a full clean cache or independent evaluation.',
        ])
    with args.output.open('x') as file:
        json.dump(output, file, indent=2)
        file.write('\n')
    print(json.dumps(dict(oracle_summary=aggregates,
        bound_group_counts=[dict(fold=b['fold'],fresh=b['fresh_only']['groups'],all=b['all_first_mix']['groups']) for b in bounds],
        corrected_summary=sensitivity['summary']),indent=2))


if __name__ == '__main__':
    main()
