"""Mechanical stress checks only. These are NOT model experiments.

Run: python3 -B research/synthetic_replay_smoke.py
Designed association, no-op, and reversed-association cases; no claim of novelty
or mathematical accuracy. Fixture outcomes deliberately construct the hypotheses.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from replay_strategies import compare, fit_strategies
from test_replay_strategies import PLAN, fixture


def main():
    calibration, calibration_rows = fixture()
    frozen = fit_strategies(calibration, calibration_rows)
    output = dict(scope='synthetic_mechanical_checks_only',
                  caveat='Artificial associations, not measured language-model results.', scenarios={})
    for name, kwargs in (
        ('designed_association', {}),
        ('no_continuation_opportunity', dict(all_mixed=True)),
        ('reversed_association', dict(shift=True)),
    ):
        cache, rows = fixture(**kwargs)
        # Different IDs make explicit that the fixtures represent separate populations.
        cache = {'eval-' + pid: values for pid, values in cache.items()}
        rows = {'eval-' + pid: values for pid, values in rows.items()}
        result = compare(cache, rows, frozen, PLAN, [53, 59, 61, 67, 71])
        output['scenarios'][name] = [dict(seed=r['seed'], max_token_gap=r['max_token_gap'],
            all_near_budget=r['all_near_budget'], arms={arm: {k: run[k] for k in (
                'generated_tokens', 'mixed_groups', 'yield_per_1000_tokens',
                'trajectory_differs_from_pooled', 'yield_gain_over_pooled', 'stop_reason',
            )} for arm, run in r['runs'].items()}) for r in result['reports']]
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
