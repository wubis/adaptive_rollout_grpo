import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from replay_strategies import compare, fit_strategies, run_strategy, signature
from replay_feasibility import run_arm, simulate


def fixture(shift=False, all_mixed=False):
    cache, rows = {}, {}
    for index in range(60):
        kind = index % 3
        initial = [1, 0, 1, 1] if kind == 2 or all_mixed else [1] * 4
        mixes = (kind == 1) if shift else (kind == 0)
        second = [1, 0, 1, 1] if mixes else [1] * 4
        rewards = initial + second + [1] * 8
        length = (2, 10, 4)[kind]
        pid = f'p{index}'
        rows[pid] = [dict(reward=reward, generated_tokens=length, truncated=length == 10,
                          verifier_status='correct' if reward else 'incorrect') for reward in rewards]
        cache[pid] = tuple((length, reward) for reward in rewards)
    return cache, rows


PLAN = dict(max_new_tokens=10, width=1, window_tokens=400, run_tokens=800)


class ReplayStrategyTests(unittest.TestCase):
    def test_fallback_and_shrinkage(self):
        cache, rows = fixture()
        frozen = fit_strategies(cache, rows)
        low = frozen['feature_tables']['4:1:low_truncation']
        high = frozen['feature_tables']['4:1:high_truncation']
        self.assertGreater(low['mix_probability'], frozen['estimates']['4:1']['mix_probability'])
        self.assertLess(high['mix_probability'], frozen['estimates']['4:1']['mix_probability'])
        small = fit_strategies(cache, rows, minimum=21)
        self.assertTrue(all(not cell['supported'] for cell in small['feature_tables'].values()))
        for key, cell in small['feature_tables'].items():
            self.assertEqual(cell['mix_probability'], small['estimates'][key.rsplit(':', 1)[0]]['mix_probability'])

    def test_unsupported_feature_cells_preserve_exact_pooled_dispatch(self):
        cache, rows = fixture()
        frozen = fit_strategies(cache, rows, minimum=21)
        for width in (1, 2):
            settings = dict(PLAN, width=width)
            baseline = run_strategy(cache, rows, list(cache), frozen, settings, 'pooled_cost')
            candidate = run_strategy(cache, rows, list(cache), frozen, settings, 'prefix_probability')
            self.assertEqual(signature(candidate), signature(baseline))

    def test_baseline_parity_and_budget(self):
        cache, rows = fixture()
        frozen = fit_strategies(cache, rows)
        order = list(cache)
        for arm in ('pooled_cost', 'token_cost', 4, 8, 12, 16):
            self.assertEqual(run_strategy(cache, rows, order, frozen, PLAN, arm),
                             run_arm(cache, order, frozen['estimates'], PLAN, arm))
        for arm in ('prefix_probability', 'shrinkage_cost'):
            result = run_strategy(cache, rows, order, frozen, PLAN, arm)
            self.assertLessEqual(result['generated_tokens'], PLAN['run_tokens'])
            self.assertEqual(sum(g['tokens'] for g in result['groups']), result['generated_tokens'])
            for window in result['windows']:
                for record in window['rounds']:
                    self.assertLessEqual(record['run_tokens_before'] + record['reserved_tokens'], PLAN['run_tokens'])
                    self.assertLessEqual(record['window_tokens_before'] + record['reserved_tokens'], PLAN['window_tokens'])

    def test_metadata_from_future_chunks_cannot_change_first_choice(self):
        cache, rows = fixture()
        frozen = fit_strategies(cache, rows)
        changed = copy.deepcopy(rows)
        for values in changed.values():
            for row in values[4:]:
                row['truncated'] = not row['truncated']
        # Budget admits only the first fresh chunk and at most one later chunk.
        settings = dict(PLAN, run_tokens=80, window_tokens=80)
        a = run_strategy(cache, rows, list(cache), frozen, settings, 'prefix_probability')
        b = run_strategy(cache, changed, list(cache), frozen, settings, 'prefix_probability')
        self.assertEqual(signature(a), signature(b))
        self.assertEqual(a['candidate_scores'], b['candidate_scores'])

    def test_cli_round_trip_and_overlap_rejection(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / 'replay_feasibility.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            paths = {}
            for split in ('calibration', 'held_out'):
                path = folder / (split + '.jsonl')
                values = []
                for prompt in plan[split]:
                    for index in range(16):
                        reward = index % 2
                        values.append(dict(prompt_id=prompt['prompt_id'], completion_index=index,
                                           generated_tokens=8, reward=reward, truncated=False,
                                           verifier_status='correct' if reward else 'incorrect', answer_source='boxed'))
                path.write_text(''.join(json.dumps(row) + '\n' for row in values))
                paths[split] = path
            frozen_path, report_path = folder / 'frozen.json', folder / 'report.json'
            command = [sys.executable, str(root / 'replay_strategies.py')]
            subprocess.run(command + ['calibrate', '--rollouts', str(paths['calibration']),
                                      '--output', str(frozen_path)], cwd=root, check=True, capture_output=True)
            subprocess.run(command + ['evaluate', '--rollouts', str(paths['held_out']),
                                      '--frozen', str(frozen_path), '--output', str(report_path)],
                           cwd=root, check=True, capture_output=True)
            report = json.loads(report_path.read_text())
            self.assertEqual(report['scope'], 'frozen_policy_held_out_replay')
            frozen = json.loads(frozen_path.read_text())
            frozen['calibration_ids'].append(plan['held_out'][0]['prompt_id'])
            frozen_path.write_text(json.dumps(frozen))
            rejected = subprocess.run(command + ['evaluate', '--rollouts', str(paths['held_out']),
                '--frozen', str(frozen_path), '--output', str(folder / 'invalid.json')],
                cwd=root, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('overlap', rejected.stderr)

    def test_legacy_cutoff_can_continue_without_probability_support(self):
        result = simulate(['p'], lambda *_: ((1, 0),) * 4,
                          {'fresh': {}}, PLAN, 8)
        self.assertEqual(result['groups'][0]['rollouts'], 8)

    def test_selector_rejects_invalid_dispatch(self):
        from replay_feasibility import Action
        with self.assertRaisesRegex(ValueError, 'Selector'):
            simulate(['p'], lambda *_: (), {'fresh': {}}, PLAN, 'pooled_cost',
                     selector=lambda actions, slots: [Action(999)])

    def test_strategies_can_change_decisions_without_changing_frozen_tables(self):
        cache, rows = fixture()
        frozen = fit_strategies(cache, rows)
        original = copy.deepcopy(frozen)
        report = compare(cache, rows, frozen, PLAN, [53])
        self.assertTrue(report['reports'][0]['runs']['prefix_probability']['trajectory_differs_from_pooled'])
        self.assertEqual(frozen, original)
        for run in report['reports'][0]['runs'].values():
            sources = run['contrast_sources']
            self.assertEqual(sources['parseable_contrast'] + sources['unparseable_only_negative'], run['mixed_groups'])


if __name__ == '__main__':
    unittest.main()
