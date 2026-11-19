import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analyze_replay_strategies import develop, prediction_summary, prompt_folds, write_report
from test_replay_strategies import PLAN, fixture


SETTINGS = dict(PLAN, min_continuation_prompts=6,
                gates=dict(max_unused_tokens=39, max_arm_token_gap=20))


class DevelopmentTests(unittest.TestCase):
    def test_every_prompt_is_evaluated_once_and_fits_exclude_it(self):
        cache, rows = fixture()
        result = develop(cache, rows, SETTINGS, seeds=[53])
        evaluated = []
        for fold in result['folds']:
            self.assertFalse(set(fold['train_ids']) & set(fold['evaluation_ids']))
            self.assertEqual(len(fold['train_ids']), 48)
            self.assertEqual(fold['evaluation_run_tokens'], 160)
            evaluated.extend(fold['evaluation_ids'])
        self.assertEqual(sorted(evaluated), sorted(cache))
        self.assertEqual(len(result['comparisons']), 5 * 8)
        self.assertEqual(result['scope'], 'cross_fitted_calibration_development_only')
        with self.assertRaises(ValueError):
            prompt_folds(cache, 1)

    def test_changing_evaluation_labels_does_not_change_its_fit_or_control(self):
        cache, rows = fixture()
        before = develop(cache, rows, SETTINGS, seeds=[53])
        changed_cache, changed_rows = copy.deepcopy(cache), copy.deepcopy(rows)
        for pid in before['folds'][0]['evaluation_ids']:
            changed_cache[pid] = tuple((tokens, 1 - reward) for tokens, reward in changed_cache[pid])
            for row in changed_rows[pid]:
                row['reward'] = 1 - row['reward']
                row['verifier_status'] = 'correct' if row['reward'] else 'incorrect'
        after = develop(changed_cache, changed_rows, SETTINGS, seeds=[53])
        self.assertEqual(before['folds'][0]['fit'], after['folds'][0]['fit'])
        self.assertEqual(before['folds'][0]['control_train_yields'], after['folds'][0]['control_train_yields'])
        self.assertEqual(before['folds'][0]['selected_control'], after['folds'][0]['selected_control'])

    def test_brier_averages_equally_by_prompt_and_handles_no_support(self):
        records = [dict(prompt_id='a', supported=True, feature_supported=False,
                        pooled_probability=0.0, candidate_probability=0.5, actual_mix=1)]
        records += [dict(prompt_id='b', supported=True, feature_supported=True,
                         pooled_probability=1.0, candidate_probability=1.0, actual_mix=1)] * 3
        result = prediction_summary(records)
        self.assertEqual(result['pooled_equal_prompt_brier'], 0.5)
        self.assertEqual(result['candidate_equal_prompt_brier'], 0.125)
        self.assertIsNone(prediction_summary([])['candidate_equal_prompt_brier'])

    def test_comparison_outputs_are_consistent_and_create_only(self):
        cache, rows = fixture(all_mixed=True)
        result = develop(cache, rows, SETTINGS, seeds=[53])
        self.assertEqual(result['prediction_summary']['supported_prompts'], 0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report'
            write_report(result, output)
            saved = json.loads((output / 'report.json').read_text())
            with (output / 'comparison.csv').open() as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(len(table), len(saved['comparisons']))
            self.assertIn('Exploratory', (output / 'summary.md').read_text())
            with self.assertRaises(FileExistsError):
                write_report(result, output)
        self.assertTrue(all(r['generated_tokens'] <= r['budget'] for r in result['comparisons']))

    def test_cli_uses_calibration_manifest_and_rejects_reserved_plan(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / 'calibration_study.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            cache_path = folder / 'cache.jsonl'
            values = [dict(prompt_id=prompt['prompt_id'], completion_index=i,
                           generated_tokens=8, reward=i % 2, truncated=False,
                           verifier_status='correct' if i % 2 else 'incorrect', answer_source='boxed')
                      for prompt in plan['calibration'] for i in range(16)]
            cache_path.write_text(''.join(json.dumps(row) + '\n' for row in values))
            command = [sys.executable, '-B', str(root / 'analyze_replay_strategies.py'),
                       '--rollouts', str(cache_path)]
            subprocess.run(command + ['--output-dir', str(folder / 'valid')], cwd=root,
                           check=True, capture_output=True)
            report = json.loads((folder / 'valid/report.json').read_text())
            self.assertEqual(len(report['comparisons']), 5 * 5 * 8)
            self.assertIn('analyze_replay_strategies.py', report['source_sha256'])
            rejected = subprocess.run(command + ['--plan', 'replay_feasibility.json',
                '--output-dir', str(folder / 'invalid')], cwd=root, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('calibration-only', rejected.stderr)
            self.assertFalse((folder / 'invalid').exists())

    def test_same_state_diagnostics_record_actual_policy_divergence(self):
        cache, rows = fixture()
        result = develop(cache, rows, SETTINGS, seeds=[53])
        for fold in result['folds']:
            for trial in fold['paired']['reports']:
                run = trial['runs']['prefix_probability']
                self.assertEqual(len(run['selection_diagnostics']),
                                 sum(len(w['rounds']) for w in run['windows']))
                for decision in run['selection_diagnostics']:
                    self.assertEqual(decision['changed'], {(a['prompt_id'], a['start']) for a in decision['selected']} !=
                                     {(a['prompt_id'], a['start']) for a in decision['pooled_same_state']})


if __name__ == '__main__':
    unittest.main()
