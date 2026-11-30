from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from methods.status_contrast import CategoryCounts, PRIOR, choose, contrast_probability
from replay_feasibility import Action, fit_estimates
from replay_strategies import signature
from research.run_status_contrast import comparable, metrics, run, validate_review


class StatusContrastTests(unittest.TestCase):
    def test_predictive_probability_matches_exhaustive_polya_urn(self):
        # Independent enumeration of all 81 four-draw category sequences.
        for prefix in [CategoryCounts(), CategoryCounts(4), CategoryCounts(0, 4),
                       CategoryCounts(0, 0, 4), CategoryCounts(0, 2, 2),
                       CategoryCounts(3, 1), CategoryCounts(2, 0, 2)]:
            for binary in (False, True):
                expected = Fraction()
                for sequence in product(range(3), repeat=4):
                    counts = list(prefix.values)
                    probability = Fraction(1)
                    for category in sequence:
                        probability *= (PRIOR[category]+counts[category]) / (sum(PRIOR)+sum(counts))
                        counts[category] += 1
                    if counts[0] and (counts[1]+counts[2] if binary else counts[1]):
                        expected += probability
                self.assertEqual(contrast_probability(prefix, binary=binary), expected)

    def test_binary_collapse_matches_beta_one_one(self):
        self.assertEqual(contrast_probability(CategoryCounts(), binary=True), Fraction(3, 5))
        for n in (4, 8, 12):
            for prefix in [CategoryCounts(n), CategoryCounts(0, n), CategoryCounts(0, 0, n)]:
                self.assertEqual(contrast_probability(prefix, binary=True), Fraction(4, n+5))

    def test_status_aware_rule_distinguishes_two_negative_types(self):
        wrong, unknown = CategoryCounts(0, 4), CategoryCounts(0, 0, 4)
        self.assertEqual(contrast_probability(wrong, binary=True), contrast_probability(unknown, binary=True))
        self.assertGreater(contrast_probability(wrong), contrast_probability(unknown))

    def test_invalid_metadata_is_rejected(self):
        for values in [(True, 0, 0), (-1, 0, 0), (0.5, 0, 0)]:
            with self.assertRaises(ValueError):
                CategoryCounts(*values)
        with self.assertRaises(ValueError):
            CategoryCounts().add(['ambiguous'])

    def test_selector_uses_status_but_shared_costs_and_ties(self):
        actions = [Action(0, 4, 0, 40), Action(1, 4, 0, 40)]
        observed = {0:CategoryCounts(0, 0, 4), 1:CategoryCounts(0, 4)}
        estimates = {'4:0':dict(next_tokens=40, observations=1, mixed=1)}
        self.assertEqual(choose(actions, observed, estimates, 'binary_posterior', 1), [actions[0]])
        self.assertEqual(choose(actions, observed, estimates, 'status_aware', 1), [actions[1]])
        self.assertEqual(choose(actions, observed, estimates, 'defer_unparseable', 1), [actions[1]])
        with self.assertRaises(ValueError):
            choose(actions, {}, estimates, 'status_aware', 1)

    def fixture(self):
        rewards = {
            'a': [1]*4 + [0]*12,
            'b': [0]*8 + [1]*8,
            'c': [0, 1]*8,
        }
        cache = {pid:tuple((5, r) for r in values) for pid, values in rewards.items()}
        rows = {pid:[dict(generated_tokens=5, reward=r,
                    verifier_status='correct' if r else ('unparseable' if pid == 'a' else 'incorrect'))
                    for r in values] for pid, values in rewards.items()}
        plan = dict(max_new_tokens=10, width=1, window_tokens=160, run_tokens=240)
        return cache, rows, plan

    def test_metadata_reveals_exactly_dispatched_chunks_and_accounts_tokens(self):
        cache, original, plan = self.fixture()
        reads = []
        class GuardedRows:
            def __init__(self, pid): self.pid = pid
            def __getitem__(self, item):
                if not isinstance(item, slice) or item.stop-item.start != 4:
                    raise AssertionError('Metadata read outside dispatched chunk')
                reads.append((self.pid, item.start))
                return original[self.pid][item]
        rows = {pid:GuardedRows(pid) for pid in original}
        estimates = fit_estimates(cache, 1)
        result = run(list(cache), cache, rows, estimates, plan, 'status_aware')
        self.assertEqual(reads, signature(result))
        charged = sum(a['tokens'] for w in result['windows'] for r in w['rounds'] for a in r['actions'])
        self.assertEqual(result['generated_tokens'], charged)
        self.assertLessEqual(charged, plan['run_tokens'])
        for window in result['windows']:
            self.assertLessEqual(window['tokens'], plan['window_tokens'])
            for record in window['rounds']:
                self.assertLessEqual(record['run_tokens_before']+record['reserved_tokens'], plan['run_tokens'])

    def test_review_annotations_cannot_change_a_fixed_trajectory(self):
        cache, rows, plan = self.fixture()
        result = run(list(cache), cache, rows, fit_estimates(cache, 1), plan, 'binary_posterior')
        before = deepcopy(result)
        review = {('a', i):dict(reviewed_reward=1) for i in range(4, 16)}
        stats = metrics(result, rows, review, 'clear_corrections_only')
        self.assertEqual(result, before)
        if any(g['prompt_id'] == 'a' and g['reason'] == 'mixed' for g in result['groups']):
            self.assertGreater(stats['erased_mixed'], 0)

    def test_review_cache_identity_is_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'review.json'
            p.write_text(json.dumps(dict(cache_sha256='wrong', rows=[])))
            with self.assertRaises(ValueError):
                validate_review(p, {}, 'expected')

    def test_spend_comparison_uses_actual_debits_and_unused_budget(self):
        protocol = dict(max_unused_tokens=1535, max_arm_token_gap=768)
        a = dict(generated_tokens=6000, unused_tokens=553)
        b = dict(generated_tokens=5100, unused_tokens=1453)
        self.assertFalse(comparable(a, b, protocol))
        self.assertTrue(comparable(a, dict(generated_tokens=5500, unused_tokens=1053), protocol))


if __name__ == '__main__':
    unittest.main()
