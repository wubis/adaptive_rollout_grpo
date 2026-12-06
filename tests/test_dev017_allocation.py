import itertools
import json
from math import comb
from random import Random
import unittest

from fixed8 import group_advantages
from methods.probe_reuse import extensions
from methods.allocation_bridge import ObservedBlock, collect_update
from methods.rollout_allocation import (
    ARMS, AllocationContext, capability_parameters, coba_allocate, coba_tau,
    coba_value, decide, random_bits,
)
from research.dev017_cpu_validation import (
    DiagnosticLedger, expected_pair_gradient, mixed_probability, synthetic_replay,
)


class DecisionTests(unittest.TestCase):
    def test_all_binary_probes_and_coins_match_legacy_and_reversal(self):
        for a, b in itertools.product(itertools.product((0, 1), repeat=4), repeat=2):
            for coin in (0, 1):
                context = AllocationContext((a, b), (coin,))
                for arm, old in (("fixed8", "fixed8"), ("uniform", "adaptive"), ("random", "random")):
                    self.assertEqual(decide(arm, context).extra_counts, extensions(old, [a, b], coin))
                mixed = decide("mixed", context).extra_counts
                uniform = decide("uniform", context).extra_counts
                self.assertEqual(mixed, tuple(reversed(uniform)))
                self.assertEqual(sum(mixed), 8)

    def test_example_ties_and_adjacent_pairs(self):
        context = AllocationContext(((0, 0, 1, 1), (0, 0, 0, 0)), (0,))
        for arm, counts in (("fixed8", (8, 8)), ("uniform", (4, 12)), ("mixed", (12, 4)), ("random", (12, 4))):
            self.assertEqual(decide(arm, context).final_counts, counts)
        # Both mixed, both uniform, and opposite uniform labels keep 8/8.
        for probes in (((0, 1, 0, 1), (1, 1, 1, 0)), ((0,) * 4, (1,) * 4)):
            for arm in ARMS[:4]:
                self.assertEqual(decide(arm, AllocationContext(probes, (1,))).final_counts, (8, 8))
        batch = AllocationContext(context.probes * 4, (0, 1, 0, 1))
        self.assertEqual(decide("mixed", batch).final_counts, (12, 4) * 4)

    def test_reward_boundary_rejects_unobserved_payloads(self):
        for bad in ((True, 0, 1, 0), (.5, 0, 1, 0), (0, 0, 0), ("gold",) * 4):
            with self.assertRaises(ValueError):
                AllocationContext((bad, (0,) * 4), (0,))
        with self.assertRaises(TypeError):
            AllocationContext(((0,) * 4,) * 2, (0,), gold_answer="1")
        for coins in ((), (2,), (True,), (0, 1)):
            with self.assertRaises(ValueError):
                AllocationContext(((0,) * 4,) * 2, coins)
        rows = [[0] * 4, [1] * 4]
        context = AllocationContext(rows, [0])
        rows[0][0] = 1
        self.assertEqual(context.probes[0], (0,) * 4)

    def test_rng_has_no_global_side_effect_and_resume_coordinates_match(self):
        import random
        state = random.getstate()
        full = [random_bits(17017, step, 4) for step in range(12)]
        resumed = [random_bits(17017, step, 4) for step in range(6, 12)]
        self.assertEqual(full[6:], resumed)
        self.assertEqual(random.getstate(), state)
        self.assertGreater(len(set(full)), 1)

    def test_json_checkpoint_restores_history_and_next_decisions(self):
        history = (((0,) * 4, (1,) * 12), ((0, 1) * 4, (1,) * 4))
        saved = json.loads(json.dumps(dict(history=history, seed=331, next_step=12)))
        probes = ((0, 0, 1, 0), (0, 1, 1, 1))
        before = AllocationContext(probes, random_bits(331, 12, 1), history)
        after = AllocationContext(probes, random_bits(saved['seed'], saved['next_step'], 1), saved['history'])
        for arm in ARMS:
            self.assertEqual(decide(arm, before), decide(arm, after))


class CobaTests(unittest.TestCase):
    def test_official_wrapper_fixtures_include_fallback_order(self):
        # Independently executed pinned author implementation, not symmetry guesses.
        for rates, expected in (((.5, .5), (9, 7)), ((.25, .75), (6, 10)),
                                ((0., 1.), (12, 4)), ((.5, 0.), (10, 6))):
            self.assertEqual(coba_allocate(rates, 16), expected)

    def test_utility_diminishes_and_tau_uses_clipped_exploration_rates(self):
        self.assertEqual(coba_tau((.5, .5)), 3)
        self.assertEqual(coba_tau((0, 1)), 12)
        values = [coba_value(.4, n, 3, 5, 2) for n in range(4, 13)]
        changes = [b - a for a, b in zip(values, values[1:])]
        self.assertTrue(all(a > b > 0 for a, b in zip(changes, changes[1:])))

    def test_capability_uses_equal_prompt_and_step_means_not_pooled_counts(self):
        history = (((0,) * 4, (1,) * 12),)
        self.assertEqual(capability_parameters(()), (5, 2))
        self.assertEqual(capability_parameters(history), (3.5, 3.5))
        easy = capability_parameters((((1,) * 4, (1,) * 4),))
        hard = capability_parameters((((0,) * 4, (0,) * 4),))
        self.assertLess(easy[0], 2)
        self.assertEqual(hard, (6, 1))

    def test_batch_budget_bounds_and_nonmultiple_of_four_extensions(self):
        rng = Random(17017)
        for _ in range(1000):
            probes = tuple(tuple(rng.randrange(2) for _ in range(4)) for _ in range(8))
            result = decide("coba", AllocationContext(probes, (0,) * 4))
            self.assertEqual(sum(result.final_counts), 64)
            self.assertTrue(all(4 <= n <= 12 for n in result.final_counts))
        self.assertEqual(decide("coba", AllocationContext(((0, 1, 0, 1),) * 2, (0,))).extra_counts, (5, 3))

    def test_bad_estimates_and_infeasible_count_budgets_rejected(self):
        for rates, budget in (((float("nan"), .5), 16), ((-.1, .5), 16), ((.5, .5), 7), ((.5, .5), 25)):
            with self.assertRaises(ValueError):
                coba_allocate(rates, budget)


class CollectionTests(unittest.TestCase):
    def test_invalid_arm_never_touches_ledger_or_sampler(self):
        from unittest.mock import Mock
        ledger, sampler = Mock(), Mock()
        with self.assertRaises(ValueError):
            collect_update("typo", 2, (0,), sampler, ledger, Mock(), cap=10)
        self.assertFalse(ledger.mock_calls)
        sampler.assert_not_called()

    def test_history_is_snapshotted_before_sampling(self):
        history = [[[0] * 4, [1] * 4]]
        ledger = DiagnosticLedger(160)
        observed = []
        def collect(slot, phase, block, count):
            history[0][0][0] = 1
            return ObservedBlock(slot, tuple(object() for _ in range(count)), (0,) * count, (1,) * count)
        collect_update("coba", 2, iter((0,)), collect, ledger,
                       lambda context, plan: observed.append(context), cap=10, history=history)
        self.assertEqual(observed[0].history[0][0], (0,) * 4)

    def collect(self, arm, *, future=0, limit=160, fail=False):
        ledger = DiagnosticLedger(limit)
        events, created, decisions = [], [], []

        def collect(slot, phase, block, count):
            self.assertIsNotNone(ledger.pending)
            events.append((slot, phase, block, count))
            if fail and phase == "extension":
                raise RuntimeError("interrupted generation")
            answers = tuple(object() for _ in range(count)); created.extend(answers)
            labels = ((0, 1, 0, 1) if slot == 0 else (0,) * 4) if phase == "probe" else (future,) * count
            return ObservedBlock(slot, answers, labels, tuple(1 + i % 3 for i in range(count)))

        def decision(context, plan):
            self.assertEqual([p for _, p, _, _ in events], ["probe", "probe"])
            decisions.append(plan)

        output = collect_update(arm, 2, (0,), collect, ledger, decision, cap=10)
        return output, ledger, created, decisions

    def test_every_probe_uniform_and_extension_is_retained_and_debited(self):
        for arm in ARMS:
            result, ledger, created, plans = self.collect(arm)
            retained = [c for _, group, _ in result.groups for c in group]
            self.assertCountEqual(created, retained)
            self.assertEqual(len(retained), 16)
            self.assertEqual(ledger.generated, result.generated_tokens)
            self.assertLess(ledger.generated, 160)
            self.assertEqual(len(plans), 1)
            self.assertEqual(ledger.admitted, 0)
            self.assertIsNone(ledger.pending)
            for (_, group, adv), rewards in zip(result.groups, result.rewards):
                self.assertEqual(adv, group_advantages(rewards, group_size=len(group)))

    def test_future_rewards_do_not_change_dispatch(self):
        for arm in ARMS:
            first, _, _, _ = self.collect(arm, future=0)
            other, _, _, _ = self.collect(arm, future=1)
            self.assertEqual(first.plan, other.plan)
            self.assertNotEqual(first.rewards, other.rewards)

    def test_insufficient_whole_update_budget_never_calls_sampler(self):
        with self.assertRaisesRegex(ValueError, "Whole-update"):
            self.collect("fixed8", limit=159)

    def test_unknown_failure_keeps_pending_reservation_and_probe_cost(self):
        ledger = DiagnosticLedger(160)
        def collect(slot, phase, block, count):
            if phase == "extension":
                raise RuntimeError("lost sampler")
            return ObservedBlock(slot, tuple(object() for _ in range(4)), (0,) * 4, (1,) * 4)
        with self.assertRaises(RuntimeError):
            collect_update("fixed8", 2, (0,), collect, ledger, lambda c, p: None, cap=10)
        self.assertEqual(ledger.generated, 8)
        self.assertEqual(ledger.pending, (4, 10))
        with self.assertRaises(ValueError):
            ledger.admit_update(16, 10)

    def test_scoring_failure_does_not_refund_generated_tokens(self):
        ledger = DiagnosticLedger(160)
        def collect(slot, phase, block, count):
            return ObservedBlock(slot, (object(),) * count, (), (2,) * count)
        with self.assertRaisesRegex(ValueError, "cost remains charged"):
            collect_update("fixed8", 2, (0,), collect, ledger, lambda c, p: None, cap=10)
        self.assertEqual(ledger.generated, 8)
        self.assertIsNone(ledger.pending)

    def test_prior_history_and_discarded_draws_remain_in_cumulative_budget(self):
        ledger = DiagnosticLedger(200)
        # Previously generated history / discarded work: it is already charged,
        # regardless of whether its reward is allowed as allocator information.
        ledger.admit_update(2, 10)
        ledger.reserve(0, 'history', 2, 10)
        ledger.settle((7, 9))
        def collect(slot, phase, block, count):
            return ObservedBlock(slot, tuple(object() for _ in range(count)), (0,) * count, (1,) * count)
        result = collect_update('fixed8', 2, (0,), collect, ledger, lambda c, p: None,
                                cap=10, history=(((0,) * 4, (1,) * 4),))
        self.assertEqual(result.generated_tokens, 16)
        self.assertEqual(ledger.generated, 32)
        self.assertIsNone(ledger.pending)

    def test_synthetic_indexed_replay_is_deterministic_all_costs_charged(self):
        result = synthetic_replay(updates=4)
        self.assertEqual(result, synthetic_replay(updates=4))
        for arm in ARMS:
            self.assertEqual(result[arm]["acquired_responses"], 256)
            self.assertEqual(result[arm]["generated_training_tokens"], sum(r["tokens"] for r in result[arm]["updates"]))


class MathematicalTests(unittest.TestCase):
    def test_mixed_probability_matches_enumeration_and_block_returns_diminish(self):
        for p in (0., .1, .5, .9, 1.):
            for n in range(1, 13):
                exact = sum(comb(n, k) * p**k * (1-p)**(n-k) for k in range(1, n))
                self.assertAlmostEqual(mixed_probability(p, n), exact, places=13)
            deltas = [mixed_probability(p, n + 4) - mixed_probability(p, n) for n in range(1, 9)]
            self.assertTrue(all(a + 1e-14 >= b >= -1e-14 for a, b in zip(deltas, deltas[1:])))

    def test_exact_selection_bias_even_with_equal_prompt_weights_and_draws(self):
        expected = {"fixed8": .46391299521697793, "uniform": .468698941863867,
                    "mixed": .42128952106607653, "random": .4449942314649718}
        for arm, value in expected.items():
            self.assertAlmostEqual(expected_pair_gradient(arm), value, places=12)
        self.assertAlmostEqual(expected_pair_gradient("fixed8", mode="rloo"), .25, places=13)
        for arm in ARMS[1:4]:
            self.assertGreater(abs(expected_pair_gradient(arm, mode="rloo") - .25), .005)

    def test_reward_variance_does_not_identify_gradient_covariance(self):
        # Valid Bernoulli logit parameterizations sigma(c*theta), theta=0.
        rewards = [(0, 0), (0, 1), (1, 0), (1, 1)]
        variances = []
        for scale in (1., 3.):
            gradients = [sum(a * scale * (r - .5) for r, a in zip(row, group_advantages(row, group_size=2))) / 2
                         for row in rewards]
            center = sum(gradients) / 4
            variances.append(sum((g - center)**2 for g in gradients) / 4)
        self.assertAlmostEqual(variances[1], 9 * variances[0])

    def test_vip_norm_surrogate_zero_while_signed_vector_gradient_random(self):
        rows = [(0, 0), (0, 1), (1, 0), (1, 1)]
        signed = []
        for row in rows:
            advantages = group_advantages(row, group_size=2)
            surrogate = sum(a * abs(r - .5) for a, r in zip(advantages, row)) / 2
            self.assertEqual(surrogate, 0.)
            signed.append(sum(a * (r - .5) for a, r in zip(advantages, row)) / 2)
        self.assertEqual(signed[0], 0)
        self.assertGreater(signed[1], .49)


if __name__ == "__main__":
    unittest.main()
