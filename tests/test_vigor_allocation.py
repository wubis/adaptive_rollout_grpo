from copy import deepcopy
from fractions import Fraction
import json
from random import getstate
import unittest
from unittest.mock import Mock

from fixed8 import group_advantages
from methods.allocation_bridge import ObservedBlock
from methods.vigor_allocation import (RoundPlan, ThirdProbePlan, VigorSchedule,
                                      collect_selective_third_update,
                                      collect_vigor_update, select_next,
                                      select_next_unequal)
from research.dev017_cpu_validation import DiagnosticLedger
from research.vigor_cpu_diagnostics import audit_reward_batches, fixture_collector, uniform_then_mixed_probability


class VigorDecisionTests(unittest.TestCase):
    def test_paper_schedule_and_strict_integer_domain(self):
        self.assertEqual(VigorSchedule().shape(8), ((8, 2), (4, 4), (2, 8), (1, 16)))
        self.assertEqual(VigorSchedule().response_budget(16), 128)
        for slots in (0, 2, 7, 9, True):
            with self.assertRaises(ValueError):
                VigorSchedule().shape(slots)
        for kwargs in (dict(initial_draws=1), dict(rounds=0), dict(rounds=True)):
            with self.assertRaises(ValueError):
                VigorSchedule(**kwargs)

    def test_exact_binary_variances_and_stable_ties(self):
        selection = select_next(((0, 1), (1, 0), (0, 0), (1, 1)), (3, 2, 1, 0))
        self.assertEqual(selection.next_active, (0, 1))
        self.assertEqual(selection.variances, (0, 0, Fraction(1, 4), Fraction(1, 4)))
        self.assertEqual(select_next(((0, 0),) * 8, tuple(range(8))).next_active, (0, 1, 2, 3))

    def test_cumulative_not_newest_block_variance_changes_survivor(self):
        # Last four rewards alone favor slot 0 (.25 versus .1875), while the
        # merged six rewards favor slot 1 (.25 versus 2/9).
        rows = ((0, 0, 0, 1, 0, 1), (1, 1, 0, 0, 0, 1))
        self.assertEqual(select_next(rows, (0, 1)).next_active, (1,))

    def test_rescue_replaces_exactly_one_mixed_survivor_once(self):
        rows = ((0, 1),) * 4 + ((0, 0),) * 4
        base = select_next(rows, tuple(range(8)))
        rescue = select_next(rows, tuple(range(8)), mode="rescue_uniform", seed=7)
        self.assertEqual(len(set(rescue.next_active) - set(base.next_active)), 1)
        self.assertIn(rescue.rescued, range(4, 8))
        self.assertEqual(rescue.displaced, 3)
        later = select_next(rows, tuple(range(8)), mode="rescue_uniform", seed=7, round_index=1)
        self.assertEqual(later.next_active, base.next_active)
        for rows in (((0, 0),) * 8, ((0, 1),) * 8,
                     ((0, 1),) + ((0, 0),) * 7):
            decision = select_next(rows, tuple(range(8)), mode="rescue_uniform")
            self.assertIsNone(decision.rescued)
            self.assertEqual(decision.next_active, select_next(rows, tuple(range(8))).next_active)

    def test_no_global_rng_side_effects_and_snapshot_is_immutable(self):
        rows = [[0, 1]] * 4 + [[0, 0]] * 4
        original = getstate()
        first = select_next(rows, tuple(range(8)), mode="rescue_uniform", seed=71, step=2)
        self.assertEqual(first, select_next(deepcopy(rows), tuple(range(8)), mode="rescue_uniform", seed=71, step=2))
        self.assertEqual(original, getstate())
        rows[0][0] = 1
        self.assertEqual(first.variances[0], Fraction(1, 4))
        with self.assertRaises(TypeError):
            select_next(((0, 1),) * 8, tuple(range(8)), gold_answer=1)
        with self.assertRaises(ValueError):
            select_next(((0, True),) * 8, tuple(range(8)))
        with self.assertRaises(ValueError):
            select_next(((0, 1), (0, 0, 1)), (0, 1))


class VigorCollectionTests(unittest.TestCase):
    def collect(self, *, mode="vigor", recover=True, seed=17017, cap=1):
        ledger = DiagnosticLedger(64 * cap)
        plans = []
        update = collect_vigor_update(8, fixture_collector(recover=recover, cap=cap),
                                      ledger, plans.append, cap=cap, mode=mode, seed=seed)
        return update, ledger, plans

    def test_64_responses_retain_pruned_groups_and_recompute_advantages(self):
        update, ledger, plans = self.collect()
        self.assertEqual(update.final_counts, (30, 14, 6, 6, 2, 2, 2, 2))
        self.assertEqual(sum(update.final_counts), 64)
        self.assertEqual((ledger.generated, ledger.admitted, ledger.pending), (64, 0, None))
        for slot, ((prompt, answers, advantages), rewards) in enumerate(zip(update.groups, update.rewards)):
            self.assertEqual(prompt, slot)
            self.assertEqual(answers, tuple((slot, n) for n in range(len(rewards))))
            self.assertEqual(advantages, group_advantages(rewards, group_size=len(rewards)))
        self.assertEqual([len(p.active) for p in plans], [8, 4, 2, 1])
        self.assertEqual(plans[0].observed_rewards, ((),) * 8)
        self.assertEqual(tuple(map(len, plans[1].observed_rewards)), (2,) * 8)
        logged = json.loads(json.dumps(plans[1].as_dict()))
        self.assertEqual(logged['previous_selection']['variances'][0], [1, 4])

    def test_rescue_and_random_preserve_schedule_across_seeds(self):
        for mode in ("vigor", "rescue_uniform", "random_selection"):
            for seed in range(12):
                update, _, _ = self.collect(mode=mode, seed=seed)
                self.assertEqual(sorted(update.final_counts), [2, 2, 2, 2, 6, 6, 14, 30])
                self.assertEqual(update.generated_tokens, 64)

    def test_first_decision_cannot_see_altered_future_rewards(self):
        a, _, _ = self.collect(recover=True, mode="rescue_uniform")
        b, _, _ = self.collect(recover=False, mode="rescue_uniform")
        self.assertEqual(a.selections[0], b.selections[0])
        self.assertEqual(a.rounds[1], b.rounds[1])
        self.assertNotEqual(a.rewards, b.rewards)

    def test_constructed_rescue_can_mix_or_spend_on_still_uniform_group(self):
        for recover, expected in ((True, 5), (False, 4)):
            update, _, _ = self.collect(mode="rescue_uniform", recover=recover)
            self.assertEqual(sum(len(set(r)) == 2 for r in update.rewards), expected)
            rescued = update.selections[0].rescued
            self.assertEqual(len(update.rewards[rescued]), 6)
            self.assertEqual(len(update.rewards[update.selections[0].displaced]), 2)

    def test_actual_variable_lengths_are_charged_after_worst_case_admission(self):
        update, ledger, _ = self.collect(cap=7)
        self.assertGreater(update.generated_tokens, 64)
        self.assertLess(update.generated_tokens, 64 * 7)
        expected = sum(1 + (slot + i) % 7 for slot, row in enumerate(update.rewards) for i in range(len(row)))
        self.assertEqual(update.generated_tokens, expected)
        self.assertEqual(ledger.generated, expected)
        for limit in (63, 64 * 7 - 1):
            sampler = Mock()
            with self.assertRaises(ValueError):
                collect_vigor_update(8, sampler, DiagnosticLedger(limit), Mock(), cap=7)
            sampler.assert_not_called()

    def test_invalid_config_never_touches_generation_or_ledger(self):
        for kwargs in (dict(slots=7, cap=1), dict(slots=8, cap=0),
                       dict(slots=8, cap=1, mode="typo"), dict(slots=8, cap=1, seed=True)):
            ledger, sampler = Mock(), Mock()
            with self.assertRaises(ValueError):
                collect_vigor_update(collect=sampler, accounting=ledger, on_round=Mock(), **kwargs)
            self.assertFalse(ledger.mock_calls)
            sampler.assert_not_called()

    def test_round_is_logged_before_generation_and_interruption_keeps_reservation(self):
        ledger = DiagnosticLedger(64)
        logged = []
        def sample(slot, phase, block, count):
            self.assertEqual(logged[-1].index, 0)
            self.assertEqual(ledger.pending, (count, 1))
            raise RuntimeError("Interrupted generation")
        with self.assertRaises(RuntimeError):
            collect_vigor_update(8, sample, ledger, logged.append, cap=1)
        self.assertEqual(ledger.pending, (2, 1))
        self.assertEqual(ledger.generated, 0)

    def test_bad_scoring_is_charged_and_invalid_lengths_stay_reserved(self):
        for lengths, rewards, pending, generated in (((1, 1), (0, 2), None, 2),
                                                     ((0, 1), (0, 1), (2, 1), 0)):
            ledger = DiagnosticLedger(64)
            def sample(*args):
                return ObservedBlock(0, (object(), object()), rewards, lengths)
            with self.assertRaises(ValueError):
                collect_vigor_update(8, sample, ledger, lambda p: None, cap=1)
            self.assertEqual((ledger.pending, ledger.generated), (pending, generated))

    def test_initial_uniform_later_mixed_probability_is_not_frontier_rate(self):
        self.assertEqual(uniform_then_mixed_probability(.5, 2, 8), .4921875)
        self.assertEqual(uniform_then_mixed_probability(0, 2, 8), 0)

    def test_hindsight_prefix_audit_distinguishes_mixing_from_rank_recovery(self):
        rows = ((0, 1, 1, 1, 1, 1, 1, 1),) * 4 + ((0, 0, 1, 0, 1, 0, 1, 0),) * 4
        result = audit_reward_batches((rows,))
        self.assertEqual(result['initial_two_uniform'], 4)
        self.assertEqual(result['initial_uniform_mixed_by_eight'], 4)
        self.assertEqual(result['pruned_in_our_hindsight_top_half'], 4)
        self.assertEqual(result['rescue_gate_batches'], 1)
        # Mixed two-response prefixes still outrank any mixed third probe.
        self.assertEqual(result['candidate_uniform_third_probe_changed_first_cut_batches'], 0)
        recheck = ((0, 1, 0, 1, 0, 1, 0, 1),) * 2 + ((0,) * 8,) * 2
        recheck += ((0, 0, 1, 0, 1, 0, 1, 0),) + ((0,) * 8,) * 3
        self.assertEqual(audit_reward_batches((recheck,))[
            'candidate_uniform_third_probe_changed_first_cut_batches'], 1)
        constant = audit_reward_batches((((0,) * 8,) * 8,))
        self.assertEqual(constant['initial_uniform_mixed_by_eight'], 0)
        self.assertEqual(constant['pruned_in_our_hindsight_top_half'], 0)
        with self.assertRaises(ValueError):
            audit_reward_batches((rows[:7],))

    def test_2_to_30_response_groups_use_existing_learner_gradient(self):
        import torch
        from learning_controls import init_metrics
        from smoke_fixed8 import completion_logps, update_policy
        from tests.test_learning_controls import TinyPolicy, groups_for
        torch.manual_seed(17019)
        model = TinyPolicy()
        reference = deepcopy(model)
        bank = groups_for(model, (30,) * 8)
        cursors = [0] * 8
        def sample(slot, phase, block, count):
            start = cursors[slot]
            cursors[slot] += count
            prompt, answers, _ = bank[slot]
            kept = tuple(answers[start:start + count])
            return ObservedBlock(prompt, kept,
                                 tuple(int(i % 3 == 0) for i in range(start, start + count)),
                                 tuple(c.ids.numel() for c in kept))
        update = collect_vigor_update(8, sample, DiagnosticLedger(256), lambda p: None, cap=4)
        self.assertEqual(sorted(update.final_counts), [2, 2, 2, 2, 6, 6, 14, 30])
        metrics = init_metrics()
        metrics['mixed_groups'] = sum(len(set(row)) == 2 for row in update.rewards)
        update_policy(model, update.groups, metrics, group_size=None)
        prompt_losses = []
        for prompt, answers, advantages in update.groups:
            prompt_losses.append(torch.stack([
                -(completion_logps(reference, prompt, c.ids) - c.old_logps).exp().mean() * a
                for c, a in zip(answers, advantages)
            ]).mean())
        torch.stack(prompt_losses).mean().backward()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, atol=2e-7, rtol=2e-6)
        self.assertEqual(metrics['optimized_tokens'], update.generated_tokens)


class SelectiveThirdProbeTests(unittest.TestCase):
    @staticmethod
    def sampler(uniform, *, cap=1, future=0, calls=None):
        """Supply identical observed prefixes and separately alter later rewards."""
        cursors = [0] * 8
        def sample(slot, phase, block, count):
            start = cursors[slot]
            cursors[slot] += count
            if calls is not None:
                calls.append((slot, phase, block, count, start))
            def reward(index):
                if index < 2:
                    return 0 if slot < uniform else index
                if index == 2 and slot < uniform:
                    return 1
                return (slot + index + future) % 2
            return ObservedBlock(slot,
                                 tuple((slot, i) for i in range(start, start + count)),
                                 tuple(reward(i) for i in range(start, start + count)),
                                 tuple(1 + (slot + i) % cap for i in range(start, start + count)))
        return sample

    def collect(self, uniform, *, cap=1, future=0):
        calls, plans = [], []
        ledger = DiagnosticLedger(64 * cap)
        update = collect_selective_third_update(
            8, self.sampler(uniform, cap=cap, future=future, calls=calls),
            ledger, plans.append, cap=cap)
        return update, ledger, plans, calls

    def test_every_probe_count_preserves_64_response_budget_and_all_prefixes(self):
        for uniform in range(9):
            with self.subTest(uniform=uniform):
                update, ledger, plans, calls = self.collect(uniform)
                self.assertEqual(update.third_probe_slots, tuple(range(uniform)))
                self.assertEqual(sum(update.final_counts), 64)
                self.assertTrue(all(2 <= count <= 30 for count in update.final_counts))
                self.assertEqual((ledger.generated, ledger.admitted, ledger.pending), (64, 0, None))
                rounds = [p for p in plans if isinstance(p, RoundPlan)]
                self.assertEqual([len(p.active) for p in rounds], [8, 4, 2, 1])
                self.assertEqual([p.draws_per_prompt for p in rounds], [2, 4, 8, 16 - uniform])
                self.assertEqual([len(s.next_active) for s in update.selections], [4, 2, 1])
                probe = plans[1]
                self.assertIsInstance(probe, ThirdProbePlan)
                self.assertEqual(probe.active, tuple(range(uniform)))
                self.assertEqual(tuple(map(len, probe.observed_rewards)), (2,) * 8)
                self.assertEqual(probe.final_expansion_draws, 16 - uniform)
                self.assertEqual(json.loads(json.dumps(probe.as_dict()))['kind'], 'selective_third_probe')
                probes = [c for c in calls if c[1] == 'vigor-third-probe']
                self.assertEqual(probes, [(i, 'vigor-third-probe', 0, 1, 2) for i in range(uniform)])
                self.assertTrue(all(1 <= c[3] <= 4 for c in calls))
                for slot, ((prompt, answers, advantages), rewards) in enumerate(zip(update.groups, update.rewards)):
                    self.assertEqual(prompt, slot)
                    self.assertEqual(answers, tuple((slot, i) for i in range(len(rewards))))
                    self.assertEqual(advantages, group_advantages(rewards, group_size=len(rewards)))
                    # Pruning retains exactly the two/three observations already acquired.
                    if slot not in update.selections[0].next_active:
                        self.assertEqual(len(rewards), 3 if slot < uniform else 2)

    def test_zero_probe_variant_matches_original_collection_exactly(self):
        update, _, plans, calls = self.collect(0)
        original_calls, original_plans = [], []
        original = collect_vigor_update(
            8, self.sampler(0, calls=original_calls), DiagnosticLedger(64),
            original_plans.append, cap=1)
        self.assertEqual((update.groups, update.rewards, update.selections, update.generated_tokens),
                         (original.groups, original.rewards, original.selections, original.generated_tokens))
        self.assertEqual(calls, original_calls)
        self.assertEqual([p for p in plans if isinstance(p, RoundPlan)], original_plans)
        self.assertEqual(plans[1].active, ())
        self.assertEqual(original.third_probe_slots, ())

    def test_mixed_two_outranks_mixed_three_and_raw_unequal_variance_stays_exact(self):
        selection = select_next_unequal(((0, 0, 1), (0, 1), (1, 1, 0), (1, 0)), (3, 2, 1, 0))
        self.assertEqual(selection.next_active, (1, 3))
        self.assertEqual(selection.variances, (Fraction(1, 4), Fraction(2, 9),
                                               Fraction(1, 4), Fraction(2, 9)))
        self.assertEqual(select_next_unequal(((0, 0), (1, 1, 1)), (1, 0)).next_active, (0,))
        # The newest four favors 0; the merged six/seven favors 1.
        rows = ((0, 0, 0, 1, 0, 1), (1, 1, 0, 0, 0, 0, 1))
        later = select_next_unequal(rows, (0, 1), round_index=1)
        self.assertEqual(later.variances, (Fraction(2, 9), Fraction(12, 49)))
        self.assertEqual(later.next_active, (1,))
        with self.assertRaises(ValueError):
            select_next(((0, 1), (0, 0, 1)), (0, 1))
        for rows, active in ((((0, True), (0, 1)), (0, 1)),
                             (((0,), (0, 1)), (0, 1)),
                             (((0, 1),) * 2, (0, 0))):
            with self.assertRaises(ValueError):
                select_next_unequal(rows, active)

    def test_first_pruning_uses_only_initial_and_third_probe_observations(self):
        a, _, _, _ = self.collect(6, future=0)
        b, _, _, _ = self.collect(6, future=1)
        self.assertEqual(a.selections[0], b.selections[0])
        self.assertEqual(a.rounds[:3], b.rounds[:3])
        self.assertNotEqual(a.rewards, b.rewards)
        # Two existing mixed prefixes lead the four recovered third probes.
        self.assertEqual(a.selections[0].next_active, (0, 1, 6, 7))
        with self.assertRaises(TypeError):
            select_next_unequal(((0, 1),) * 2, (0, 1), future_rewards=(1, 1))

    def test_all_uniform_prefixes_use_eight_extra_observations_and_final_eight(self):
        ledger = DiagnosticLedger(64)
        def sample(slot, phase, block, count):
            return ObservedBlock(slot, (0,) * count, (0,) * count, (1,) * count)
        update = collect_selective_third_update(8, sample, ledger, lambda p: None, cap=1)
        self.assertEqual(update.final_counts, (23, 15, 7, 7, 3, 3, 3, 3))
        self.assertEqual(update.rounds[-1].draws_per_prompt, 8)
        self.assertEqual(update.generated_tokens, 64)

    def test_variable_lengths_charge_exact_actual_tokens_and_admit_worst_case(self):
        update, ledger, _, calls = self.collect(5, cap=7)
        expected = sum(1 + (slot + i) % 7 for slot, row in enumerate(update.rewards)
                       for i in range(len(row)))
        self.assertEqual((update.generated_tokens, ledger.generated), (expected, expected))
        self.assertLess(expected, 64 * 7)
        # Eleven final draws require a 3-response tail with the exact cap reservation.
        self.assertEqual([c[3] for c in calls if c[1] == 'vigor-round-4'], [4, 4, 3])
        for limit in (63, 64 * 7 - 1):
            sampler = Mock()
            with self.assertRaises(ValueError):
                collect_selective_third_update(8, sampler, DiagnosticLedger(limit), Mock(), cap=7)
            sampler.assert_not_called()

    def test_invalid_configuration_does_not_touch_accounting_or_sampler(self):
        for kwargs in (dict(slots=16, cap=1), dict(slots=True, cap=1),
                       dict(slots=8, cap=0), dict(slots=8, cap=True),
                       dict(slots=8, cap=1, schedule=VigorSchedule(rounds=3)),
                       dict(slots=8, cap=1, schedule=VigorSchedule(initial_draws=4)),
                       dict(slots=8, cap=1, seed=True), dict(slots=8, cap=1, step=-1)):
            ledger, sampler, log = Mock(), Mock(), Mock()
            with self.assertRaises(ValueError):
                collect_selective_third_update(collect=sampler, accounting=ledger, on_round=log, **kwargs)
            self.assertFalse(ledger.mock_calls)
            sampler.assert_not_called()
            log.assert_not_called()

    def test_probe_plan_precedes_generation_and_interruption_keeps_exact_reservation(self):
        ledger, logged = DiagnosticLedger(64), []
        initial = self.sampler(8)
        def sample(slot, phase, block, count):
            self.assertEqual(ledger.pending, (count, 1))
            if phase == 'vigor-third-probe':
                self.assertIsInstance(logged[-1], ThirdProbePlan)
                self.assertEqual(logged[-1].observed_rewards, ((0, 0),) * 8)
                raise RuntimeError('Interrupted third probe')
            self.assertIsInstance(logged[-1], RoundPlan)
            return initial(slot, phase, block, count)
        with self.assertRaises(RuntimeError):
            collect_selective_third_update(8, sample, ledger, logged.append, cap=1)
        self.assertEqual((ledger.generated, ledger.admitted, ledger.pending), (16, 48, (1, 1)))

    def test_bad_probe_scoring_charges_tokens_and_unknown_lengths_keep_reservation(self):
        for result, expected in ((ObservedBlock(0, (0,), (2,), (1,)), (17, 47, None)),
                                 (ObservedBlock(0, (0,), (0,), (0,)), (16, 48, (1, 1))),
                                 (None, (16, 48, (1, 1)))):
            ledger = DiagnosticLedger(64)
            initial = self.sampler(8)
            def sample(slot, phase, block, count):
                if phase == 'vigor-third-probe':
                    return result
                return initial(slot, phase, block, count)
            with self.assertRaises(ValueError):
                collect_selective_third_update(8, sample, ledger, lambda p: None, cap=1)
            self.assertEqual((ledger.generated, ledger.admitted, ledger.pending), expected)

    def test_unequal_third_probe_groups_preserve_existing_learner_gradient(self):
        import torch
        from learning_controls import init_metrics
        from smoke_fixed8 import completion_logps, update_policy
        from tests.test_learning_controls import TinyPolicy, groups_for
        torch.manual_seed(18019)
        model = TinyPolicy()
        reference = deepcopy(model)
        bank = groups_for(model, (30,) * 8)
        cursors = [0] * 8
        def sample(slot, phase, block, count):
            start = cursors[slot]
            cursors[slot] += count
            prompt, answers, _ = bank[slot]
            kept = tuple(answers[start:start + count])
            rewards = tuple(0 if i < 2 and slot < 5 else i % 2
                            for i in range(start, start + count))
            return ObservedBlock(prompt, kept, rewards, tuple(c.ids.numel() for c in kept))
        update = collect_selective_third_update(8, sample, DiagnosticLedger(256), lambda p: None, cap=4)
        self.assertEqual(update.third_probe_slots, (0, 1, 2, 3, 4))
        self.assertEqual(sum(update.final_counts), 64)
        self.assertIn(3, update.final_counts)
        metrics = init_metrics()
        metrics['mixed_groups'] = sum(len(set(row)) == 2 for row in update.rewards)
        update_policy(model, update.groups, metrics, group_size=None)
        prompt_losses = []
        for prompt, answers, advantages in update.groups:
            prompt_losses.append(torch.stack([
                -(completion_logps(reference, prompt, c.ids) - c.old_logps).exp().mean() * a
                for c, a in zip(answers, advantages)
            ]).mean())
        torch.stack(prompt_losses).mean().backward()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, atol=2e-7, rtol=2e-6)
        self.assertEqual(metrics['optimized_tokens'], update.generated_tokens)


if __name__ == "__main__":
    unittest.main()
