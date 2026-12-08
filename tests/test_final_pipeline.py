import tempfile
import unittest
from pathlib import Path

from research.final_project.train import Ledger
from methods.vigor import collect_update
from methods.allocation_bridge import ObservedBlock


class TokenAccountingTests(unittest.TestCase):
    def test_refuse_before_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / "ledger.json", 63 * 8)
            with self.assertRaises(RuntimeError):
                collect_update("vigor", 8, 8, ledger, self.fail, self.fail)
            self.assertEqual(ledger.state["generated"], 0)

    def test_unsettled_survives_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            ledger = Ledger(path, 128)
            ledger.reserve(0, "0", 2, 8)
            restored = Ledger(path, 128)
            with self.assertRaises(RuntimeError):
                restored.reserve(0, "0", 2, 8)
            with self.assertRaises(ValueError):
                restored.settle([3])
            restored.settle([3, 7])
            self.assertEqual(restored.state["generated"], 10)

    def test_cost_changes_recipient_and_all_groups_survive(self):
        for arm, first in [("vigor", [0, 1, 2, 3]), ("ca_vigor", [7, 6, 5, 4])]:
            with tempfile.TemporaryDirectory() as tmp:
                ledger = Ledger(Path(tmp) / "ledger.json", 64 * 8)
                decisions = []

                def sample(slot, t, offset, count):
                    return ObservedBlock(
                        slot,
                        tuple(range(count)),
                        [j % 2 for j in range(count)],
                        [8 - slot] * count,
                    )

                groups = collect_update(arm, 8, 8, ledger, sample, decisions.append)
                self.assertEqual(decisions[0]["retained"], first)
                self.assertEqual(len(groups), 8)
                self.assertEqual(
                    ledger.state["generated"],
                    sum((8 - i) * len(c) for i, c, _ in groups),
                )


class MatchedCurveTests(unittest.TestCase):
    def test_left_step_and_no_extrapolation(self):
        from research.final_project.results_analysis import matched_curve

        points = [(0, 20), (12, 30), (25, 25)]
        self.assertEqual(matched_curve(points, 12), (30, 20))
        self.assertEqual(matched_curve(points, 20), (30, 24))
        with self.assertRaises(ValueError):
            matched_curve(points, 26)

    def test_sign_resolution(self):
        from research.final_project.compare import summarize

        self.assertEqual(summarize([1, 2, 3])["sign_flip_p"], 0.25)


class SharedLossTests(unittest.TestCase):
    def test_three_arms_match_prompt_weighted_reference_gradient(self):
        from copy import deepcopy
        import torch
        from test_learning_controls import TinyPolicy, groups_for, metrics
        from smoke_fixed8 import completion_logps, update_policy

        for arm in ("fixed8", "vigor", "ca_vigor"):
            torch.manual_seed(13)
            model = TinyPolicy()
            reference = deepcopy(model)
            bank = groups_for(model, [30] * 8)
            cursor = [0] * 8

            def sample(slot, t, offset, count):
                start = cursor[slot]
                cursor[slot] += count
                p, answers, _ = bank[slot]
                draws = answers[start : start + count]
                return ObservedBlock(
                    p,
                    draws,
                    [int(j % 3 == 0) for j in range(start, start + count)],
                    [a.ids.numel() for a in draws],
                )

            with tempfile.TemporaryDirectory() as tmp:
                ledger = Ledger(Path(tmp) / "ledger.json", 64 * 4)
                groups = collect_update(arm, 8, 4, ledger, sample, lambda _: None)
                actual = metrics()
                update_policy(model, groups, actual, group_size=None)
                means = []
                for p, draws, advantages in groups:
                    losses = [
                        -(completion_logps(reference, p, a.ids) - a.old_logps)
                        .exp()
                        .mean()
                        * adv
                        for a, adv in zip(draws, advantages, strict=True)
                    ]
                    means.append(torch.stack(losses).mean())
                torch.stack(means).mean().backward()
                for a, b in zip(
                    model.parameters(), reference.parameters(), strict=True
                ):
                    torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=2e-6)
                self.assertEqual(actual["optimized_tokens"], ledger.state["generated"])
                self.assertEqual(actual["optimizer_steps"], 1)
