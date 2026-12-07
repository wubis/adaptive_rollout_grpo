import unittest
from types import SimpleNamespace

from methods.cost_aware_vigor import estimated_lengths
from methods.allocation_bridge import ObservedBlock
from methods.vigor import collect_update


class ScheduleTests(unittest.TestCase):
    def test_all_three(self):
        for arm in ("fixed8", "vigor", "ca_vigor"):
            charges, decisions, draws = [], [], []
            ledger = SimpleNamespace(
                admit_update=lambda n, c: self.assertEqual(n * c, 640),
                reserve=lambda *args: None,
                settle=charges.extend,
            )

            def collect(slot, t, offset, count):
                tokens = [slot + 1] * count
                values = [(j % 2 if slot >= 2 else 0) for j in range(count)]
                ids = [(slot, t, offset + j) for j in range(count)]
                draws.extend(ids)
                return ObservedBlock(slot, ids, values, tokens)

            groups = collect_update(arm, 8, 10, ledger, collect, decisions.append)
            self.assertEqual(len(set(draws)), 64)
            self.assertCountEqual(draws, [v for _, group, _ in groups for v in group])
            self.assertEqual(sum(charges), sum(slot + 1 for slot, _, _ in draws))
            for slot, group, adv in groups:
                self.assertAlmostEqual(sum(adv), 0)
                if slot < 2:
                    self.assertEqual(set(adv), {0})
            if arm == "fixed8":
                self.assertEqual([len(g) for _, g, _ in groups], [8] * 8)
            else:
                self.assertEqual(
                    [x["retained"] for x in decisions], [[2, 3, 4, 5], [2, 3], [2]]
                )
                self.assertEqual(
                    sorted(len(g) for _, g, _ in groups), [2] * 4 + [6] * 2 + [14, 30]
                )

    def test_cost_ranking(self):
        costs = estimated_lengths([[16, 16], [4, 4], [8, 8, 1000]])
        self.assertEqual(costs, [12, 6, 8])
