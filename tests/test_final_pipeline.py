import tempfile
import unittest
from pathlib import Path

from research.final_project.train import Ledger
from methods.vigor import collect_update
from methods.allocation_bridge import ObservedBlock


class TokenAccountingTests(unittest.TestCase):
    def test_refuse_before_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp)/"ledger.json", 63*8)
            with self.assertRaises(RuntimeError):
                collect_update("vigor", 8, 8, ledger, self.fail, self.fail)
            self.assertEqual(ledger.state["generated"], 0)

    def test_unsettled_survives_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"ledger.json"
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
        for arm, first in [("vigor", [0,1,2,3]), ("ca_vigor", [7,6,5,4])]:
            with tempfile.TemporaryDirectory() as tmp:
                ledger = Ledger(Path(tmp)/"ledger.json", 64*8)
                decisions = []
                def sample(slot, t, offset, count):
                    return ObservedBlock(slot, tuple(range(count)), [j%2 for j in range(count)], [8-slot]*count)
                groups = collect_update(arm, 8, 8, ledger, sample, decisions.append)
                self.assertEqual(decisions[0]["retained"], first)
                self.assertEqual(len(groups),8)
                self.assertEqual(ledger.state["generated"], sum((8-i)*len(c) for i,c,_ in groups))
