import unittest

from research.final_project.pilot_replay import replay


class ReplayTests(unittest.TestCase):
    def test_future_rewards_do_not_determine_membership(self):
        rows = []
        for slot in range(8):
            for draw in range(8):
                rows.append(
                    dict(
                        step=1,
                        round=0,
                        training=True,
                        slot=slot,
                        reward=draw % 2,
                        ids=[1] * (10 - slot),
                    )
                )
        first = replay(rows)[0]
        self.assertEqual(first["plans"]["vigor"]["kept"], [0, 1, 2, 3])
        self.assertEqual(first["plans"]["ca_vigor"]["kept"], [7, 6, 5, 4])
        for i, row in enumerate(rows):
            if i % 8 >= 2:
                row["reward"] = 1 - row["reward"]
                row["ids"].extend([1] * 4)
        second = replay(rows)[0]
        for name in ("vigor", "ca_vigor"):
            self.assertEqual(
                first["plans"][name]["kept"], second["plans"][name]["kept"]
            )
            self.assertEqual(
                first["plans"][name]["total_tokens"] + 64,
                second["plans"][name]["total_tokens"],
            )
