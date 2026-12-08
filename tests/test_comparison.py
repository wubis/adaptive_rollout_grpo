import unittest
from types import SimpleNamespace

import torch

from methods.allocation_bridge import ObservedBlock
from methods.vigor import collect_update
from research.comparison.task import grade
from research.comparison.train import stream_seed
from research.requalification.optimize import optimize_collection


class ComparisonTest(unittest.TestCase):
    def test_last_submission_is_symbolic(self):
        cases = [
            (r"\frac{1}{2}", r"\boxed{3} then \boxed{0.5}", (1, False)),
            ("(1,2)", r"\boxed{(2,1)}", (0, False)),
            ("[2,3)", r"\boxed{[2,3)}", (1, False)),
            (r"\{1,2\}", r"\boxed{\{2,1\}}", (1, False)),
            ("2", r"\boxed{2} then \boxed{3", (0, True)),
        ]
        for gold, text, expected in cases:
            self.assertEqual(grade(gold, text), expected)

    def test_allocator_groups_reach_optimizer_intact(self):
        ledger = SimpleNamespace(
            admit_update=lambda *a: None,
            reserve=lambda *a: None,
            settle=lambda lengths: None,
        )
        for arm in ("fixed8", "random_progressive", "vigor", "ca_vigor"):
            model = torch.nn.Linear(1, 2, bias=False)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            prompt = torch.ones(1)
            streams = set()

            def logps(policy, prompt, draw):
                return policy(prompt).log_softmax(-1)[draw.ids]

            def collect(slot, rnd, offset, size):
                absolute = (0, 2, 6, 14)[rnd] + offset
                seed = stream_seed(961, 0, slot, absolute)
                self.assertNotIn(seed, streams)
                streams.add(seed)
                draws = [SimpleNamespace(ids=torch.tensor([a])) for a in (0, 1)]
                for draw in draws:
                    draw.old_logps = logps(model, prompt, draw).detach()
                return ObservedBlock(prompt, draws, (0, 1), (1, 1))

            groups = collect_update(
                arm,
                16,
                1,
                ledger,
                collect,
                lambda r: None,
                selection_seed=961,
                paired_blocks=True,
            )
            expected = (
                [8] * 16 if arm == "fixed8" else [2] * 8 + [6] * 4 + [14] * 2 + [30] * 2
            )
            self.assertEqual(sorted(len(draws) for _, draws, _ in groups), expected)
            result = optimize_collection(
                model,
                optimizer,
                groups,
                epochs=2,
                seed=961,
                prompts_per_minibatch=8,
                response_logps=logps,
            )
            self.assertEqual((result["generated"], result["optimized"]), (128, 256))
            self.assertEqual(len(result["updates"]), 4)
