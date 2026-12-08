import unittest
from types import SimpleNamespace

import torch

from research.requalification.optimize import optimize_collection


class MultiPassTest(unittest.TestCase):
    def test_behavior_parity_before_all_updates_and_frozen_ratios_after(self):
        model = torch.nn.Linear(1, 2, bias=False)
        torch.nn.init.zeros_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=2.0)

        def logps(policy, prompt, draw):
            return policy(prompt).log_softmax(-1)[draw.ids]

        groups = []
        for _ in range(2):
            p = torch.ones(1)
            draws = [
                SimpleNamespace(ids=torch.tensor([action] * length))
                for action, length in [(0, 1), (1, 2)]
            ]
            for draw in draws:
                draw.old_logps = logps(model, p, draw).detach().clone()
            groups.append((p, draws, [1.0, -1.0]))
        old = groups[-1][1][-1].old_logps
        old.add_(1)
        with self.assertRaisesRegex(ValueError, "parity"):
            optimize_collection(
                model,
                optimizer,
                groups,
                prompts_per_minibatch=1,
                epochs=2,
                seed=4,
                response_logps=logps,
            )
        self.assertEqual(model.weight.abs().sum().item(), 0.0)
        old.sub_(1)
        report = optimize_collection(
            model,
            optimizer,
            groups,
            prompts_per_minibatch=1,
            epochs=2,
            seed=4,
            response_logps=logps,
        )
        self.assertEqual(
            (report["generated"], report["optimized"], len(report["updates"])),
            (6, 12, 4),
        )
        self.assertGreater(model.weight[0].item(), model.weight[1].item())
        self.assertEqual(report["updates"][0]["clipping_fraction"], 0.0)
        self.assertGreater(report["updates"][1]["clipping_fraction"], 0.0)


class AllocationTest(unittest.TestCase):
    def test_random_progressive_conserves_depth_and_pairs_probe_blocks(self):
        from methods.vigor import collect_update
        from methods.allocation_bridge import ObservedBlock

        def run(arm, seed, flip=False):
            ledger = SimpleNamespace(
                admit_update=lambda *a: None,
                reserve=lambda *a: None,
                settle=lambda *a: None,
            )

            def collect(slot, t, offset, count):
                self.assertEqual(count, 2)
                first = (0, 2, 6, 14)[t] + offset
                ids = [(slot, first + i) for i in range(count)]
                return ObservedBlock(
                    slot, ids, [int(flip), int(slot % 2 == 0)], [1] * count
                )

            return collect_update(
                arm,
                16,
                2,
                ledger,
                collect,
                lambda row: None,
                selection_seed=seed,
                paired_blocks=True,
            )

        fixed = run("fixed8", 5)
        random = run("random_progressive", 5)
        self.assertEqual(
            sorted(len(g) for _, g, _ in random),
            [2] * 8 + [6] * 4 + [14] * 2 + [30] * 2,
        )
        for (_, uniform, _), (_, adaptive, _) in zip(fixed, random):
            self.assertEqual(uniform[:2], adaptive[:2])
        self.assertEqual(
            [g for _, g, _ in random],
            [g for _, g, _ in run("random_progressive", 5, True)],
        )
        self.assertNotEqual(
            [g for _, g, _ in random], [g for _, g, _ in run("random_progressive", 7)]
        )


class FrozenBankTest(unittest.TestCase):
    def test_prefix_bank_is_complete_and_excludes_legacy_validation(self):
        from pathlib import Path
        import random
        from research.requalification.caps import read_log, first_box

        bank = read_log(Path("research/requalification/base.jsonl.gz"))
        self.assertEqual(len(bank), 40)
        self.assertTrue(all(0 < len(r["ids"]) <= 1024 for r in bank))
        self.assertEqual(
            first_box(r"Result: \boxed{\frac{3}{4}}"), r"\boxed{\frac{3}{4}}"
        )
        self.assertIsNone(first_box(r"unfinished \boxed{4"))
        data = Path("artifacts/final-vigor/train.jsonl")
        if data.exists():
            from research.final_project.train import split

            train, valid = split(data)
            random.Random(941).shuffle(train)
            keys = {r["key"] for r in bank}
            self.assertEqual(keys, {k for k, _, _ in train[:8]})
            self.assertFalse(keys.intersection(k for k, _, _ in valid))


class QualificationTest(unittest.TestCase):
    def test_question_level_pass1_and_pairing(self):
        from research.requalification.qualification import qualify

        steps = {
            s: {i: [0, 0, 0, int(s > 0)] for i in range(64)}
            for s in (0, 16, 32, 48, 64)
        }
        result = qualify(steps, resamples=100)
        self.assertEqual(result["mean_gain"][64], 0.25)
        self.assertTrue(result["qualifies"])
        steps[48][65] = steps[48].pop(1)
        with self.assertRaisesRegex(ValueError, "pairing"):
            qualify(steps)


class ValidationSplitTest(unittest.TestCase):
    def test_held_out_questions_exclude_prior_engineering_exposures(self):
        import json
        from pathlib import Path

        manifest = json.loads(
            Path("research/requalification/validation_split.json").read_text()
        )
        keys = set(manifest["validation"])
        self.assertEqual(len(keys), 64)
        self.assertFalse(keys.intersection(manifest["excluded"]))
        self.assertTrue(any(k.startswith("5b78c5") for k in manifest["excluded"]))


class EvaluationTest(unittest.TestCase):
    def test_full_response_cost_and_four_draw_pass1(self):
        import io
        from research.requalification.evaluate import evaluate

        class Encoding(dict):
            def __getattr__(self, k):
                return self[k]

            def to(self, device):
                return self

        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, conversation, **kwargs):
                return conversation[-1]["content"]

            def __call__(self, prompts, **kwargs):
                x = torch.ones(len(prompts), 2, dtype=torch.long)
                return Encoding(input_ids=x, attention_mask=x)

            def decode(self, ids, **kwargs):
                return r"\boxed{2}" if ids[0] == 3 else r"\boxed{1}"

        class Policy:
            device = "cpu"
            generation_config = SimpleNamespace(eos_token_id=[9])
            draws = 0

            def generate(self, input_ids, attention_mask, generation_config):
                self.draws += 1
                seq = [3 if self.draws == 2 else 4, 9, 0]
                return torch.cat(
                    [input_ids, torch.tensor([seq] * len(input_ids))], dim=1
                )

        result = evaluate(
            Policy(),
            Tokenizer(),
            [("k", "q", "2")],
            10,
            12,
            0,
            io.StringIO(),
            lambda s: s,
            lambda a, b: a == b,
        )
        self.assertEqual((result["pass1"], result["greedy_accuracy"]), (0.25, 0))
        self.assertEqual(result["scores"]["k"], [1, 0, 0, 0])
        self.assertEqual(
            (result["generated"], result["input_tokens"], result["truncated"]),
            (10, 10, 0),
        )
