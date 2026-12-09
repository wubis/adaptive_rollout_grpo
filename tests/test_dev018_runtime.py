from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from research import dev016_control as shared
from research.dev018_data import populations
from research.run_dev017 import Accounting
from research.run_dev018 import ARMS, check_peak, seed_for, train, validate_settings
from tests.test_dev017_runtime import fixture


class RuntimeTests(unittest.TestCase):
    def test_shared_initial_two_draws_and_exact_shared_objective_for_all_arms(self):
        rows = populations()["preflight"][:8]
        initial = []
        for arm in ARMS:
            model, tokenizer = fixture()
            reference = deepcopy(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, foreach=False)
            other = torch.optim.AdamW(reference.parameters(), lr=1e-4, weight_decay=0, foreach=False)
            with TemporaryDirectory() as tmp:
                ledger = shared.Ledger(Path(tmp), 64)
                log = io.StringIO()
                result = train(model, tokenizer, optimizer, rows, list(range(10)),
                               401, 1, arm, ledger, log)
                events = [json.loads(line) for line in log.getvalue().splitlines()]
                draws = [event for event in events if event["role"] == "training"]
                tokens, labels = [[] for _ in rows], [[] for _ in rows]
                observed = [[] for _ in rows]
                for event in events:
                    if event["role"] == "round":
                        self.assertEqual(event["observed_rewards"], observed)
                    elif event["role"] == "training":
                        slot = event["slot"]
                        self.assertEqual(event["row"], rows[slot])
                        self.assertEqual(event["seed"], seed_for(401, 1, slot, event["phase"], event["block"]))
                        tokens[slot].extend(event["tokens"])
                        labels[slot].extend(event["rewards"])
                        observed[slot].extend(event["rewards"])
                first = [event for event in draws if event["phase"] == "initial-probe"]
                self.assertEqual([event["slot"] for event in first], list(range(8)))
                self.assertTrue(all(len(event["tokens"]) == 2 and event["block"] == 0 for event in first))
                self.assertEqual(events[0]["role"], "round")
                self.assertEqual(events[-1]["role"], "decision")
                initial.append([event["tokens"] for event in first])
                self.assertEqual([len(t) for t in tokens], result["final_counts"])
                self.assertEqual(labels, result["rewards"])
                self.assertEqual(sum(map(len, tokens)), 64)
                self.assertEqual((result["generated"], result["optimized"]), (64, 64))
                self.assertEqual((ledger.state["training"], ledger.state["generated"]), (64, 64))
                self.assertIsNone(ledger.state["pending"])
                reference.eval()
                with torch.no_grad():
                    behavior, lengths = shared.batch_logits(reference, tokenizer, rows, "product-tens-v1")
                self.assertEqual(ledger.state["shared_input"], sum(lengths))
                self.assertEqual(ledger.state["logical_input"], sum(len(t) * n for t, n in zip(tokens, lengths)))
                ids = [torch.tensor(t) for t in tokens]
                old = [lp[t] for lp, t in zip(behavior, ids)]
                reference.train()
                other.zero_grad(set_to_none=True)
                current, _ = shared.batch_logits(reference, tokenizer, rows, "product-tens-v1")
                loss, error, clipped = shared.objective(current, ids, old, labels)
                self.assertEqual(result["loss"], loss.item())
                self.assertEqual((result["max_logprob_error"], result["clipped"]), (error, clipped))
                loss.backward()
                other.step()
                for actual, expected in zip(model.parameters(), reference.parameters()):
                    self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(initial[0], initial[1])
        self.assertEqual(initial[0], initial[2])

    def test_whole_update_reservation_keeps_evaluation_capacity(self):
        with TemporaryDirectory() as tmp:
            ledger = shared.Ledger(Path(tmp), 100)
            accounting = Accounting(ledger, [3] * 8, 40)
            with self.assertRaises(RuntimeError):
                accounting.admit_update(64, 1)
            self.assertEqual(ledger.state["generated"], 0)
            self.assertIsNone(ledger.state["pending"])
            accounting = Accounting(ledger, [3] * 8, 36)
            accounting.admit_update(64, 1)
            accounting.reserve(0, "initial-probe", 2, 1)
            self.assertEqual(ledger.state["pending"]["n"], 2)
            self.assertEqual(ledger.state["pending"]["logical"], 6)

    def test_clean_checkpoint_repeats_progressive_draws_and_optimizer_step(self):
        from memory_checkpointing import enable
        from training_checkpoint import save_checkpoint

        model, tokenizer = fixture()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, foreach=False)
        rows = populations()["preflight"][:8]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = shared.Ledger(root, 128)
            draw_path = root / "draws.jsonl"
            with draw_path.open("w") as log:
                train(model, tokenizer, optimizer, rows, list(range(10)),
                      401, 1, "selective_third", ledger, log)
            checkpoint = root / "checkpoint"
            state = dict(step=1, ledger=ledger.state)
            identities = {"fixture": "dev018"}
            save_checkpoint(checkpoint, model, optimizer, state, identities, draw_path)
            restored = deepcopy(model)
            enable(restored)
            other = torch.optim.AdamW(restored.parameters(), lr=1e-4, weight_decay=0, foreach=False)
            (root / "other").mkdir()
            copied = shared.Ledger(root / "other", 128)
            copied.path.write_bytes(ledger.path.read_bytes())
            shared.restore_boundary(checkpoint, restored, other, identities, draw_path, copied)
            a, b = io.StringIO(), io.StringIO()
            train(model, tokenizer, optimizer, rows, list(range(10)),
                  401, 2, "selective_third", ledger, a)
            train(restored, tokenizer, other, rows, list(range(10)),
                  401, 2, "selective_third", copied, b)
            self.assertEqual(a.getvalue(), b.getvalue())
            self.assertEqual(ledger.state, copied.state)
            for actual, expected in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(actual, expected))
            with draw_path.open("a") as log:
                log.write("uncheckpointed spend")
            with self.assertRaises(ValueError):
                shared.restore_boundary(checkpoint, restored, other, identities, draw_path, copied)

    def test_invalid_arm_and_horizon_stop_before_sampling(self):
        model, tokenizer = fixture()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        rows = populations()["preflight"][:8]
        with TemporaryDirectory() as tmp:
            ledger = shared.Ledger(Path(tmp), 64)
            log = io.StringIO()
            for arm, step in (("unregistered", 1), ("vigor", 0), ("vigor", 49)):
                with self.assertRaises(ValueError):
                    train(model, tokenizer, optimizer, rows, list(range(10)),
                          401, step, arm, ledger, log)
            self.assertEqual(log.getvalue(), "")
            self.assertEqual(ledger.state["shared_input"], 0)
            self.assertEqual(ledger.state["generated"], 0)

    def test_behavior_logprob_mismatch_stops_update_without_refunding_draws(self):
        model, tokenizer = fixture()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, foreach=False)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        original = shared.batch_logits
        calls = 0

        def changed(*args, **kwargs):
            nonlocal calls
            logps, lengths = original(*args, **kwargs)
            calls += 1
            return (logps + 1 if calls == 2 else logps), lengths

        with TemporaryDirectory() as tmp:
            ledger = shared.Ledger(Path(tmp), 64)
            with patch.object(shared, "batch_logits", side_effect=changed):
                with self.assertRaisesRegex(ValueError, "behavior log probability"):
                    train(model, tokenizer, optimizer, populations()["preflight"][:8],
                          list(range(10)), 401, 1, "vigor", ledger, io.StringIO())
            self.assertEqual(ledger.state["generated"], 64)
            self.assertIsNone(ledger.state["pending"])
            for actual, expected in zip(model.parameters(), before):
                self.assertTrue(torch.equal(actual, expected))

    def test_registered_dimensions_are_fixed(self):
        spec = dict(arms=list(ARMS), seeds=[401, 419, 443, 461, 487, 503], updates=48,
                    prompts_per_update=8, total_responses_per_update=64,
                    evaluation_training_token_checkpoints=[0, 768, 1536, 3072],
                    same_learner={"answer_cap": 1}, evaluation_draws_per_prompt=8)
        validate_settings(spec)
        for key, value in (("updates", 49), ("total_responses_per_update", 63),
                           ("seeds", [401]), ("evaluation_draws_per_prompt", 4)):
            changed = deepcopy(spec)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_settings(changed)

    def test_peak_memory_ceiling_applies_to_every_boundary(self):
        spec = {"resource_envelope": {"max_peak_gib": 13.5}}
        limit = int(13.5 * 2**30)
        with patch("research.run_dev018.torch.cuda.max_memory_allocated", return_value=limit - 1):
            self.assertEqual(check_peak(spec), limit - 1)
        for peak in (limit, limit + 1):
            with patch("research.run_dev018.torch.cuda.max_memory_allocated", return_value=peak):
                with self.assertRaisesRegex(RuntimeError, "peak-memory ceiling"):
                    check_peak(spec)
        for invalid in (float("nan"), 14, 0, True):
            with self.assertRaises(ValueError):
                check_peak({"resource_envelope": {"max_peak_gib": invalid}})


if __name__ == "__main__":
    unittest.main()
