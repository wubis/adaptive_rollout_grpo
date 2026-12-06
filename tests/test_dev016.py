import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from fixed8 import group_advantages
from research.dev016_control import (
    CFG,
    Ledger,
    draw,
    objective,
    pass_at_k,
    train,
    evaluate,
)
from research.dev016_task import DEMOS, reference, splits
from research.dev016_algebra import prefix


class BaselineTests(unittest.TestCase):
    def test_disjoint_sorted_pairs_and_independent_gold(self):
        populations = splits(CFG)
        self.assertEqual(populations, splits(CFG))
        seen = set(DEMOS)
        for role, rows in populations.items():
            self.assertEqual(len(rows), CFG[role + "_questions"])
            for a, b in rows:
                pair = tuple(sorted((a, b)))
                self.assertNotIn(pair, seen)
                seen.add(pair)
                # Literal last decimal character is independent of modulo arithmetic.
                self.assertEqual(
                    reference((a, b), list(range(20, 30))), 20 + int(str(a + b)[-1])
                )

    def test_budget_boundaries_and_eos(self):
        self.assertEqual(prefix([1, 2, 99, 0], 3, [99]), ([1, 2, 99], False))
        self.assertEqual(prefix([1, 2, 99, 0], 2, [99]), ([1, 2], True))
        with TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp), 12)
            ledger.reserve("training", [4, 8], [2, 3])
            with self.assertRaises(RuntimeError):
                ledger.reserve("training", [1], [1])
            self.assertEqual(json.loads(ledger.path.read_text())["pending"]["n"], 12)
            ledger.finish()
            self.assertEqual(ledger.state["generated"], 12)
            self.assertEqual(ledger.state["logical_input"], 32)
            self.assertEqual(ledger.state["shared_input"], 5)
            with self.assertRaises(RuntimeError):
                ledger.reserve("evaluation", [1], [2])

    def test_fixed_and_variable_gradients_match_serial_completion_accumulation(self):
        for counts in ([8, 8], [4, 12]):
            logits = torch.randn(
                2, 7, generator=torch.Generator().manual_seed(650), requires_grad=True
            )
            lp = logits.log_softmax(-1)
            sample = lambda: draw(lp.detach(), counts, torch.Generator().manual_seed(4))
            ids = sample()
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(ids, sample())))
            rewards = [[int(i % 2 == 0) for i in group] for group in ids]
            old = [r[g].detach() for r, g in zip(lp, ids)]
            loss, error, clipped = objective(lp, ids, old, rewards)
            self.assertEqual((error, clipped), (0, 0))
            loss.backward()
            actual = logits.grad.clone()
            logits.grad = None
            for j, (tokens, labels) in enumerate(zip(ids, rewards)):
                advantages = group_advantages(labels, group_size=len(tokens))
                for k, (token, adv) in enumerate(zip(tokens, advantages)):
                    ratio = (logits.log_softmax(-1)[j, token] - old[j][k]).exp()
                    (-adv * ratio / (len(counts) * len(tokens))).backward()
            torch.testing.assert_close(logits.grad, actual, atol=1e-7, rtol=1e-6)
            with self.assertRaises(ValueError):
                objective(lp, ids, [r + 0.1 for r in old], rewards)

    def test_one_token_training_through_model_and_paired_evaluator(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        from memory_checkpointing import enable

        vocab = {str(i): i for i in range(10)}
        vocab.update({"[UNK]": 10, "[PAD]": 11})
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
        )
        tok.padding_side = "left"
        torch.manual_seed(16)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=12,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                pad_token_id=11,
            )
        ).eval()
        enable(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
        rows = splits(CFG)["preflight"][:8]
        digits = list(range(10))
        log = io.StringIO()
        with TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp), 272)
            first, base = evaluate(model, tok, rows, digits, 211, ledger, log, 0, None)
            metrics = train(model, tok, optimizer, rows, digits, 211, 1, ledger, log)
            last, _ = evaluate(model, tok, rows, digits, 211, ledger, log, 1, base)
            self.assertEqual(
                (ledger.state["training"], ledger.state["evaluation"]), (64, 144)
            )
            self.assertGreater(metrics["gradient"], 0)
            self.assertEqual(metrics["clipped"], 0)
            self.assertAlmostEqual(first["kl"], 0)
            self.assertGreater(last["kl"], 0)

            from research.dev016_control import restore_boundary
            from training_checkpoint import save_checkpoint

            checkpoint = Path(tmp) / "step-1"
            raw = Path(tmp) / "draws.jsonl"
            raw.write_text(log.getvalue())
            identities = {"study": "fixture", "seed": 211}
            save_checkpoint(
                checkpoint,
                model,
                optimizer,
                {"step": 1, "ledger": ledger.state},
                identities,
                raw,
            )
            recovered = Qwen2ForCausalLM(model.config).eval()
            enable(recovered)
            restored_optimizer = torch.optim.AdamW(
                recovered.parameters(), lr=0.001, weight_decay=0
            )
            backup = Path(tmp) / "backup"
            backup.mkdir()
            restored_ledger = Ledger(backup, 272)
            restored_ledger.path.write_bytes(ledger.path.read_bytes())
            restore_boundary(
                checkpoint,
                recovered,
                restored_optimizer,
                identities,
                raw,
                restored_ledger,
            )
            draw_a, draw_b = io.StringIO(), io.StringIO()
            train(model, tok, optimizer, rows, digits, 211, 2, ledger, draw_a)
            train(
                recovered,
                tok,
                restored_optimizer,
                rows,
                digits,
                211,
                2,
                restored_ledger,
                draw_b,
            )
            self.assertEqual(draw_a.getvalue(), draw_b.getvalue())
            for left, right in zip(
                model.parameters(), recovered.parameters(), strict=True
            ):
                self.assertTrue(torch.equal(left, right))
            with self.assertRaisesRegex(ValueError, "ledger advanced"):
                restore_boundary(
                    checkpoint,
                    recovered,
                    restored_optimizer,
                    identities,
                    raw,
                    restored_ledger,
                )
            restored_ledger.path.write_text(
                json.dumps(
                    json.loads((checkpoint / "state.json").read_text())["ledger"]
                )
            )
            raw.write_text(raw.read_text() + "dirty")
            with self.assertRaisesRegex(ValueError, "prefix differs"):
                restore_boundary(
                    checkpoint,
                    recovered,
                    restored_optimizer,
                    identities,
                    raw,
                    restored_ledger,
                )

    def test_pass_estimator(self):
        self.assertAlmostEqual(pass_at_k(8, 1, 4), 0.5)
        self.assertEqual(pass_at_k(8, 8, 4), 1)
        self.assertEqual(pass_at_k(8, 0, 4), 0)


class ProductControlTests(unittest.TestCase):
    def test_disjoint_candidate_populations_and_decimal_oracle(self):
        from research.dev016_products import gold_token, product_populations

        seen = {
            tuple(sorted(pair)) for rows in splits(CFG).values() for pair in rows
        } | DEMOS
        for task, populations in product_populations(CFG).items():
            for rows in populations.values():
                for pair in rows:
                    canonical = tuple(sorted(pair))
                    self.assertNotIn(canonical, seen)
                    seen.add(canonical)
                    string = str(pair[0] * pair[1])
                    expected = int(string[-1 if task == "product-units-v1" else -2])
                    self.assertEqual(gold_token(pair, list(range(10)), task), expected)


if __name__ == "__main__":
    unittest.main()
