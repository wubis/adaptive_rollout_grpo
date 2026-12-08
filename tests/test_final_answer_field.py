import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from research.final_project.answer_field import (
    ANSWER_CAP,
    field_logits,
    field_reward,
    finish,
    response_logps,
)
from smoke_fixed8 import Completion, completion_logps


class FieldTests(unittest.TestCase):
    def test_format(self):
        for field in ("-016}", "-16}"):
            self.assertEqual(field_reward(field, "-16"), 1)
        for field in ("16", "16 or 17}", "16.0}", "16}}", "-}", "１６}"):
            self.assertEqual(field_reward(field, "16"), 0)

    def test_masks_and_replay(self):
        torch.manual_seed(7)
        cfg = Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            eos_token_id=29,
            pad_token_id=29,
        )
        cfg._attn_implementation = "eager"
        model = Qwen2ForCausalLM(cfg).eval()

        class Tok:
            eos_token_id = 29

            def encode(self, s, **kwargs):
                return ["0123456789-}".index(s)] if len(s) == 1 else [20, 21]

        tok = Tok()
        for greedy in (True, False):
            observations = []
            for ids in ([12, 14], [13, 18, 29]):
                p = torch.tensor([22, 23])
                a = torch.tensor(ids)
                old = completion_logps(model, p, a).detach()
                observations.append((p, Completion(a, old, "reasoning", ids[-1] != 29)))
            completed = finish(model, tok, observations, not greedy)
            for prompt, a in completed:
                self.assertRegex(a.field, r"^-?\d+}$")
                self.assertLessEqual(len(a.characters), ANSWER_CAP)
                self.assertEqual(len(a.ids), len(a.reasoning_ids) + len(a.characters))
                if not greedy:
                    logp = response_logps(model, prompt, a)
                    torch.testing.assert_close(logp, a.old_logps, atol=1e-5, rtol=1e-5)
                    (-logp.mean()).backward()
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in model.parameters()
                            if p.grad is not None
                        )
                    )
        scores = field_logits(torch.zeros(32), list(range(12)), 1, 10)
        self.assertTrue(torch.isneginf(scores[11]))
