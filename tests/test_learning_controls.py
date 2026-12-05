from copy import deepcopy
from types import SimpleNamespace
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from fixed8 import group_advantages
from smoke_fixed8 import Completion, completion_logps, generate, generate_greedy_batch, update_policy
from learning_controls import collected, compare_results


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(13, 3)
        self.head = torch.nn.Linear(3, 13)

    def forward(self, ids, use_cache=False, logits_to_keep=None):
        logits = self.head(self.embedding(ids))
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


def metrics():
    return dict(max_logprob_error=0., mixed_groups=1, loss=0., loss_tokens=0, clipped_tokens=0)


def groups_for(model, sizes):
    groups = []
    for q, count in enumerate(sizes):
        prompt = torch.tensor([q, 1])
        answers = []
        for i in range(count):
            ids = torch.tensor([(i+q+2) % 13] * (2+i % 3))
            answers.append(Completion(ids, completion_logps(model, prompt, ids).detach(), "", False))
        groups.append((prompt, answers, group_advantages([int(i % 3 == 0) for i in range(count)], group_size=count)))
    return groups


class LearningControlTests(unittest.TestCase):
    def test_distinct_prompt_greedy_batch_masks_padding_and_stops_at_eos(self):
        class Batch(dict):
            def to(self, device):
                return self
            def __getattr__(self, name):
                return self[name]
        class Tokenizer:
            padding_side, pad_token_id, eos_token_id = "right", 2, 2
            def __call__(self, texts, **kwargs):
                self.texts = texts
                assert self.padding_side == "left"
                return Batch(input_ids=torch.tensor([[2,0,1],[0,1,3]]), attention_mask=torch.tensor([[0,1,1],[1,1,1]]))
            def decode(self, row, **kwargs):
                return str(row)
        class Model:
            device = "cpu"
            generation_config = SimpleNamespace(eos_token_id=2)
            def generate(self, input_ids, attention_mask, generation_config, **kwargs):
                assert not generation_config.do_sample
                return SimpleNamespace(sequences=torch.tensor([[2,0,1,3,2,2],[0,1,3,4,3,2]]))
        tokenizer = Tokenizer()
        with patch.dict(sys.modules, transformers=SimpleNamespace(GenerationConfig=lambda **kw: SimpleNamespace(**kw))):
            results = generate_greedy_batch(Model(), tokenizer, ["short", "long"], 3)
        self.assertEqual(tokenizer.padding_side, "right")
        self.assertEqual([p.numel() for p,_ in results], [2,3])
        self.assertEqual([c.ids.numel() for _,c in results], [2,3])
        self.assertTrue(all(not c.truncated for _,c in results))

    def test_sampling_reserves_before_reveal_and_charges_actual_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = dict(path=str(Path(directory)/"ledger.json"), limit=80, generated_tokens=0, input_tokens=0, pending=None)
            def sample(*args, **kw):
                self.assertIsNotNone(ledger["pending"])
                return torch.tensor([1,2]), [Completion(torch.tensor([3,4]), None, "", False)]*kw["group_size"]
            with patch("smoke_fixed8.generate", side_effect=sample) as called:
                _, answers, inputs = collected(None, None, "synthetic", 8, 10, ledger, phase="training")
                self.assertEqual((called.call_count, len(answers), inputs, ledger["generated_tokens"]), (2,8,16,16))
                self.assertIsNone(ledger["pending"])
                with self.assertRaises(RuntimeError):
                    collected(None, None, "synthetic", 8, 10, ledger, phase="training")
                self.assertEqual(called.call_count, 2)

    def test_lost_response_keeps_outstanding_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = dict(path=str(Path(directory)/"ledger.json"), limit=80, generated_tokens=0, input_tokens=0, pending=None)
            with patch("smoke_fixed8.generate", side_effect=RuntimeError("lost response")):
                with self.assertRaises(RuntimeError):
                    collected(None, None, "synthetic", 4, 10, ledger, phase="training")
            self.assertEqual(ledger["pending"]["tokens"], 40)

    def test_decision_requires_support_actual_spend_and_paired_accuracy(self):
        protocol = dict(maximum_relative_spend_gap=.1, minimum_evaluation_questions=64,
            minimum_extra_correct_questions=4, one_sided_exact_p_limit=.025, maximum_training_time_ratio=1.1)
        baseline = [1]*32+[0]*32
        def arm(size, rewards, tokens=100):
            return dict(group_size=size, generated_tokens=tokens, training_seconds=1.,
                        evaluation=[dict(prompt_id=str(i), reward=r) for i,r in enumerate(rewards)])
        good = baseline.copy(); good[32:38] = [1]*6
        result = compare_results(baseline,[arm(8,baseline),arm(4,good)],protocol)[0]
        self.assertEqual(result["decision"], "hold_for_independent_scoring_and_replication")
        self.assertEqual(result["one_sided_exact_p"], 1/64)
        self.assertEqual(compare_results(baseline,[arm(8,baseline),arm(4,good,80)],protocol)[0]["decision"], "inconclusive")
        self.assertEqual(compare_results(baseline,[arm(8,baseline),arm(4,baseline)],protocol)[0]["decision"], "stop_development_candidate")
        self.assertEqual(compare_results([1]*64,[arm(8,baseline),arm(4,good)],protocol)[0]["decision"], "inconclusive")

    def test_advantages_match_known_population_values_at_each_size(self):
        for n in (4, 8, 16):
            actual = group_advantages([1]*(n//4) + [0]*(3*n//4), group_size=n)
            self.assertAlmostEqual(sum(actual), 0., places=12)
            self.assertAlmostEqual(actual[0], .75 / ((3/16)**.5 + 1e-6))
        for invalid in (True, 1, 0, 4.0):
            with self.assertRaises(ValueError):
                group_advantages([0]*4, group_size=invalid)

    def test_updates_equal_independent_prompt_mean_objective(self):
        for sizes in ([4, 4], [8, 8], [16], [4, 16]):
            with self.subTest(sizes=sizes):
                torch.manual_seed(19)
                model = TinyPolicy()
                reference = deepcopy(model)
                groups = groups_for(model, sizes)
                reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-6, weight_decay=0, foreach=False)
                objective = sum(
                    sum(-(completion_logps(reference, prompt, c.ids)-c.old_logps).exp().mean()*a
                        for c, a in zip(completions, advantages)) / len(completions)
                    for prompt, completions, advantages in groups
                ) / len(groups)
                objective.backward()
                reference_optimizer.step()
                observed = metrics()
                update_policy(model, groups, observed, group_size=sizes[0] if len(set(sizes)) == 1 else None)
                self.assertAlmostEqual(observed["loss"], objective.item(), places=6)
                self.assertEqual(observed["optimized_tokens"], sum(c.ids.numel() for _, cs, _ in groups for c in cs))
                for a, b in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=2e-6)
                    torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)

    def test_default_eight_path_equals_explicit_eight(self):
        torch.manual_seed(23)
        model = TinyPolicy()
        explicit = deepcopy(model)
        groups = groups_for(model, [8, 8])
        a, b = metrics(), metrics()
        update_policy(model, groups, a)
        update_policy(explicit, groups, b, group_size=8)
        self.assertEqual(a["loss"], b["loss"])
        for p, q in zip(model.parameters(), explicit.parameters()):
            self.assertTrue(torch.equal(p.grad, q.grad))
            self.assertTrue(torch.equal(p, q))

    def test_invalid_groups_fail_before_optimizer_mutation(self):
        model = TinyPolicy()
        before = deepcopy(model.state_dict())
        for groups in ([], groups_for(model, [4])):
            with self.assertRaises(ValueError):
                update_policy(model, groups, metrics())
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))

    def test_generation_requests_actual_count(self):
        class Batch(dict):
            def to(self, device):
                return self
            @property
            def input_ids(self):
                return self["input_ids"]
        class Tokenizer:
            pad_token_id, eos_token_id = 2, 2
            def __call__(self, text, return_tensors):
                return Batch(input_ids=torch.tensor([[0, 1]]))
            def decode(self, row, skip_special_tokens):
                return "answer"
        class Model:
            device = "cpu"
            generation_config = SimpleNamespace(eos_token_id=2)
            def generate(self, input_ids, generation_config, **kwargs):
                self.count = generation_config.num_return_sequences
                ids = torch.tensor([[0, 1, 3, 4]] * self.count)
                return SimpleNamespace(sequences=ids, scores=[torch.zeros(self.count, 5)]*2)
        with patch.dict(sys.modules, transformers=SimpleNamespace(GenerationConfig=lambda **kw: SimpleNamespace(**kw))):
            for n in (4, 8, 16):
                model = Model()
                _, answers = generate(model, Tokenizer(), "Synthetic", 2, sample=True, group_size=n)
                self.assertEqual((model.count, len(answers)), (n, n))
                self.assertTrue(all(a.ids.numel() == 2 for a in answers))


if __name__ == "__main__":
    unittest.main()
