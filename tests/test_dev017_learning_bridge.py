from copy import deepcopy
import os
os.environ['USE_TF'] = '0'
import unittest

import torch

from fixed8 import group_advantages
from learning_controls import init_metrics
from methods.allocation_bridge import ObservedBlock, collect_update
from methods.probe_reuse import collect_groups
from research.dev017_cpu_validation import DiagnosticLedger
from smoke_fixed8 import completion_logps, update_policy
from test_learning_controls import TinyPolicy, groups_for


class LearnerBridgeTests(unittest.TestCase):
    def fixture(self, model):
        groups = groups_for(model, (12, 12))
        labels = [(0, 1, 0, 1) + (0, 1) * 4, (0,) * 4 + (0, 1) * 4]
        def counted(slot, phase, block, count):
            start = 0 if phase == 'probe' else 4 + block * 4
            prompt, answers, _ = groups[slot]
            kept = tuple(answers[start:start + count])
            return ObservedBlock(prompt, kept, labels[slot][start:start + count],
                                 tuple(c.ids.numel() for c in kept))
        return counted

    def test_all_three_legacy_arms_identical_groups_gradients_and_adam_update(self):
        for arm, old in (('fixed8', 'fixed8'), ('uniform', 'adaptive'), ('random', 'random')):
            torch.manual_seed(17017)
            model = TinyPolicy(); reference = deepcopy(model)
            counted = self.fixture(model)
            old_groups, old_rewards = collect_groups(old, 0,
                lambda slot, phase, block: (lambda x: (x.prompt, list(x.completions), list(x.rewards)))(
                    counted(slot, phase, block, 4)), lambda labels, counts: None)
            result = collect_update(arm, 2, (0,), counted, DiagnosticLedger(16 * 4),
                                    lambda c, p: None, cap=4)
            self.assertEqual(tuple(tuple(r) for r in old_rewards), result.rewards)
            for (p, draws, adv), (q, other, expected) in zip(result.groups, old_groups):
                self.assertIs(p, q)
                self.assertEqual([id(c) for c in draws], [id(c) for c in other])
                self.assertEqual(adv, expected)
            a, b = init_metrics(), init_metrics()
            a['mixed_groups'] = b['mixed_groups'] = 2
            update_policy(model, result.groups, a, group_size=None)
            update_policy(reference, old_groups, b, group_size=None)
            self.assertEqual({k: v for k, v in a.items() if k != 'update_seconds'},
                             {k: v for k, v in b.items() if k != 'update_seconds'})
            for p, q in zip(model.parameters(), reference.parameters()):
                self.assertTrue(torch.equal(p.grad, q.grad))
                self.assertTrue(torch.equal(p, q))

    def test_arbitrary_coba_counts_use_same_equal_prompt_token_mean_objective(self):
        torch.manual_seed(17101)
        model = TinyPolicy(); reference = deepcopy(model)
        # Two identical mixed probes produce the official wrapper's 9/7 split.
        base = self.fixture(model)
        def collect(slot, phase, block, count):
            result = base(slot, phase, block, count)
            labels = (0, 1, 0, 1) if phase == 'probe' else result.rewards
            return ObservedBlock(result.prompt, result.completions, labels, result.lengths)
        result = collect_update('coba', 2, (0,), collect, DiagnosticLedger(64), lambda c, p: None, cap=4)
        self.assertEqual(result.plan.final_counts, (9, 7))
        metrics = init_metrics(); metrics['mixed_groups'] = 2
        update_policy(model, result.groups, metrics, group_size=None)
        # At the same behavior policy ratio=1; compare an independent batched sum
        # of per-response token means, rather than copying the microbatch loop.
        prompt_losses = []
        for prompt, answers, advantages in result.groups:
            prompt_losses.append(torch.stack([
                -(completion_logps(reference, prompt, c.ids) - c.old_logps).exp().mean() * a
                for c, a in zip(answers, advantages)
            ]).mean())
        torch.stack(prompt_losses).mean().backward()
        for p, q in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-7, rtol=2e-6)
        self.assertEqual(metrics['optimized_tokens'], result.generated_tokens)


if __name__ == '__main__':
    unittest.main()
