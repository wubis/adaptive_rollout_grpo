import unittest
from types import SimpleNamespace

import torch

from research.requalification.optimize import optimize_collection


class MultiPassTest(unittest.TestCase):
    def test_behavior_parity_before_all_updates_and_frozen_ratios_after(self):
        model = torch.nn.Linear(1, 2, bias=False)
        torch.nn.init.zeros_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=2.)

        def logps(policy, prompt, draw):
            return policy(prompt).log_softmax(-1)[draw.ids]

        groups = []
        for _ in range(2):
            p = torch.ones(1)
            draws = [SimpleNamespace(ids=torch.tensor([action]*length)) for action,length in [(0,1),(1,2)]]
            for draw in draws:
                draw.old_logps = logps(model,p,draw).detach().clone()
            groups.append((p,draws,[1.,-1.]))
        old = groups[-1][1][-1].old_logps
        old.add_(1)
        with self.assertRaisesRegex(ValueError,"parity"):
            optimize_collection(model,optimizer,groups,prompts_per_minibatch=1,epochs=2,seed=4,response_logps=logps)
        self.assertEqual(model.weight.abs().sum().item(),0.)
        old.sub_(1)
        report = optimize_collection(model,optimizer,groups,prompts_per_minibatch=1,epochs=2,seed=4,response_logps=logps)
        self.assertEqual((report["generated"],report["optimized"],len(report["updates"])),(6,12,4))
        self.assertGreater(model.weight[0].item(),model.weight[1].item())
        self.assertEqual(report["updates"][0]["clipping_fraction"],0.)
        self.assertGreater(report["updates"][1]["clipping_fraction"],0.)
