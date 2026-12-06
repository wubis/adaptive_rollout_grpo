from copy import deepcopy
import unittest
import torch

from fixed8 import group_advantages
from research.run_dev014 import gradients
from smoke_fixed8 import update_policy
from test_learning_controls import TinyPolicy,groups_for,metrics


class ScoreGradientIntegrationTests(unittest.TestCase):
    def test_real_runner_matches_both_existing_group_updates_before_adam(self):
        torch.manual_seed(704)
        model=TinyPolicy().eval();prompt,answers,_=groups_for(model,[8])[0]
        rewards=[i%2 for i in range(8)]
        result,error=gradients(model,prompt,answers,rewards,tuple(model.parameters()),also_four=True)
        self.assertEqual(error,0);self.assertFalse(model.training)
        for n in (4,8):
            learner=deepcopy(model)
            group=(prompt,answers[:n],group_advantages(rewards[:n],group_size=n))
            update_policy(learner,[group],metrics(),group_size=n)
            full=-torch.cat([param.grad.detach().flatten() for param in learner.parameters()])
            torch.testing.assert_close(result[n],full,rtol=1e-5,atol=1e-7)

    def test_bad_behavior_log_prob_is_rejected_before_measurement(self):
        model=TinyPolicy().eval();prompt,answers,_=groups_for(model,[2])[0]
        answers[0].old_logps=answers[0].old_logps+0.02
        with self.assertRaisesRegex(RuntimeError,'discrepancy'):
            gradients(model,prompt,answers,[0,1],tuple(model.parameters()))
        self.assertFalse(model.training)
