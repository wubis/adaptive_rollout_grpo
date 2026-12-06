import unittest
import torch
from fixed8 import group_advantages
from methods.gradient_disagreement import combine, mse_reduction, priority


class FullGradientTests(unittest.TestCase):
    def test_nested_normalization_and_actual_score_derivative(self):
        torch.manual_seed(83)
        logits=torch.randn(8,5,dtype=torch.float64,requires_grad=True)
        samples=torch.arange(8)%5
        logp=logits.log_softmax(-1)[torch.arange(8),samples]
        lengths=torch.arange(1,9)
        rewards=[0,0,0,0,1,0,1,1]
        gradients=[torch.autograd.grad(v,logits,retain_graph=True)[0].flatten() for v in logp/lengths]
        for n in [2,4,8]:
            a=group_advantages(rewards[:n],group_size=n)
            objective=sum((logp[i]-logp[i].detach()).exp()*a[i]/lengths[i] for i in range(n))/n
            expected=torch.autograd.grad(objective,logits,retain_graph=True)[0]
            torch.testing.assert_close(combine(gradients[:n],rewards[:n]),expected.flatten())
        self.assertEqual(combine(gradients[:4],rewards[:4]).abs().sum(),0)

    def test_reference_cancellation_and_history_interface(self):
        a,b,r=torch.tensor([0.,1.]),torch.tensor([2.,.5]),torch.tensor([.4,1.])
        expected=((a.double()-r).square()-(b.double()-r).square()).sum().item()
        self.assertAlmostEqual(mse_reduction(a,b,r),expected)
        self.assertEqual(priority(a,a,100),0)
        self.assertAlmostEqual(priority(a,b,2),4.25/4)
        with self.assertRaises(ValueError):priority(a,b,0)
