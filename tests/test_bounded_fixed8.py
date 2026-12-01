from copy import deepcopy
import unittest
from test_warmup_fixed8 import config
from bounded_fixed8 import settings


class BoundedTests(unittest.TestCase):
    def test_prior_spend_reduces_allowance_without_reducing_support_or_updates(self):
        p=dict(maximum_generated_tokens_including_preflight=196608,carry_generated_tokens=7440,
            maximum_supervised_seconds_including_preflight=3600,carry_supervised_seconds=298.94937991600045)
        original=config();result=settings(original,p)
        self.assertEqual(result['warmup']['maximum_generated_tokens'],189168)
        self.assertAlmostEqual(result['warmup']['worker_wall_seconds'],3301.050620084)
        self.assertEqual((len(result['training']),len(result['validation']),result['warmup']['optimizer_updates_target']),(40,64,20))
        self.assertEqual(result['warmup']['gates'],original['warmup']['gates'])
        self.assertEqual(result['warmup']['evaluation_batch_size'],4)
        self.assertEqual(original['warmup']['maximum_generated_tokens'],196608)
        small=deepcopy(original);small['validation'].pop()
        with self.assertRaises(ValueError):settings(small,p)


if __name__=='__main__':unittest.main()
