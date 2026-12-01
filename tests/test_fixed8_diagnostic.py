from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from test_warmup_fixed8 import ToyBackend, config
import fixed8_diagnostic as diagnostic
from learning_controls import save


class DiagnosticTests(unittest.TestCase):
    def test_representative_preflight_uses_original_update_and_charges_twenty_answers(self):
        import torch
        threads=torch.get_num_threads();torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as d:
                data=config();inputs=dict(training=data['training'][:2],validation=data['validation'][:4])
                result=diagnostic.preflight(data,inputs,Path(d)/'preflight',
                    diagnostic.warmup.read(diagnostic.PROTOCOL),ToyBackend())
                ledger=diagnostic.warmup.read(Path(d)/'preflight/ledger.json')
                self.assertEqual(result['status'],'passed')
                self.assertEqual(result['generated_tokens'],result['update']['optimized_tokens']+8)
                self.assertEqual(result['input_tokens'],40)
                self.assertIsNone(ledger['pending'])
                self.assertEqual(len((Path(d)/'preflight/rollouts.jsonl').read_text().splitlines()),20)
                self.assertFalse(result['can_claim_accuracy'])
        finally:torch.set_num_threads(threads)

    def test_partial_spend_and_unknown_reservations_remain_inconclusive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'preflight').mkdir();(root/'training').mkdir()
            save(root/'preflight/ledger.json',dict(generated_tokens=100,pending=None))
            save(root/'training/ledger.json',dict(generated_tokens=200,pending={'tokens':384}))
            p=diagnostic.warmup.read(diagnostic.PROTOCOL)
            result=diagnostic.summarize(root,p,42,'timeout')
            self.assertEqual(result['conservative_generated_upper_bound'],684)
            self.assertEqual(result['status'],'inconclusive')
            self.assertFalse(result['can_promote_allocator'])
            self.assertFalse(result['can_claim_mathematical_accuracy_improvement'])
            p=deepcopy(p);p['maximum_generated_tokens_including_preflight']=683
            with self.assertRaisesRegex(ValueError,'envelope exceeded'):diagnostic.summarize(root,p,42)

    def test_even_completed_positive_recorded_signal_cannot_claim_accuracy(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'training').mkdir()
            save(root/'training/ledger.json',dict(generated_tokens=100,pending=None))
            save(root/'training/state.json',dict(status='completed',step=20,updates=[dict(optimizer_steps=1,
                generated_tokens=2,optimized_tokens=2,mixed_groups=1)]*20,
                evaluations={'0':dict(tokens=20,rewards=[1]*32+[0]*32),
                    '10':dict(tokens=20,rewards=[1]*36+[0]*28),'20':dict(tokens=20,rewards=[1]*38+[0]*26)},
                primary={'decision':'hold_for_independent_scoring_and_replication'}))
            result=diagnostic.summarize(root,diagnostic.warmup.read(diagnostic.PROTOCOL),1)
            self.assertFalse(result['can_claim_mathematical_accuracy_improvement'])
            self.assertEqual(result['status'],'completed')
            self.assertEqual(result['evaluation_correct'],{'0':32,'10':36,'20':38})


if __name__=='__main__':unittest.main()
