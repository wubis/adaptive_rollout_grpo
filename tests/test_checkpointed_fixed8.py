from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from checkpointed_fixed8 import MemoryBackend
from smoke_fixed8 import Completion


class CheckpointedExecutionTests(unittest.TestCase):
    def test_input_length_changes_microbatch_but_keeps_eight_responses_and_cost(self):
        for length,expected in ((512,[8]),(513,[4,4]),(1025,[2,2,2,2])):
            with self.subTest(length=length),tempfile.TemporaryDirectory() as d:
                ledger=dict(path=str(Path(d)/'ledger.json'),limit=3072,generated_tokens=0,input_tokens=0,pending=None)
                counts=[]
                def sample(*args,**kw):
                    counts.append(kw['group_size'])
                    self.assertIsNotNone(ledger['pending'])
                    return torch.tensor([0,1]),[Completion(torch.tensor([2,3]),None,'',False)]*kw['group_size']
                with patch('smoke_fixed8.generate',side_effect=sample):
                    _,answers,inputs=MemoryBackend().collect(None,lambda s:{'input_ids':[0]*length},
                        {'problem':'toy'},{'answer_cap':384},ledger)
                self.assertEqual(counts,expected)
                self.assertEqual((len(answers),inputs,ledger['generated_tokens']),(8,16,16))
                self.assertIsNone(ledger['pending'])


if __name__=='__main__':unittest.main()
