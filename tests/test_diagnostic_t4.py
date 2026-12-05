from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from smoke_fixed8 import Completion
from fixed8_diagnostic_t4 import BatchedBackend,CachedBackend,forecast,cached_forecast


class T4Tests(unittest.TestCase):
    def test_eight_response_batch_reserves_before_sampling_and_charges_actual(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=dict(path=str(Path(d)/'ledger.json'),limit=3072,generated_tokens=0,input_tokens=0,pending=None)
            def generate(*args,**kwargs):
                self.assertEqual(kwargs['group_size'],8);self.assertEqual(ledger['pending']['tokens'],3072)
                return torch.tensor([0,1]),[Completion(torch.tensor([2,3]),None,'',False)]*8
            with patch('smoke_fixed8.generate',side_effect=generate) as sampled:
                _,answers,inputs=BatchedBackend().collect(None,None,{'problem':'toy'},{'answer_cap':384},ledger)
            self.assertEqual((sampled.call_count,len(answers),inputs,ledger['generated_tokens']),(1,8,16,16))
            self.assertIsNone(ledger['pending'])

    def test_lost_batch_keeps_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=dict(path=str(Path(d)/'ledger.json'),limit=1536,generated_tokens=0,input_tokens=0,pending=None)
            with patch('smoke_fixed8.generate',side_effect=RuntimeError('lost')):
                with self.assertRaises(RuntimeError):BatchedBackend().collect(None,None,{'problem':'toy'},{'answer_cap':192},ledger)
            self.assertEqual(ledger['pending']['tokens'],1536)

    def test_forecast_uses_fixed_twenty_updates_and_all_three_evaluations(self):
        prior=dict(update=dict(update_seconds=10,generated_tokens=6144),evaluation_batch_seconds=20)
        probe=dict(generation_seconds=10,maximum_response_tokens=192,load_seconds=20)
        self.assertEqual(forecast(prior,probe),(20+20*(40+10)+48*20)*1.15+90)

    def test_cached_model_is_loaded_once_and_rejects_another_initial_seed(self):
        backend=CachedBackend();model=object()
        with patch('warmup_fixed8.Backend.load',return_value=(model,None)) as load:
            self.assertIs(backend.load(83)[0],model)
            self.assertIs(backend.load(83)[0],model)
            self.assertEqual(load.call_count,1)
            with self.assertRaises(ValueError):backend.load(84)

    def test_cached_forecast_keeps_twenty_updates_and_all_evaluations(self):
        prior=dict(update=dict(update_seconds=10,generated_tokens=6144))
        earlier=dict(generation_seconds=10,maximum_response_tokens=192)
        greedy=dict(generation_seconds=2,maximum_response_tokens=48,load_seconds=999)
        self.assertEqual(cached_forecast(prior,earlier,greedy),(20*50+24*16)*1.15+90)

    def test_warmup_uses_configured_evaluation_batch_without_reducing_questions(self):
        from test_warmup_fixed8 import ToyBackend,config
        import warmup_fixed8
        class Observed(ToyBackend):
            def evaluate(self,model,tokenizer,rows,settings,ledger):
                sizes.append(len(rows))
                return super().evaluate(model,tokenizer,rows,settings,ledger)
        data=config();data['warmup']['evaluation_batch_size']=8;sizes=[]
        with tempfile.TemporaryDirectory() as d:
            state=warmup_fixed8.train_loop(data,Path(d)/'run',{},Observed(),pause_after=0)
        self.assertEqual(sizes,[8]*8)
        self.assertEqual(len(state['evaluations']['0']['rewards']),64)


if __name__=='__main__':unittest.main()
