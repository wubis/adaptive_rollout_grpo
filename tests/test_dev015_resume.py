"""Exercise the study runner's clean-boundary resume and spent-prefix guard on CPU."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
from learning_controls import save, sha
from research import run_dev015 as runner


class StudyResumeTests(unittest.TestCase):
    def test_clean_checkpoint_reproduces_terminal_parameters_and_dirty_prefix_is_rejected(self):
        with TemporaryDirectory() as tmp, ExitStack() as patches:
            root=Path(tmp)
            data={role:[dict(prompt_id=f'{role}{i}',problem=f'{role} problem {i}',gold_answer='2',level='3')
                        for i in range(n)] for role,n in [('train',12),('evaluation',1)]}
            digest=lambda text:hashlib.sha256(text.encode()).hexdigest()
            manifest={role:[dict(prompt_id=r['prompt_id'],problem_sha256=digest(r['problem']),
                                 gold_sha256=digest('2'),level='3') for r in rows] for role,rows in data.items()}
            mf=root/'manifest.json';save(mf,manifest);df=root/'data.json';save(df,data)
            sf=root/'spec.json';save(sf,dict(seeds=[1],arms=['adaptive'],manifest_sha256=sha(mf),
                order_seed_offset=1,max_generated_per_arm=7000,targets=[3200,6400],answer_cap=384,
                eval_batch=16,max_seconds_per_arm=100))
            patches.enter_context(patch.object(runner,'SPEC',sf))
            patches.enter_context(patch.object(runner,'MANIFEST',mf))
            patches.enter_context(patch.object(runner,'subprocess',Mock(check_output=Mock(return_value='test-source'))))
            patches.enter_context(patch.object(torch.cuda,'reset_peak_memory_stats'))
            patches.enter_context(patch.object(torch.cuda,'max_memory_allocated',return_value=0))

            def policy(seed):
                torch.manual_seed(seed)
                model=torch.nn.Linear(2,1)
                return Mock(resources=lambda:{'device':'cpu'}),model,None,torch.optim.AdamW(model.parameters(),lr=.01)

            def spend(ledger,tokens):
                ledger['generated_tokens']+=tokens;ledger['input_tokens']+=1
                save(ledger['path'],{k:v for k,v in ledger.items() if k!='path'})

            def train(ctx,rows,arm,seed,step,cap,ledger,log,decision):
                _,model,_,optimizer=ctx
                x=torch.randn(2);optimizer.zero_grad();model(x).sum().backward();optimizer.step()
                cost=min(cap,100)*16;spend(ledger,cost);log.write(f'update {step} {rows[0]["prompt_id"]}\n')
                return dict(generated=cost,optimized=cost)

            def evaluate(ctx,rows,step,cap,batch,ledger,log):
                spend(ledger,1);log.write(f'eval {step}\n')
                return dict(rewards=[0],generated=1,seconds=0)

            patches.enter_context(patch.object(runner,'policy',policy))
            patches.enter_context(patch.object(runner,'evaluate',evaluate))
            patches.enter_context(patch.object(runner,'train',train))
            full=root/'full';baseline=runner.run(df,1,'adaptive',full)
            resumed=root/'resumed'
            def interrupt_at_two(ctx,rows,arm,seed,step,*args):
                if step==2:raise InterruptedError('clean boundary')
                return train(ctx,rows,arm,seed,step,*args)
            with patch.object(runner,'train',interrupt_at_two),self.assertRaises(InterruptedError):
                runner.run(df,1,'adaptive',resumed)
            original=(resumed/'draws.jsonl').read_bytes()
            with (resumed/'draws.jsonl').open('a') as log:log.write('uncheckpointed spend')
            with self.assertRaisesRegex(ValueError,'rewind'):
                runner.run(df,1,'adaptive',resumed,resume=True)
            # Restore the exact synthetic fixture to test the successful branch.
            (resumed/'draws.jsonl').write_bytes(original)
            result=runner.run(df,1,'adaptive',resumed,resume=True)
            self.assertEqual(result['adapter'],baseline['adapter'])
            self.assertEqual(result['train_tokens'],6400)
            self.assertEqual(result['evaluations'],baseline['evaluations'])
            self.assertEqual((resumed/'draws.jsonl').read_bytes(),(full/'draws.jsonl').read_bytes())

    def test_posthoc_effective_lora_weight_norm_matches_materialized_update(self):
        from research.dev015_policy_sensitivity import effective_norm
        torch.manual_seed(197)
        a=torch.randn(3,7,dtype=torch.float64);b=torch.randn(5,3,dtype=torch.float64)
        weights={'layer.lora_A.default.weight':a,'layer.lora_B.default.weight':b}
        self.assertAlmostEqual(effective_norm(weights),(2*b@a).norm().item(),places=12)
