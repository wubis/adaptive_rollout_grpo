from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
from time import time
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import patch

import torch

from learning_controls import save
from smoke_fixed8 import Completion, completion_logps, update_policy
from training_checkpoint import load_checkpoint, save_checkpoint
import warmup_fixed8 as warmup


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(13, 3)
        self.head = torch.nn.Linear(3, 13)

    def forward(self, ids, use_cache=False, logits_to_keep=None):
        return SimpleNamespace(logits=self.head(self.embedding(ids))[:, -logits_to_keep:])


class ToyBackend:
    """CPU trajectories exercise the real loss, optimizer and persisted RNG."""
    def load(self, seed):
        torch.manual_seed(seed)
        self.model = TinyPolicy()
        return self.model, None

    def optimizer(self, model, settings):
        self.optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, foreach=False)
        return self.optim

    def resources(self):
        return dict(gpu=None, synthetic=True)

    def peak_memory(self):
        return 0

    def charge(self, ledger, count, cap, prompt_tokens, produce):
        if ledger['generated_tokens'] + count*cap > ledger['limit']:
            raise RuntimeError('Insufficient reservation')
        ledger['pending'] = dict(tokens=count*cap)
        save(ledger['path'], {k:v for k,v in ledger.items() if k!='path'})
        answers = produce()
        ledger['generated_tokens'] += sum(a.ids.numel() for a in answers)
        ledger['input_tokens'] += count*prompt_tokens
        ledger['pending'] = None
        save(ledger['path'], {k:v for k,v in ledger.items() if k!='path'})
        return answers

    def collect(self, model, tokenizer, row, settings, ledger):
        prompt = torch.tensor([int(row['prompt_id']) % 13, 1])
        def produce():
            answers=[]
            for _ in range(8):
                ids = torch.randint(0,13,(2+random.randrange(3),))
                answers.append(Completion(ids, completion_logps(model,prompt,ids).detach(), str(ids[0].item()%2), False))
            return answers
        answers=self.charge(ledger,8,settings['answer_cap'],2,produce)
        return prompt,answers,16

    def evaluate(self, model, tokenizer, rows, settings, ledger):
        # Greedy toy outputs are deterministic and consume no sampling RNG.
        prompt=torch.tensor([0,1])
        answers=self.charge(ledger,len(rows),settings['answer_cap'],2,
            lambda:[Completion(torch.tensor([2,3]),None,str(int(r['prompt_id'])%2),False) for r in rows])
        return [(prompt,a) for a in answers]

    def grade(self,row,answers):
        return [SimpleNamespace(reward=int(a.text),status='correct' if a.text=='1' else 'incorrect') for a in answers]

    def update(self,model,groups,metrics,optimizer):
        update_policy(model,groups,metrics,optimizer=optimizer,require_mixed=False)


def config():
    settings=warmup.read(warmup.PROTOCOL)['warmup']
    return dict(warmup=settings,training=[dict(prompt_id=str(i),problem='toy') for i in range(40)],
                validation=[dict(prompt_id=str(100+i),problem='toy') for i in range(64)])


def frozen_fixture(root):
    """Public tests synthesize inputs; real prompts/audit artifacts are unnecessary."""
    import hashlib
    data=config()
    data.update(experiment='DEV-008',version='dev008-warmup-design-v1',
                excluded_ids=['old'],protocol_sha256=warmup.sha(warmup.PROTOCOL))
    for split in ('training','validation'):
        for row in data[split]:
            row.update(problem='Synthetic problem '+row['prompt_id'],gold_answer='1')
    path=root/'config.json';save(path,data)
    manifest=dict(config_sha256=warmup.sha(path),splits={split:[dict(prompt_id=r['prompt_id'],
        problem_sha256=hashlib.sha256(r['problem'].encode()).hexdigest(),
        gold_sha256=hashlib.sha256(r['gold_answer'].encode()).hexdigest()) for r in data[split]]
        for split in ('training','validation')})
    save(root/'manifest.json',manifest)
    return path,root/'manifest.json'


class WarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (warmup.ROOT/'artifacts').mkdir(exist_ok=True)
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def assert_nested_equal(self, a, b):
        if isinstance(a,torch.Tensor):
            self.assertTrue(torch.equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for key in a:self.assert_nested_equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.assert_nested_equal(x,y)
        else:self.assertEqual(a,b)

    def test_twenty_updates_match_clean_ten_update_resume_bitwise(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identity={'source':'synthetic'}
            continuous=ToyBackend()
            a=warmup.train_loop(config(),root/'continuous',identity,continuous)
            rng=torch.get_rng_state().clone();python_rng=random.getstate()
            first=ToyBackend()
            paused=warmup.train_loop(config(),root/'resumed',identity,first,pause_after=10)
            self.assertEqual((paused['step'],paused['status']),(10,'paused'))
            # Reloading deliberately consumes RNG; the checkpoint must restore it.
            resumed=ToyBackend()
            b=warmup.train_loop(config(),root/'resumed',identity,resumed,
                resume=root/'resumed/checkpoints/step-010')
            self.assertEqual((b['status'],b['step'],b['cursor']),('completed',20,40))
            self.assert_nested_equal(continuous.model.state_dict(),resumed.model.state_dict())
            self.assert_nested_equal(continuous.optim.state_dict(),resumed.optim.state_dict())
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            self.assertEqual(random.getstate(),python_rng)
            self.assertEqual(a['ledger'],b['ledger'])
            self.assertEqual(a['primary'],b['primary'])
            for result in (a,b):
                self.assertEqual(set(result['evaluations']),{'0','10','20'})
                self.assertTrue(all(len(e['rewards'])==64 for e in result['evaluations'].values()))
                self.assertEqual(sum(u['optimized_tokens'] for u in result['updates'])+384,
                                 result['ledger']['generated_tokens'])
            for step in (0,10,20):
                self.assertTrue((root/f'resumed/checkpoints/step-{step:03d}/manifest.json').exists())
            self.assertEqual((root/'continuous/rollouts.jsonl').read_bytes(),
                             (root/'resumed/rollouts.jsonl').read_bytes())
            self.assertGreaterEqual(b['elapsed_seconds'],paused['elapsed_seconds'])

    def test_resume_refuses_spend_log_or_progress_after_checkpoint(self):
        for mutation in ('ledger','log','progress','pending','not_paused'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as d:
                out=Path(d)/'run'
                warmup.train_loop(config(),out,{},ToyBackend(),pause_after=0)
                if mutation in ('ledger','pending'):
                    ledger=warmup.read(out/'ledger.json')
                    if mutation=='ledger':ledger['generated_tokens']+=1
                    else:ledger['pending']={'tokens':384}
                    save(out/'ledger.json',ledger)
                elif mutation=='log':
                    with (out/'rollouts.jsonl').open('a') as f:f.write('{}\n')
                else:
                    state=warmup.read(out/'state.json')
                    if mutation=='progress':state['cursor']=2
                    else:state['status']='failed'
                    save(out/'state.json',state)
                with self.assertRaises(ValueError):
                    warmup.train_loop(config(),out,{},ToyBackend(),resume=out/'checkpoints/step-000')

    def test_checkpoint_refuses_tampering_source_drift_and_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);log=root/'responses';log.write_text('')
            model=TinyPolicy();optim=torch.optim.AdamW(model.parameters())
            state=dict(step=0,ledger={'pending':None})
            save_checkpoint(root/'checkpoint',model,optim,state,{'version':1},log)
            with self.assertRaises(FileExistsError):
                save_checkpoint(root/'checkpoint',model,optim,state,{'version':1},log)
            with self.assertRaisesRegex(ValueError,'identity'):
                load_checkpoint(root/'checkpoint',model,optim,{'version':2})
            manifest=warmup.read(root/'checkpoint/manifest.json');manifest['torch_version']='other'
            save(root/'checkpoint/manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'PyTorch'):
                load_checkpoint(root/'checkpoint',model,optim,{'version':1})
            manifest['torch_version']=str(torch.__version__);save(root/'checkpoint/manifest.json',manifest)
            (root/'checkpoint/weights.pt').write_bytes(b'tampered')
            before=deepcopy(model.state_dict())
            with self.assertRaisesRegex(ValueError,'file identity'):
                load_checkpoint(root/'checkpoint',model,optim,{'version':1})
            self.assert_nested_equal(before,model.state_dict())

    def test_resume_rejects_changed_runtime_profile(self):
        class ChangedBackend(ToyBackend):
            def resources(self):return dict(gpu='different',synthetic=True)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            warmup.train_loop(config(),out,{},ToyBackend(),pause_after=0)
            with self.assertRaisesRegex(ValueError,'device profile'):
                warmup.train_loop(config(),out,{},ChangedBackend(),resume=out/'checkpoints/step-000')

    def test_per_update_recovery_snapshots_do_not_change_training(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plain=ToyBackend();safe=ToyBackend()
            warmup.train_loop(config(),root/'plain',{},plain)
            data=config();data['warmup'].update(checkpoint_steps=list(range(21)),export_snapshots=True)
            state=warmup.train_loop(data,root/'safe',{},safe)
            self.assert_nested_equal(plain.model.state_dict(),safe.model.state_dict())
            self.assert_nested_equal(plain.optim.state_dict(),safe.optim.state_dict())
            self.assertEqual(state['last_snapshot'],20)
            for step in range(21):
                path=root/'safe'/f'step-{step:03d}.snapshot.zip'
                self.assertEqual(path.with_suffix('.zip.sha256').read_text().strip(),warmup.sha(path))
                with zipfile.ZipFile(path) as z:
                    manifest=json.loads(z.read(f'checkpoints/step-{step:03d}/manifest.json'))
                    import hashlib
                    self.assertEqual(hashlib.sha256(z.read('rollouts.jsonl')).hexdigest(),manifest['rollout_sha256'])

    def test_primary_checkpoint_is_twenty_with_frozen_support_and_margin(self):
        settings=config()['warmup'];base=[1]*32+[0]*32;good=base.copy();good[32:38]=[1]*6
        state=dict(step=20,evaluations={str(k):{'rewards':v} for k,v in [(0,base),(10,[1]*64),(20,base)]})
        self.assertEqual(warmup.primary_decision(state,settings)['decision'],'stop_this_warmup_configuration')
        state['evaluations']['20']['rewards']=good
        result=warmup.primary_decision(state,settings)
        self.assertEqual(result['decision'],'hold_for_independent_scoring_and_replication')
        self.assertEqual(result['one_sided_exact_p'],1/64)
        self.assertFalse(result['can_promote_allocator'])
        state['evaluations']['20']['rewards']=good[:-1]
        self.assertEqual(warmup.primary_decision(state,settings)['decision'],'inconclusive')
        state['evaluations']['0']['rewards']=[1]*64
        self.assertEqual(warmup.primary_decision(state,settings)['decision'],'inconclusive')

    def test_frozen_config_validates_and_missing_audit_cannot_enable_gpu(self):
        with tempfile.TemporaryDirectory(dir=warmup.ROOT/'artifacts') as d:
            root=Path(d);path,manifest=frozen_fixture(root)
            with patch.object(warmup,'MANIFEST',manifest),patch('research.audit_learning_scores.check_seal'):
                self.assertEqual(len(warmup.validate_config(path)['training']),40)
                result=warmup.prepare_execution(path,root/'missing-audit',root/'plan')
                self.assertFalse(result['ready_for_gpu'])
                self.assertGreaterEqual(len(result['reasons']),2)
                self.assertEqual(warmup.sha(root/'plan/design-config.json'),warmup.sha(path))
                with self.assertRaisesRegex(ValueError,'not ready'):
                    warmup.execute(root/'plan',root/'run')
                altered=warmup.read(path);altered['validation'][0]['prompt_id']='0'
                save(path,altered)
                with self.assertRaisesRegex(ValueError,'mismatch'):warmup.validate_config(path)

    def test_failure_keeps_generated_spend_and_disallows_automatic_resume(self):
        class FailedBackend(ToyBackend):
            def update(self,*args):raise RuntimeError('synthetic update failure')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            with self.assertRaisesRegex(RuntimeError,'synthetic'):
                warmup.train_loop(config(),out,{},FailedBackend())
            state=warmup.read(out/'state.json')
            self.assertEqual(state['status'],'failed')
            self.assertGreater(state['ledger']['generated_tokens'],128)
            with self.assertRaisesRegex(ValueError,'paused'):
                warmup.train_loop(config(),out,{},ToyBackend(),resume=out/'checkpoints/step-000')

    def test_readiness_requires_independent_audit_and_fresh_compatible_resource_evidence(self):
        # Synthetic fixture only; declarations are never manufactured for real packets.
        with tempfile.TemporaryDirectory(dir=warmup.ROOT/'artifacts') as d:
            root=Path(d);audit=root/'audit';audit.mkdir()
            report=dict(decision='eligible_for_next_protocol_review_only',metrics={'independently_attested':True})
            save(audit/'diagnostic-report.json',report)
            frozen,manifest=frozen_fixture(root)
            resource=dict(status='passed',cuda_available=True,observed_at_unix=time(),
                profile=config()['warmup']['profile'],source_sha256={n:warmup.sha(warmup.ROOT/n) for n in warmup.SOURCES},
                device_memory_bytes=16*1024**3,available_compute_units=1,estimated_total_worker_seconds=3200)
            with patch.object(warmup,'MANIFEST',manifest),patch('research.audit_learning_scores.check_seal'):
                for i,field in enumerate(('observed_at_unix','source_sha256','estimated_total_worker_seconds')):
                    stale=deepcopy(resource)
                    stale[field]={'observed_at_unix':time()-1801,'source_sha256':{},'estimated_total_worker_seconds':3601}[field]
                    save(root/'resource.json',stale)
                    self.assertFalse(warmup.prepare_execution(frozen,audit,root/f'blocked-{i}',root/'resource.json')['ready_for_gpu'])
                save(root/'resource.json',resource)
                self.assertTrue(warmup.prepare_execution(frozen,audit,root/'passed',root/'resource.json')['ready_for_gpu'])
                warmup.execution_inputs(root/'passed')
                plan=warmup.read(root/'passed/execution-plan.json');plan['resource_observed_at_unix']=time()-1801
                save(root/'passed/execution-plan.json',plan)
                with self.assertRaisesRegex(ValueError,'current resource'):
                    warmup.execution_inputs(root/'passed')

    def test_parent_timeout_preserves_pending_token_reservation(self):
        import subprocess
        with tempfile.TemporaryDirectory(dir=warmup.ROOT/'artifacts') as d:
            root=Path(d);out=root/'run';out.mkdir()
            ledger=dict(limit=196608,generated_tokens=10,input_tokens=2,pending={'tokens':384})
            save(out/'ledger.json',ledger)
            save(out/'state.json',dict(status='running',elapsed_seconds=12,ledger=ledger))
            process=SimpleNamespace(returncode=-9,kill=lambda:None)
            calls=[]
            def wait(**kw):
                calls.append(kw)
                if 'timeout' in kw:raise subprocess.TimeoutExpired('synthetic',kw['timeout'])
                return -9
            process.wait=wait
            with patch.object(warmup,'execution_inputs',return_value=(dict(warmup=config()['warmup']),config())),\
                    patch.object(warmup.subprocess,'Popen',return_value=process):
                with self.assertRaisesRegex(RuntimeError,'partial ledger'):
                    warmup.execute(root/'plan',out,resume=out/'checkpoints/step-000')
            self.assertEqual(calls[0]['timeout'],3588)
            self.assertEqual(warmup.read(out/'ledger.json'),ledger)
            self.assertGreaterEqual(warmup.read(out/'state.json')['elapsed_seconds'],12)


if __name__=='__main__':unittest.main()
