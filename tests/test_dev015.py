import os
os.environ['USE_TF']='0'
from copy import deepcopy
import itertools
import random
import unittest
import torch
from methods.probe_reuse import collect_groups, extensions, step_cap
from fixed8 import group_advantages
from learning_controls import init_metrics
from smoke_fixed8 import update_policy
from test_learning_controls import TinyPolicy, groups_for
from research.run_dev015 import verify_rows


class ProbeReuseTests(unittest.TestCase):
    def test_all_activation_patterns_and_random_direction(self):
        for a,b in itertools.product(itertools.product((0,1),repeat=4),repeat=2):
            uniform=[len(set(v))==1 for v in (a,b)]
            self.assertEqual(extensions('fixed8',[a,b],0),(4,4))
            for coin in range(2):
                activated=uniform[0]!=uniform[1]
                self.assertEqual(extensions('adaptive',[a,b],coin),
                                 ((8,0) if uniform[0] else (0,8)) if activated else (4,4))
                self.assertEqual(extensions('random',[a,b],coin),
                                 ((8,0) if coin==0 else (0,8)) if activated else (4,4))

    def test_all_original_draws_survive_and_future_rewards_cannot_choose(self):
        for flags in itertools.product((False, True),repeat=2):
            for arm in ('fixed8','adaptive','random'):
                for future in (0,1):
                    events=[];created=[];decisions=[]
                    def collect(slot,phase,block):
                        events.append(phase)
                        draws=[object() for _ in range(4)];created.extend(draws)
                        rewards=([0,1,0,1] if flags[slot] else [0]*4) if phase=='probe' else [future]*4
                        return slot,draws,rewards
                    def decide(labels,sizes):
                        self.assertEqual(events,['probe','probe'])
                        decisions.append(sizes)
                    groups,rewards=collect_groups(arm,0,collect,decide)
                    self.assertCountEqual(created,[c for _,answers,_ in groups for c in answers])
                    self.assertEqual(len(created),16)
                    self.assertEqual([len(g[1]) for g in groups],[4+n for n in decisions[0]])
                    for (_,_,advantages),r in zip(groups,rewards):
                        self.assertEqual(advantages,group_advantages(r,group_size=len(r)))

    def test_fixed8_parity_and_variable_prompt_weighting(self):
        for sizes in ([8,8],[4,12],[12,4]):
            torch.manual_seed(17);model=TinyPolicy();reference=deepcopy(model)
            groups=groups_for(model,sizes)
            a,b=init_metrics(),init_metrics();a['mixed_groups']=b['mixed_groups']=2
            update_policy(model,groups,a,group_size=None)
            if sizes==[8,8]:
                update_policy(reference,groups,b)
                self.assertEqual({k:v for k,v in a.items() if k!="update_seconds"},
                                 {k:v for k,v in b.items() if k!="update_seconds"})
            else:
                from smoke_fixed8 import completion_logps
                loss=sum(sum(-((completion_logps(reference,p,c.ids)-c.old_logps).exp().mean())*v
                          for c,v in zip(cs,adv))/len(cs) for p,cs,adv in groups)/len(groups)
                loss.backward()
            for p,q in zip(model.parameters(),reference.parameters()):
                torch.testing.assert_close(p.grad,q.grad,atol=2e-7,rtol=2e-6)

    def test_actual_spend_reserves_entire_update_and_matches_checkpoints(self):
        for seed in range(25):
            rng=random.Random(seed);spent=0
            for target in (30000,60000,90000):
                while (cap:=step_cap(spent,target)):
                    self.assertLessEqual(spent+16*cap,target)
                    spent+=sum(rng.randint(1,cap) for _ in range(16))
                self.assertLessEqual(target-spent,target//200)

    def test_evaluation_overlap_fails_before_policy_load(self):
        import hashlib
        row=dict(prompt_id='p',gold_answer='1',problem='x',level='3')
        seal=dict(prompt_id='p',problem_sha256=hashlib.sha256(b'x').hexdigest(),
                  gold_sha256=hashlib.sha256(b'1').hexdigest(),level='3')
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            verify_rows({k:[row] for k in ('train','evaluation')},{k:[seal] for k in ('train','evaluation')})
