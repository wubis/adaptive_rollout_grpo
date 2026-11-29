import copy
from fractions import Fraction
import json
from math import comb
from pathlib import Path
from random import Random
import tempfile
import unittest

from batch_allocation_replay import fit_costs, screen, simulate_batch, write_report
from methods.batch_uncertainty import ARMS, ObservedGroup, select


def fixture(size=10):
    cache, rows = {}, {}
    for i in range(size):
        pid = f'p{i:02}'
        rewards = ([1]*4 if i % 2 else [0,1,0,1]) + [i%2,1,0,1]*2 + [0,1,i%2,1]
        length = 10 - i%3
        cache[pid] = tuple((length, r) for r in rewards)
        rows[pid] = [dict(reward=r, generated_tokens=length, truncated=length==10,
            verifier_status='correct' if r else 'incorrect') for r in rewards]
    return cache, rows


class BatchAllocationTests(unittest.TestCase):
    def test_expected_reduction_matches_exact_predictive_enumeration(self):
        # Independent Beta-binomial enumeration checks the mathematical objective.
        for n, successes in ((4,0),(4,2),(8,7),(12,6)):
            g=ObservedGroup('p',0,n,successes,n)
            a,b=successes+1,n-successes+1
            def rising(x,k):
                out=1
                for j in range(k): out*=x+j
                return out
            expected=Fraction()
            probabilities=[]
            for k in range(5):
                prob=Fraction(comb(4,k)*rising(a,k)*rising(b,4-k),rising(a+b,4))
                probabilities.append(prob)
                future=ObservedGroup('p',0,n+4,successes+k,n+4)
                expected+=prob*future.variance
            self.assertEqual(sum(probabilities),1)
            self.assertEqual(g.variance-expected,g.expected_reduction)

    def test_uniform_samples_remain_uncertain_and_complements_are_symmetric(self):
        fail=ObservedGroup('fail',0,4,0,4)
        success=ObservedGroup('success',1,4,4,4)
        mixed=ObservedGroup('mixed',2,4,2,4)
        self.assertGreater(fail.expected_reduction,0)
        self.assertEqual(fail.expected_reduction,success.expected_reduction)
        self.assertGreater(mixed.expected_reduction,fail.expected_reduction)
        self.assertEqual(fail.mean,Fraction(1,6))

    def test_cost_normalization_is_a_separate_ablation(self):
        a=ObservedGroup('a',0,4,2,40)
        b=ObservedGroup('b',1,8,4,80)
        costs={'4':dict(tokens=100,observations=1),'8':dict(tokens=10,observations=1)}
        self.assertEqual(select([a,b],costs,'uncertainty',Random(1)).prompt_id,'b')
        self.assertEqual(select([a,b],costs,'uncertainty_no_cost',Random(1)).prompt_id,'a')

    def test_probe_feasibility_is_checked_before_reading_any_cache(self):
        calls=[]
        with self.assertRaises(ValueError):
            simulate_batch(['a','b'],lambda *args:calls.append(args),{},
                cap=10,budget=79,arm='uncertainty')
        self.assertEqual(calls,[])
        full=lambda pid,start: ((10,1),)*4
        run=simulate_batch(['a','b'],full,{},cap=10,budget=100,arm='round_robin')
        self.assertEqual(run['generated_tokens'],80)
        self.assertEqual(run['stop_reason'],'reservation')
        self.assertEqual([g['count'] for g in run['groups']],[4,4])

    def test_all_arms_share_probe_and_account_for_every_revealed_token(self):
        cache,_=fixture()
        costs=fit_costs(cache,10)
        probes=[]
        for arm in ARMS:
            calls=[]
            def reveal(pid,start):
                calls.append((pid,start))
                self.assertLess(start,12)
                return cache[pid][start:start+4]
            run=simulate_batch(list(cache),reveal,costs,cap=10,budget=800,arm=arm)
            probes.append(calls[:10])
            self.assertLessEqual(run['generated_tokens'],800)
            self.assertEqual(sum(a['tokens'] for a in run['actions']),run['generated_tokens'])
            self.assertEqual(sum(g['tokens'] for g in run['groups']),run['generated_tokens'])
            for a in run['actions']:
                self.assertLessEqual(a['tokens_before']+a['reserved_tokens'],800)
                self.assertEqual(a['tokens_after']-a['tokens_before'],a['tokens'])
            self.assertTrue(all(g['count'] <= (8 if arm=='fixed8_reference' else 12) for g in run['groups']))
            if arm=='fixed8_reference':
                self.assertTrue(all(g['count']==8 for g in run['groups']))
        self.assertTrue(all(p==probes[0] for p in probes))

    def test_unrevealed_optional_costs_and_rewards_cannot_change_first_extra(self):
        cache,_=fixture()
        costs=fit_costs(cache,10)
        changed={pid:values[:4]+((1,1),)*12 for pid,values in cache.items()}
        runs=[]
        for data in (cache,changed):
            run=simulate_batch(list(data),lambda pid,start:data[pid][start:start+4],costs,
                cap=10,budget=800,arm='uncertainty')
            runs.append(run)
        first=lambda r:next(a for a in r['actions'] if a['phase']=='extra')['prompt_id']
        self.assertEqual(first(runs[0]),first(runs[1]))

    def test_hidden_target_changes_cannot_change_fits_or_any_dispatch(self):
        cache,rows=fixture()
        original=screen(cache,rows,cap=10,folds=2,seeds=(53,))
        changed={pid:values[:12]+tuple((t,1-r) for t,r in values[12:]) for pid,values in cache.items()}
        revised=copy.deepcopy(rows)
        for pid in revised:
            for row in revised[pid][12:]:
                row['reward']=1-row['reward']
                row['verifier_status']='correct' if row['reward'] else 'incorrect'
        other=screen(changed,revised,cap=10,folds=2,seeds=(53,))
        for f,g in zip(original['folds'],other['folds']):
            self.assertEqual(f['pooled_chunk_costs'],g['pooled_chunk_costs'])
            self.assertFalse(set(f['train_ids']) & set(f['evaluation_ids']))
            for arm in ARMS:
                self.assertEqual(f['trials'][0]['runs'][arm]['actions'],g['trials'][0]['runs'][arm]['actions'])
        self.assertNotEqual(original['summary'],other['summary'])

    def test_evaluation_costs_do_not_enter_its_fit(self):
        cache,rows=fixture()
        original=screen(cache,rows,cap=10,folds=2,seeds=(53,))
        changed=dict(cache)
        for pid in original['folds'][0]['evaluation_ids']:
            changed[pid]=tuple((10,r) for t,r in cache[pid])
        other=screen(changed,rows,cap=10,folds=2,seeds=(53,))
        self.assertEqual(original['folds'][0]['pooled_chunk_costs'],other['folds'][0]['pooled_chunk_costs'])

    def test_fixed_seed_and_create_only_reports(self):
        cache,rows=fixture()
        a=screen(cache,rows,cap=10,folds=2,seeds=(53,))
        self.assertEqual(a,screen(cache,rows,cap=10,folds=2,seeds=(53,)))
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'run'
            write_report(a,output)
            self.assertEqual(json.loads((output/'report.json').read_text()),a)
            self.assertIn('not GRPO training',(output/'summary.md').read_text())
            with self.assertRaises(FileExistsError): write_report(a,output)

    def test_bad_revealed_data_are_rejected(self):
        for chunk in (((0,1),)*4,((11,1),)*4,((10,2),)*4,((10,True),)*4,((10,1),)*3):
            with self.assertRaises(ValueError):
                simulate_batch(['p'],lambda pid,start:chunk,{},cap=10,budget=80,arm='random')


if __name__=='__main__':
    unittest.main()
