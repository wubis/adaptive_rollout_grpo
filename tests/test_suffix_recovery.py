"""CPU checks for paired views, fresh manifests and history-only replay."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import subprocess
import zipfile

import suffix_recovery as recovery


@dataclass
class FakeGrade:
    reward: int
    status: str
    answer: str | None = None
    source: str | None = None


class SuffixRecoveryTests(unittest.TestCase):
    def plan(self):
        base=recovery.read_json(recovery.ROOT/'replay_feasibility.json')
        ids,problems=recovery.exclusions()
        prompts=[dict(prompt_id=f'math-algebra-train-{10000+i}',problem=f'Fresh problem {i}',
                      gold_answer='1',level=f'Level {i//4+1}') for i in range(20)]
        value={key:base[key] for key in ['dataset','dataset_revision','dataset_file','dataset_sha256']}
        value.update(version=recovery.VERSION,development_only=True,model_id=recovery.MODEL_ID,
            model_revision=recovery.MODEL_REVISION,dtype='float32',attention='eager',
            split_seed=recovery.SPLIT_SEED,rollout_seed=recovery.ROLLOUT_SEED,
            sampling={'do_sample':True,'num_return_sequences':8,**recovery.SAMPLING},
            short_cap=384,long_cap=1024,samples_per_prompt=8,max_generated_tokens=163840,
            collection_wall_seconds=3600,additional_token_ceiling=1536,spend_comparability_gap=384,
            min_eligible_all_fail_questions=5,min_spend_comparable_all_fail_questions=5,
            min_extra_recovery_groups=2,min_relative_recovery_yield_gain=0.1,
            max_all_eligible_yield_loss=0.1,advancement_requires_scorer_audit=True,
            verifier='final-answer-v2',
            verifier_sha256=recovery.sha256(recovery.ROOT/'verifier_v2.py'),
            verifier_dependency_sha256=recovery.sha256(recovery.ROOT/'verifier.py'),
            source_sha256={name:recovery.sha256(recovery.ROOT/name) for name in ['suffix_recovery.py','fixed8.py','smoke_fixed8.py']},
            excluded_ids=sorted(ids),excluded_normalized_problems=sorted(problems),prompts=prompts,caveats=[])
        return value

    def view(self,tokens=384,*,reward=0,truncated=True,status='unparseable'):
        return dict(generated_tokens=tokens,reward=reward,truncated=truncated,verifier_status=status)

    def test_eos_at_short_boundary_is_complete_and_charged(self):
        for length in [1,383,384,385,1024]:
            ids=[10]*(length-1)+[2]
            short,long=recovery.paired_views(ids,lambda x:str(x),[2])
            self.assertEqual(long['generated_tokens'],length)
            self.assertFalse(long['truncated'])
            self.assertEqual(short['truncated'],length>384)
            self.assertEqual(short['generated_tokens'],min(length,384))
            self.assertEqual(short['token_ids'],ids[:384])
        short,long=recovery.paired_views([10]*1024,lambda x:str(x),[2])
        self.assertTrue(short['truncated']); self.assertTrue(long['truncated'])
        with self.assertRaises(ValueError):
            recovery.paired_views([10]*300,lambda x:str(x),[2])

    def test_padding_after_eos_is_not_charged(self):
        short,long=recovery.paired_views([10,2,2,2],str,[2])
        self.assertEqual(short['token_ids'],[10,2])
        self.assertEqual(long['generated_tokens'],2)

    def test_fresh_selection_balanced_deterministic_and_duplicate_free(self):
        rows=[dict(problem=f'Question {i}',solution=r'Answer \boxed{1}',level=f'Level {i//10+1}') for i in range(50)]
        rows[1]['problem']=' Question  0 '  # Normalized duplicate of an excluded text.
        selected,sizes=recovery.select_prompts(rows,{'math-algebra-train-0'},{'question 0'},lambda gold:[gold])
        again,_=recovery.select_prompts(rows,{'math-algebra-train-0'},{'question 0'},lambda gold:[gold])
        self.assertEqual(selected,again)
        self.assertEqual(len(selected),20)
        self.assertTrue(all(sum(p['level']==f'Level {i}' for p in selected)==4 for i in range(1,6)))
        self.assertNotIn('math-algebra-train-1',{p['prompt_id'] for p in selected})
        self.assertEqual(sizes['Level 1'],8)

    def test_plan_rejects_reserved_ids_text_and_changed_limits(self):
        valid=self.plan(); recovery.check_plan(valid)
        for change in ['id','text','budget','scorer']:
            plan=deepcopy(valid)
            if change=='id': plan['prompts'][0]['prompt_id']=plan['excluded_ids'][0]
            if change=='text': plan['prompts'][0]['problem']=plan['excluded_normalized_problems'][0]
            if change=='budget': plan['max_generated_tokens']+=1
            if change=='scorer': plan['verifier_sha256']='wrong'
            with self.assertRaises(ValueError): recovery.check_plan(plan)

    def test_policy_reserves_before_reveal_and_never_uses_unselected_suffixes(self):
        prefix=[self.view() for _ in range(4)]
        calls=[]
        def reveal(index):
            calls.append(index)
            return self.view(1024,truncated=True)
        result=recovery.simulate_policy(prefix,reveal,'extend')
        self.assertEqual(calls,[0,1])
        self.assertEqual(result['extra_tokens'],1280)
        self.assertEqual(result['unused_tokens'],256)
        for action in result['actions']:
            self.assertLessEqual(action['tokens_before']+action['reserved_tokens'],1536)
        calls.clear()
        first=deepcopy(prefix); first[0]['truncated']=False; first[0]['generated_tokens']=100
        recovery.simulate_policy(first,reveal,'extend')
        self.assertEqual(calls,[1,2])
        calls.clear()
        result=recovery.simulate_policy(prefix,lambda i:(calls.append(i) or self.view()),'restart')
        self.assertEqual(calls,[4,5,6,7])
        self.assertEqual(result['extra_tokens'],1536)

    def test_policy_stops_after_first_mixed_return_and_charges_actual_tokens(self):
        prefix=[self.view() for _ in range(4)]
        calls=[]
        result=recovery.simulate_policy(prefix,lambda i:(calls.append(i) or self.view(400,reward=1,truncated=False,status='correct')),'extend')
        self.assertEqual(calls,[0])
        self.assertEqual(result['extra_tokens'],16)
        self.assertEqual(result['stop_reason'],'mixed')
        self.assertTrue(result['mixed'])
        self.assertEqual(prefix,[self.view() for _ in range(4)])

    def test_initially_mixed_state_never_reveals_future(self):
        prefix=[self.view(reward=1,status='correct'),self.view(status='incorrect'),self.view(),self.view()]
        def forbidden(index): raise AssertionError('Future read')
        result=recovery.simulate_policy(prefix,forbidden,'extend')
        self.assertEqual(result['extra_tokens'],0)
        self.assertTrue(result['parsed_contrast'])

    def test_collection_preserves_paired_tokens_and_full_charge(self):
        plan=self.plan(); seeds=[]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); recovery.write_new(out/'config.json',plan)
            def generate(problem,cap): return [[10]*383+[2]]*8
            def grade(text,problem,gold,truncated): return FakeGrade(1,'correct','1','boxed')
            result=recovery.collect_core(plan,out,generate,str,grade,seeds.append,[2])
            self.assertEqual(result['generated_tokens'],20*8*384)
            self.assertEqual(result['saved_completions'],160)
            self.assertEqual(result['charged_tokens_upper_bound'],result['generated_tokens'])
            self.assertEqual(seeds,list(range(2309,2329)))
            loaded,rows,_=recovery.load_pairs(out)
            self.assertEqual(len(rows),160)
            self.assertTrue(all(r['short']['token_ids']==r['long']['token_ids'] for r in rows))
            analysis=recovery.analyze(out)
            self.assertEqual(analysis['actual_collection_tokens'],20*8*384)
            self.assertEqual(analysis['support_status'],'inconclusive_too_few_eligible_all_fail_questions')
            with self.assertRaises(FileExistsError):
                recovery.collect_core(plan,out,generate,str,grade,seeds.append,[2])

    def test_generation_failure_keeps_conservative_unknown_batch_charge(self):
        plan=self.plan()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); recovery.write_new(out/'config.json',plan)
            def fail(problem,cap): raise RuntimeError('Interrupted inference')
            with self.assertRaises(RuntimeError):
                recovery.collect_core(plan,out,fail,str,None,lambda seed:None,[2])
            metrics=recovery.read_json(out/'collection.json')
            self.assertEqual(metrics['generated_tokens'],0)
            self.assertEqual(metrics['charged_tokens_upper_bound'],8192)
            self.assertEqual(metrics['status'],'failed')
            with self.assertRaises(ValueError): recovery.load_pairs(out)

    def test_all_correct_losses_are_descriptive_and_never_primary_rescues(self):
        plan=self.plan()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); recovery.write_new(out/'config.json',plan)
            def grade(text,problem,gold,truncated):
                return FakeGrade(int(text=='384'),'correct' if text=='384' else 'incorrect','1','boxed')
            recovery.collect_core(plan,out,lambda p,c:[[10]*399+[2]]*8,
                                  lambda ids:str(len(ids)),grade,lambda seed:None,[2])
            analysis=recovery.analyze(out)
            self.assertEqual(analysis['strata']['all_correct']['eligible']['questions'],20)
            self.assertEqual(analysis['strata']['all_fail']['eligible']['questions'],0)
            extension=analysis['strata']['all_correct']['eligible']['extend']
            self.assertEqual(extension['all_correct_groups_became_mixed'],20)
            self.assertEqual(extension['correct_to_incorrect_extension_actions'],20)
            self.assertEqual(extension['correct_answer_recovery_groups'],0)
            self.assertEqual(analysis['gate']['decision'],'inconclusive_too_few_eligible_all_fail_questions')

    def test_grading_failure_charges_all_returned_generation(self):
        plan=self.plan()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); recovery.write_new(out/'config.json',plan)
            def fail(*args): raise RuntimeError('Grading failed')
            with self.assertRaises(RuntimeError):
                recovery.collect_core(plan,out,lambda p,c:[[10,2]]*8,str,fail,lambda seed:None,[2])
            metrics=recovery.read_json(out/'collection.json')
            self.assertEqual(metrics['generated_tokens'],16)
            self.assertEqual(metrics['charged_tokens_upper_bound'],16)
            self.assertEqual(metrics['saved_completions'],0)
            self.assertEqual((out/'rollouts.jsonl').read_text(),'')

    def test_supervisor_kills_timed_out_worker_and_archives_inflight_reserve(self):
        plan=self.plan()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'; out.mkdir()
            recovery.write_new(out/'config.json',plan)
            recovery.write_new(out/'preparation.json',dict(config_sha256=recovery.sha256(out/'config.json')))
            process=Mock()
            process.wait.side_effect=[subprocess.TimeoutExpired('worker',3600),0]
            def launch(*args,**kwargs):
                recovery._snapshot(out,dict(status='running',generated_tokens=123,
                    inflight_reservation_tokens=8192,saved_completions=8,completed_prompts=1))
                (out/'rollouts.jsonl').write_text('preserved partial output\n')
                return process
            with patch.object(recovery.subprocess,'Popen',side_effect=launch):
                with self.assertRaises(RuntimeError): recovery.collect_supervised(out/'config.json',out)
            process.kill.assert_called_once()
            self.assertEqual(process.wait.call_args_list[0].kwargs['timeout'],3600)
            metrics=recovery.read_json(out/'collection.json')
            self.assertEqual(metrics['charged_tokens_upper_bound'],8315)
            self.assertEqual(metrics['status'],'failed')
            with zipfile.ZipFile(Path(tmp)/'run.zip') as archive:
                self.assertEqual(archive.read('run/rollouts.jsonl'),b'preserved partial output\n')
            with self.assertRaises(FileExistsError): recovery.collect_supervised(out/'config.json',out)

    def gate_stats(self,n,extend_groups,extend_tokens,restart_groups,restart_tokens):
        return dict(questions=n,extend=dict(correct_answer_recovery_groups=extend_groups,extra_tokens=extend_tokens),
                    restart=dict(correct_answer_recovery_groups=restart_groups,extra_tokens=restart_tokens))

    def test_gate_requires_both_eligible_and_matched_spend_support(self):
        plan=self.plan()
        too_few=self.gate_stats(4,3,100,0,100)
        result=recovery.efficacy_gate(too_few,too_few,plan)
        self.assertEqual(result['decision'],'inconclusive_too_few_eligible_all_fail_questions')
        eligible=self.gate_stats(6,4,300,1,300)
        comparable=self.gate_stats(4,3,100,0,100)
        result=recovery.efficacy_gate(eligible,comparable,plan)
        self.assertEqual(result['decision'],'inconclusive_too_few_spend_comparable_all_fail_questions')
        self.assertFalse(result['directional_development_gate_passed'])

    def test_gate_requires_group_count_and_extra_token_yield_improvement(self):
        plan=self.plan()
        # A large rate increase alone fails when only one extra group is found.
        stats=self.gate_stats(5,2,100,1,1000)
        result=recovery.efficacy_gate(stats,stats,plan)
        self.assertEqual(result['decision'],'stop_fixed_extension_rule')
        self.assertTrue(result['checks']['comparable_relative_yield'])
        self.assertFalse(result['checks']['additional_recovered_groups'])
        # Two extra groups do not help if they require much more actual work.
        stats=self.gate_stats(5,4,4000,2,500)
        result=recovery.efficacy_gate(stats,stats,plan)
        self.assertTrue(result['checks']['additional_recovered_groups'])
        self.assertFalse(result['checks']['comparable_relative_yield'])

    def test_gate_zero_baseline_requires_two_groups_and_still_requires_audit(self):
        plan=self.plan()
        stats=self.gate_stats(5,2,1000,0,1000)
        result=recovery.efficacy_gate(stats,stats,plan)
        self.assertTrue(result['directional_development_gate_passed'])
        self.assertEqual(result['decision'],'hold_for_scorer_audit')
        self.assertEqual(result['scorer_audit_status'],'not_assessed')
        self.assertTrue(result['advancement_requires_scorer_audit'])
        self.assertEqual(result['comparable_recovery']['restart_yield_per_1000'],0)

    def test_gate_rejects_material_reversal_on_all_eligible_questions(self):
        plan=self.plan()
        subset=self.gate_stats(5,4,1000,2,1000)
        all_eligible=self.gate_stats(10,4,10000,5,5000)
        result=recovery.efficacy_gate(all_eligible,subset,plan)
        self.assertTrue(result['checks']['comparable_relative_yield'])
        self.assertFalse(result['checks']['all_eligible_yield_preserved'])
        self.assertEqual(result['decision'],'stop_fixed_extension_rule')

    def test_gate_uses_exact_ten_percent_margin_without_display_rounding(self):
        plan=self.plan()
        stats=self.gate_stats(12,12,12000,10,11000)
        self.assertTrue(recovery.efficacy_gate(stats,stats,plan)['directional_development_gate_passed'])
        stats['extend']['extra_tokens']+=1
        self.assertFalse(recovery.efficacy_gate(stats,stats,plan)['checks']['comparable_relative_yield'])


if __name__=='__main__': unittest.main()
