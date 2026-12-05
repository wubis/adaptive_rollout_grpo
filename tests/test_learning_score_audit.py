from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from research import audit_learning_scores as audit
from research.prepare_learning_signal import select


def records():
    rows=[]
    for q in range(4):
        for checkpoint in ('initial','4','8','16'):
            missed=q==0 and checkpoint=='4'
            rows.append(dict(prompt_id=f'p{q}',problem=f'Compute {q}+1.',gold_answer=str(q+1),
                checkpoint=checkpoint,completion=f'The result equals {q+1}.' if missed else f'Final answer: {q+1}',
                truncated=False,reward=0 if missed else 1,status='unparseable' if missed else 'correct'))
    return rows


def settings():
    return dict(random_question_seed=8813,random_question_count=2,packet_shuffle_seed=8821)


class LearningAuditTests(unittest.TestCase):
    def fixture(self, parent):
        out=Path(parent)/'audit'
        (out/'review').mkdir(parents=True); (out/'sealed').mkdir()
        cases,keys,counts=audit.packets(records(),settings())
        packet=out/'review/extraction-packet.json'
        audit.write_new(packet,dict(stage='extraction',cases=cases))
        (out/'review/extraction-packet.md').write_text(audit.readable_packet(cases),encoding='utf-8')
        audit.write_new(out/'sealed/reference-key.json',keys)
        (out/'review/instructions.md').write_text('Synthetic review fixture')
        audit.write_new(out/'seal.json',dict(source_sha256={p:audit.digest(audit.ROOT/p) for p in audit.SOURCES},
            packet_sha256=audit.digest(packet),key_sha256=audit.digest(out/'sealed/reference-key.json'),counts=counts))
        data=audit.template('extraction',audit.digest(packet),cases)
        data.update(status='locked',reviewer_id='synthetic-reviewer',annotation_origin='independent_human',
                    independence_attested=True,blinding_attested=True)
        for row in data['rows']:
            row.update(answer=keys[row['case_id']]['gold_answer'],extraction_state='complete_answer',
                       uncertain=False,rationale='Synthetic declared truth for workflow test')
        path=out/'synthetic-extraction.json'
        audit.write_new(path,data)
        return out,path,cases,keys

    def gold_judgments(self,out):
        data=audit.read(out/'review/gold-judgments-template.json')
        data.update(status='locked',reviewer_id='synthetic-reviewer',annotation_origin='independent_human',
                    independence_attested=True,blinding_attested=True)
        for r in data['rows']:
            r.update(verdict='correct',reference_disputed=False,uncertain=False,rationale='Synthetic comparison')
        path=out/'synthetic-gold.json'
        audit.write_new(path,data)
        return path

    def test_selection_deduplicates_without_revealing_scores_or_reasons(self):
        cases,keys,counts=audit.packets(records(),settings())
        self.assertLess(counts['unique_views'],counts['source_views'])
        self.assertTrue(any(v['primary_critical'] for v in keys.values()))
        self.assertTrue(all(set(c)=={'case_id','problem','completion','truncated'} for c in cases))
        self.assertEqual((cases,keys,counts),audit.packets(records(),settings()))
        for key in keys.values():
            if key['prompt_id']=='p0':
                self.assertTrue(key['primary_critical'])

    def test_duplicate_and_missing_checkpoints_are_rejected(self):
        rows=records()
        for invalid in (rows+[rows[0]],rows[:-1]):
            with self.assertRaises(ValueError): audit.packets(invalid,settings())

    def test_no_annotations_are_invented_by_template(self):
        cases,_,_=audit.packets(records(),settings())
        data=audit.template('extraction','hash',cases)
        self.assertEqual(data['status'],'draft')
        self.assertEqual(data['annotation_origin'],'')
        self.assertIsNone(data['independence_attested'])
        self.assertTrue(all(r['answer'] is None and r['uncertain'] is None for r in data['rows']))

    def test_readable_packet_keeps_embedded_fences_inside_response_text(self):
        cases=[dict(case_id='case-001',problem='Question',completion='Example ```code``` then answer',truncated=True)]
        text=audit.readable_packet(cases)
        self.assertIn('````text\nExample ```code``` then answer\n````',text)
        self.assertNotIn('gold_answer',text)
        self.assertNotIn('checkpoint',text)

    def test_gold_is_unavailable_before_lock_and_scores_stay_hidden_after_release(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,_,_=self.fixture(parent)
            with self.assertRaises(FileNotFoundError): audit.reveal_gold(out)
            audit.lock_extraction(out,path)
            with self.assertRaises(FileExistsError): audit.lock_extraction(out,path)
            audit.reveal_gold(out)
            gold=audit.read(out/'review/gold-packet.json')
            self.assertTrue(all('gold_answer' in c for c in gold['cases']))
            self.assertTrue(all(not ({'reward','checkpoint','selection_reasons','status'} & set(c)) for c in gold['cases']))
            with zipfile.ZipFile(out/'gold-review-bundle.zip') as z:
                self.assertEqual(set(z.namelist()),{'gold-packet.json','gold-judgments-template.json','instructions.md'})

    def test_incomplete_or_ambiguous_unlocked_judgments_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,cases,_=self.fixture(parent)
            data=audit.read(path)
            data['rows'].pop()
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):audit.lock_extraction(out,path)
            data['rows']=audit.template('extraction',audit.digest(out/'review/extraction-packet.json'),cases)['rows']
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):audit.lock_extraction(out,path)

    def test_report_finds_false_misses_without_modifying_recorded_rewards(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,_,_=self.fixture(parent)
            before=audit.digest(out/'sealed/reference-key.json')
            audit.lock_extraction(out,path);audit.reveal_gold(out)
            result=audit.report(out,self.gold_judgments(out))
            self.assertEqual(result['metrics']['missed_correct'],1)
            self.assertEqual(result['metrics']['unparseable_complete_correct'],1)
            self.assertEqual(result['decision'],'inconclusive')
            self.assertFalse(result['can_execute_gpu'])
            self.assertFalse(result['historical_results_changed'])
            self.assertEqual(before,audit.digest(out/'sealed/reference-key.json'))

    def test_null_rationales_and_nontext_reviewer_ids_cannot_be_locked(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,_,_=self.fixture(parent)
            original=audit.read(path)
            for field in ('rationale','reviewer_id'):
                data=deepcopy(original)
                if field=='rationale':data['rows'][0]['rationale']=None
                else:data['reviewer_id']={'id':'invalid'}
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):audit.lock_extraction(out,path)

    def test_absent_answer_cannot_silently_become_an_explicit_incorrect_answer(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,_,_=self.fixture(parent)
            extraction=audit.read(path)
            case_id=extraction['rows'][0]['case_id']
            extraction['rows'][0].update(answer=None,extraction_state='unfinished_reasoning')
            path.write_text(json.dumps(extraction))
            audit.lock_extraction(out,path);audit.reveal_gold(out)
            gold=self.gold_judgments(out)
            data=audit.read(gold)
            next(r for r in data['rows'] if r['case_id']==case_id)['verdict']='incorrect'
            gold.write_text(json.dumps(data))
            with self.assertRaises(ValueError):audit.report(out,gold)

    def test_later_edit_of_extraction_lock_is_detected(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,_,_=self.fixture(parent)
            audit.lock_extraction(out,path);audit.reveal_gold(out)
            gold=self.gold_judgments(out)
            lock=out/'sealed/extraction-lock.json'
            data=audit.read(lock);data['judgments']['reviewer_id']='changed'
            lock.write_text(json.dumps(data))
            with self.assertRaises(ValueError):audit.report(out,gold)

    def test_readable_packet_edit_is_detected_before_any_lock_or_gold_release(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,_,_=self.fixture(parent)
            (out/'review/extraction-packet.md').write_text('Changed response text')
            with self.assertRaises(ValueError):audit.lock_extraction(out,path)
            self.assertFalse((out/'sealed/extraction-lock.json').exists())
            self.assertFalse((out/'review/gold-packet.json').exists())

    def test_edited_gold_reference_cannot_be_rebound_to_a_new_packet_hash(self):
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,path,_,_=self.fixture(parent)
            audit.lock_extraction(out,path);audit.reveal_gold(out)
            gold=self.gold_judgments(out)
            packet=out/'review/gold-packet.json'
            data=audit.read(packet);data['cases'][0]['gold_answer']='modified'
            packet.write_text(json.dumps(data))
            judgments=audit.read(gold);judgments['packet_sha256']=audit.digest(packet)
            gold.write_text(json.dumps(judgments))
            with self.assertRaises(ValueError):audit.report(out,gold)

    def test_readiness_gates_never_promote_automatic_or_incomplete_annotations(self):
        gates=audit.read(audit.PROTOCOL)['audit']['gates']
        good=dict(independently_attested=True,questions=16,clear_views=40,clear_fraction=1.,
                  unresolved_critical_views=0,false_credits=0,missed_correct=0)
        self.assertEqual(audit.assess(good,gates),'eligible_for_next_protocol_review_only')
        self.assertEqual(audit.assess(dict(good,independently_attested=False),gates),'preliminary_only')
        for changes in (dict(clear_views=31),dict(clear_fraction=.89),dict(unresolved_critical_views=1)):
            self.assertEqual(audit.assess(dict(good,**changes),gates),'inconclusive')
        for changes in (dict(false_credits=1),dict(missed_correct=1)):
            self.assertEqual(audit.assess(dict(good,**changes),gates),'hold_for_separate_scorer_validation')

    def test_output_escape_and_incomplete_source_seals_are_rejected(self):
        with self.assertRaises(ValueError):audit.artifact(audit.ROOT/'research/raw-audit.json')
        with tempfile.TemporaryDirectory(dir=audit.ROOT/'artifacts') as parent:
            out,_,_,_=self.fixture(parent)
            seal=audit.read(out/'seal.json');seal['source_sha256'].pop('verifier.py')
            (out/'seal.json').write_text(json.dumps(seal))
            with self.assertRaises(ValueError):audit.check_seal(out)

    def test_fresh_warmup_selection_excludes_ids_text_duplicates_and_cross_split_overlap(self):
        rows=[dict(problem=f'Problem {i}',solution=f'\\boxed{{{i+1}}}',level=f'Level {3+i//6}') for i in range(18)]
        rows[1]['problem']=rows[0]['problem'].upper()+'  '
        cfg=dict(split_seed=5713,evaluation_level_counts={str(i):1 for i in (3,4,5)},
                 training_level_counts={str(i):1 for i in (3,4,5)})
        excluded={'math-algebra-train-0'}
        a,b=select(rows,excluded,cfg,lambda _:True)
        self.assertEqual((a,b),select(rows,excluded,cfg,lambda _:True))
        self.assertEqual((len(a),len(b)),(3,3))
        ids={r['prompt_id'] for r in a+b}
        self.assertEqual(len(ids),6)
        self.assertFalse(ids & {'math-algebra-train-0','math-algebra-train-1'})


if __name__=='__main__':
    unittest.main()
