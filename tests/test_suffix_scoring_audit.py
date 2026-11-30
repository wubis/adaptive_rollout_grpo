from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

from research.audit_suffix_scoring import ROOT, build_audit, export_audit, gate_critical_selection, validate_pairs


class SuffixScoringAuditTests(unittest.TestCase):
    def fixture(self):
        config = dict(prompts=[dict(prompt_id='p', problem='Find the value.', gold_answer='REFERENCE_ONLY')],
            verifier='final-answer-v2',
            verifier_sha256=sha256((ROOT/'verifier_v2.py').read_bytes()).hexdigest(),
            verifier_dependency_sha256=sha256((ROOT/'verifier.py').read_bytes()).hexdigest())
        rows=[]
        for i in range(8):
            short_reward=int(i%3==0)
            long_reward=int(i%2==0)
            def side(reward, long=False):
                return dict(completion=('LONG ' if long else 'SHORT ')+str(i), reward=reward,
                    verifier_status='correct' if reward else 'unparseable', truncated=not long,
                    answer='RECORDED_ANSWER', answer_source='boxed' if reward else None,
                    generated_tokens=4 if long else 2, token_ids=[1,2,3,4] if long else [1,2])
            rows.append(dict(prompt_id='p', completion_index=i, generated_tokens=4,
                             token_ids=[1,2,3,4], short=side(short_reward), long=side(long_reward,True)))
        return config, rows

    def write_analysis(self, run, config, rows):
        prefix=[r['short'] for r in rows[:4]]
        initial=sum(r['reward'] for r in prefix)
        value=dict(config_sha256=sha256((run/'config.json').read_bytes()).hexdigest(),
            cache_sha256=sha256((run/'rollouts.jsonl').read_bytes()).hexdigest(),
            questions=[dict(prompt_id='p', initial_correct=initial,
                eligible_uniform_truncated=initial in (0,4) and any(v['truncated'] for v in prefix),
                extension=dict(actions=[]),restart=dict(actions=[]))])
        (run/'analysis.json').write_text(json.dumps(value))
        return value

    def test_packet_is_blinded_and_input_is_immutable(self):
        config, rows = self.fixture()
        original=deepcopy((config, rows))
        packet,key,template=build_audit(config,rows,{},random_pairs=3)
        encoded=json.dumps(packet)
        self.assertNotIn('REFERENCE_ONLY',encoded)
        self.assertNotIn('RECORDED_ANSWER',encoded)
        self.assertNotIn('reward_recovery',encoded)
        self.assertNotIn('verifier_status',encoded)
        self.assertEqual((config, rows),original)
        self.assertTrue(all(j['short_reviewed_reward'] is None for j in template['judgments']))
        self.assertTrue(any(r['reference_answer']=='REFERENCE_ONLY' for r in key['references']))
        for value in (packet, key, template):
            self.assertEqual(value['judgment_status'],'pending')
            self.assertFalse(value['can_advance'])

    def test_random_component_is_uniform_draw_from_entire_population(self):
        config,rows=self.fixture()
        _,key,_=build_audit(config,rows,{},seed=907,random_pairs=3)
        selected={r['completion_index'] for r in key['references'] if r['uniform_random_component']}
        self.assertEqual(selected,set(Random(907).sample(range(8),3)))
        self.assertEqual(key['sampling']['uniform_random_pairs'],3)

    def test_sampling_and_order_are_reproducible_independent_of_input_order(self):
        config,rows=self.fixture()
        a=build_audit(config,rows,{},random_pairs=3)
        b=build_audit(config,list(reversed(rows)),{},random_pairs=3)
        self.assertEqual(a,b)
        labels={label for r in a[1]['references'] for label in r['targeted_strata']}
        self.assertTrue({'reward_recovery','reward_reversal','unchanged_correct','unchanged_zero_reward'}<=labels)

    def test_duplicate_keys_and_broken_prefix_are_rejected(self):
        config,rows=self.fixture()
        with self.assertRaises(ValueError): validate_pairs(config,rows+[rows[0]])
        broken=deepcopy(rows)
        broken[0]['short']['token_ids']=[99,2]
        with self.assertRaises(ValueError): validate_pairs(config,broken)

    def test_invalid_status_reward_pair_is_rejected(self):
        config,rows=self.fixture()
        rows[0]['short']['reward']=True
        with self.assertRaises(ValueError): validate_pairs(config,rows)

    def test_export_hashes_outputs_and_preserves_existing_files(self):
        config,rows=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=root/'run'; run.mkdir()
            (run/'config.json').write_text(json.dumps(config))
            raw=''.join(json.dumps(r)+'\n' for r in rows)
            (run/'rollouts.jsonl').write_text(raw)
            self.write_analysis(run,config,rows)
            manifest,sampling=export_audit(run,root/'audit',random_pairs=3)
            self.assertEqual(manifest['provenance']['raw_sha256'],sha256(raw.encode()).hexdigest())
            self.assertEqual(manifest['judgment_status'],'pending')
            self.assertFalse(manifest['can_advance'])
            self.assertEqual(manifest['provenance']['scorer_source_verification'],
                             'matches_frozen_collection_config')
            self.assertEqual(manifest['provenance']['scorer_source_sha256']['verifier_v2.py'],
                             config['verifier_sha256'])
            for name,expected in manifest['output_sha256'].items():
                self.assertEqual(sha256((root/'audit'/name).read_bytes()).hexdigest(),expected)
            short_packet=json.loads((root/'audit'/'packet.json').read_text())
            long_packet=json.loads((root/'audit'/'long-packet.json').read_text())
            self.assertTrue(all('long' not in case for case in short_packet['cases']))
            self.assertTrue(all('short' not in case for case in long_packet['cases']))
            self.assertEqual(sampling['gate_critical_coverage'],'complete_for_hash_matched_analysis')
            with self.assertRaises(FileExistsError): export_audit(run,root/'audit',random_pairs=3)
            self.assertEqual((run/'rollouts.jsonl').read_text(),raw)

    def test_gate_audit_includes_all_prefix_and_selected_action_pairs(self):
        config,rows=self.fixture()
        for row in rows[:4]:
            row['short'].update(reward=0,verifier_status='unparseable')
        # Selected extension 0 fails and 1 rescues: both need adjudication.
        rows[0]['long'].update(reward=0,verifier_status='unparseable')
        rows[1]['long'].update(reward=1,verifier_status='correct')
        analysis=dict(questions=[dict(prompt_id='p',initial_correct=0,
            eligible_uniform_truncated=True,
            extension=dict(actions=[dict(index=0,after_reward=0),dict(index=1,after_reward=1)]),
            restart=dict(actions=[dict(index=4,after_reward=rows[4]['short']['reward']),
                                 dict(index=5,after_reward=rows[5]['short']['reward'])]))])
        critical=gate_critical_selection(config,rows,analysis)
        self.assertTrue({('p',i) for i in range(6)} <= set(critical))
        self.assertIn('gate_extension_long_action',critical[('p',0)])
        self.assertIn('gate_extension_long_action',critical[('p',1)])
        # Index 6 is 1->1; index 3 became 0->0, so add another global reversal.
        rows[7]['short'].update(reward=1,verifier_status='correct')
        rows[7]['long'].update(reward=0,verifier_status='unparseable')
        critical=gate_critical_selection(config,rows,analysis)
        self.assertIn('all_reward_reversals_both_views',critical[('p',7)])
        _,key,_=build_audit(config,rows,{'analysis_sha256':'bound'},critical=critical,random_pairs=3)
        selected={(r['prompt_id'],r['completion_index']) for r in key['references']}
        self.assertTrue(set(critical)<=selected)
        random_selected={r['completion_index'] for r in key['references'] if r['uniform_random_component']}
        self.assertEqual(random_selected,set(Random(907).sample(range(8),3)))

    def test_analysis_for_another_collection_is_rejected(self):
        config,rows=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=root/'run'; run.mkdir()
            (run/'config.json').write_text(json.dumps(config))
            (run/'rollouts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            analysis=self.write_analysis(run,config,rows)
            analysis['cache_sha256']='0'*64
            (run/'analysis.json').write_text(json.dumps(analysis))
            with self.assertRaisesRegex(ValueError,'Analysis is not bound'):
                export_audit(run,root/'audit',random_pairs=3)
            self.assertFalse((root/'audit').exists())

    def test_scorer_drift_fails_before_export(self):
        config,rows=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=root/'run'; run.mkdir()
            (run/'config.json').write_text(json.dumps(config))
            (run/'rollouts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            changed=root/'changed-sources'; changed.mkdir()
            (changed/'verifier.py').write_bytes((ROOT/'verifier.py').read_bytes())
            (changed/'verifier_v2.py').write_bytes((ROOT/'verifier_v2.py').read_bytes()+b'\n# changed after collection\n')
            with patch('research.audit_suffix_scoring.ROOT',changed):
                with self.assertRaisesRegex(ValueError,'Frozen scorer source identity mismatch: verifier_v2.py'):
                    export_audit(run,root/'audit',random_pairs=3)
            self.assertFalse((root/'audit').exists())

    def test_missing_frozen_scorer_identity_is_rejected(self):
        config,rows=self.fixture()
        del config['verifier_dependency_sha256']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=root/'run'; run.mkdir()
            (run/'config.json').write_text(json.dumps(config))
            (run/'rollouts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError,'Frozen scorer source identity mismatch: verifier.py'):
                export_audit(run,root/'audit',random_pairs=3)
            self.assertFalse((root/'audit').exists())

    def test_incomplete_run_is_explicit(self):
        config,rows=self.fixture()
        _,key,_=build_audit(config,rows[:3],{},random_pairs=12)
        self.assertTrue(key['sampling']['incomplete_collection'])
        self.assertEqual(key['sampling']['uniform_random_pairs'],3)


if __name__ == '__main__':
    unittest.main()
