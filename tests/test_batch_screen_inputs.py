"""Ensure collaborator caches work without session-specific audit exports."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.run_batch_screen import load_inputs, run_scenarios


class BatchScreenInputTests(unittest.TestCase):
    def fixture(self, root):
        plan=dict(calibration_only=True, held_out=[], max_new_tokens=384,
                  calibration=[dict(prompt_id=f'p{i}') for i in range(5)])
        rows=[dict(prompt_id=f'p{i}',completion_index=j,generated_tokens=10,
                   reward=j%2,truncated=False,verifier_status='correct' if j%2 else 'incorrect',
                   answer_source='boxed',completion=f'answer {i}-{j}')
              for i in range(5) for j in range(16)]
        data=''.join(json.dumps(r)+'\n' for r in rows).encode()
        (root/'rollouts.jsonl').write_bytes(data)
        (root/'config.json').write_text(json.dumps(plan))
        digest=hashlib.sha256(data).hexdigest()
        review=dict(cache_sha256=digest,rows=[dict(prompt_id='p0',completion_index=j,
            completion_sha256=hashlib.sha256(rows[j]['completion'].encode()).hexdigest(),
            recorded_reward=0,reviewed_reward=value) for j,value in [(0,1),(2,None)]])
        (root/'review.json').write_text(json.dumps(review))
        return plan,rows,digest

    def test_raw_cache_does_not_require_audit_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,_,digest=self.fixture(root)
            result=load_inputs(root)
            self.assertEqual(result[3],digest)
            self.assertEqual(result[-1],'original_response_cache')
            self.assertFalse((root/'audit-export.json').exists())

    def test_derived_export_validation_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan,rows,digest=self.fixture(root)
            (root/'rollouts.jsonl').rename(root/'metadata.jsonl')
            export=dict(config=plan,metadata=rows,audit_rows=rows,cache_sha256=digest)
            (root/'audit-export.json').write_text(json.dumps(export))
            self.assertEqual(load_inputs(root)[-1],'derived_metadata_with_original_cache_provenance')
            export['metadata']=[]
            (root/'audit-export.json').write_text(json.dumps(export))
            with self.assertRaisesRegex(ValueError,'Derived metadata differs'):
                load_inputs(root)

    def test_review_from_other_cache_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            review=json.loads((root/'review.json').read_text());review['cache_sha256']='f'*64
            (root/'review.json').write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError,'Review cache hash mismatch'):
                run_scenarios(root,root/'output',root/'review.json')
            self.assertFalse((root/'output').exists())

    def test_reserved_plan_is_rejected_before_cache_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan,_,_=self.fixture(root)
            plan['calibration_only']=False
            (root/'config.json').write_text(json.dumps(plan))
            with patch('research.run_batch_screen.load_rows') as load:
                with self.assertRaisesRegex(ValueError,'calibration-only'):
                    load_inputs(root)
                load.assert_not_called()

    def test_raw_scenarios_preserve_input_and_separate_partial_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,_,digest=self.fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):
                result=run_scenarios(root,root/'output',root/'review.json')
            self.assertEqual([len(s['overrides']) for s in result['scenarios']],[0,1,2])
            self.assertEqual(hashlib.sha256((root/'rollouts.jsonl').read_bytes()).hexdigest(),digest)
            self.assertEqual(result['provenance']['input_kind'],'original_response_cache')
            self.assertIsNone(result['provenance']['derived_metadata_sha256'])


if __name__=='__main__':
    unittest.main()
