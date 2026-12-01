"""Blind export, locked extraction and independent-origin claims are separate."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from research import audit_fixed8_replication as a


def fixture(size=64):
    config = dict(validation=[dict(prompt_id=str(i),problem=f'Question {i}',gold_answer='42') for i in range(size)])
    rows = [dict(prompt_id=str(i),phase='evaluation',step=step,completion_index=0,
                 completion=f'Response {i} at {step}: 42',truncated=False,
                 reward=int(i<(26 if step==0 else 32)),status='correct')
            for step in (0,20) for i in range(size)]
    return config,rows


class ReplicationAuditTests(unittest.TestCase):
    def test_complete_endpoint_matrix_and_no_gold_in_blind_cases(self):
        c,rows = fixture()
        cases,keys = a.packets(c,rows,'hidden-run')
        self.assertEqual(len(cases),128)
        for case in cases:
            self.assertEqual(set(case),{'case_id','problem','completion','truncated'})
        with self.assertRaises(ValueError):a.packets(c,rows[:-1],'hidden')
        with self.assertRaises(ValueError):a.packets(c,rows+[rows[0]],'hidden')
        self.assertEqual(a.packets(c,rows,'hidden-run'),(cases,keys))

    def test_identical_views_deduplicate_but_keep_both_endpoint_mappings(self):
        c,rows = fixture(1)
        rows[1].update(completion=rows[0]['completion'])
        cases,keys = a.packets(c,rows,'hidden',expected_questions=1)
        self.assertEqual(len(cases),1)
        self.assertEqual(len(keys['case-001']['mappings']),2)
        rows[1]['reward'] = 0
        with self.assertRaises(ValueError):a.packets(c,rows,'hidden',expected_questions=1)

    def test_locked_workflow_does_not_promote_automated_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);c,rows = fixture()
            config = root/'config.json';config.write_text(json.dumps(c))
            raw = root/'rollouts.jsonl';raw.write_text('\n'.join(json.dumps(r) for r in rows))
            output = root/'audit'
            with patch.object(a.common,'artifact',lambda x:Path(x)):
                a.prepare(config,raw,output,'discovery')
                with zipfile.ZipFile(output/'extraction-review-bundle.zip') as z:
                    self.assertNotIn('reference-key.json',z.namelist())
                    self.assertNotIn('gold-packet.json',z.namelist())
                with self.assertRaises(FileNotFoundError):a.reveal(output)
                data = a.common.read(output/'review/extraction-judgments-template.json')
                data.update(status='locked',reviewer_id='test-reviewer',annotation_origin='non_independent',
                            independence_attested=False,blinding_attested=True)
                for r in data['rows']:
                    r.update(uncertain=False,rationale='fixture',answer='42',extraction_state='complete_answer')
                extraction = root/'extraction.json';extraction.write_text(json.dumps(data))
                a.lock(output,extraction);a.reveal(output)
                gold = a.common.read(output/'review/gold-judgments-template.json')
                gold.update(status='locked',reviewer_id='test-reviewer',annotation_origin='non_independent',
                            independence_attested=False,blinding_attested=True)
                keys = a.common.read(output/'sealed/reference-key.json')
                for r in gold['rows']:
                    r.update(uncertain=False,rationale='fixture',reference_disputed=False,
                             verdict='correct' if keys[r['case_id']]['mappings'][0]['reward'] else 'incorrect')
                judgments = root/'gold.json';judgments.write_text(json.dumps(gold))
                result = a.report(output,judgments)
                self.assertEqual(result['corrected']['net'],6)
                self.assertEqual(result['corrected']['one_sided_exact_p'],.015625)
                self.assertFalse(result['independent_improvement_claim_allowed'])
                self.assertEqual(result['decision'],'hold_for_independent_complete_review')
                # Altering the human-readable copy must not bypass the sealed JSON.
                with (output/'review/extraction-packet.md').open('a') as f:f.write('drift')
                with self.assertRaises(ValueError):a.checked(output)


if __name__ == '__main__':unittest.main()
