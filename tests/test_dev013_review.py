from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from research import audit_learning_scores as shared
from research.dev013_audit import reveal
from research.finish_dev013_audit import finish


class ReviewWorkflowTests(TestCase):
    def test_gold_release_and_scoring_bind_locked_reference_blind_extraction(self):
        with TemporaryDirectory() as directory, patch.object(shared,'artifact',side_effect=Path):
            root=Path(directory); (root/'review').mkdir(); (root/'sealed').mkdir()
            cases=[dict(case_id='case-001',problem='Compute two plus one.',completion='Three.',truncated=False)]
            blind=root/'review/extraction-packet.json';shared.write_new(blind,dict(stage='extraction',cases=cases))
            key=root/'sealed/key.json';shared.write_new(key,{'case-001':dict(gold_answer='3',recorded_reward=0)})
            shared.write_new(root/'summary.json',dict(extraction_packet_sha256=shared.digest(blind),key_sha256=shared.digest(key)))
            submission=shared.template('extraction',shared.digest(blind),cases)
            testimony=dict(status='locked',reviewer_id='test',annotation_origin='non_independent',independence_attested=False,blinding_attested=True)
            submission.update(testimony);submission['rows'][0].update(answer='3',uncertain=False,rationale='Explicit.',extraction_state='complete_answer')
            form=root/'extraction-form.json';shared.write_new(form,submission);reveal(root,form)
            gold=shared.read(root/'review/gold-template.json');gold.update(testimony)
            gold['rows'][0].update(uncertain=False,rationale='Equivalent.',verdict='correct',reference_disputed=False)
            form=root/'gold-form.json';shared.write_new(form,gold);finish(root,form)
            result=shared.read(root/'adjudication.json')
            self.assertEqual(result['counts']['missed_correct'],1);self.assertFalse(result['independently_attested'])
            self.assertEqual(shared.read(key)['case-001']['recorded_reward'],0)
            (root/'sealed/extraction-lock.json').write_text('{}')
            with self.assertRaises(ValueError):finish(root,form)
