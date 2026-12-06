"""Score a completed, separately locked human review without changing historical rewards."""
import argparse
from collections import Counter
from pathlib import Path
from research import audit_learning_scores as review
from research.dev013_inputs import digest


def finish(directory, submitted):
    directory=review.artifact(directory); seal=review.read(directory/'summary.json')
    blind=directory/'review/extraction-packet.json'; key=directory/'sealed/key.json'
    lock=directory/'sealed/extraction-lock.json'; packet=directory/'review/gold-packet.json'
    if digest(blind)!=seal['extraction_packet_sha256'] or digest(key)!=seal['key_sha256']:
        raise ValueError('Blind packet or reference key changed')
    cases=review.read(blind)['cases']; extraction=review.judgments(lock,'extraction',digest(blind),cases)
    answers={r['case_id']:r for r in extraction['rows']}; keys=review.read(key); gold=review.read(packet)
    expected=[dict(c,extracted_answer=answers[c['case_id']]['answer'],gold_answer=keys[c['case_id']]['gold_answer']) for c in cases]
    judged=review.judgments(submitted,'gold',digest(packet),expected)
    if (gold['cases']!=expected or gold['extraction_lock_sha256']!=digest(lock)
            or judged.get('extraction_lock_sha256')!=digest(lock)):
        raise ValueError('Gold stage differs from locked extraction or reference')
    counts=Counter()
    for row in judged['rows']:
        ext=answers[row['case_id']]; recorded=keys[row['case_id']]['recorded_reward']
        if ext['uncertain'] or row['uncertain'] or row['reference_disputed']:
            counts['unresolved']+=1;continue
        complete=ext['extraction_state']=='complete_answer'
        if complete!=(row['verdict'] in ('correct','incorrect')):
            raise ValueError('Verdict contradicts original-task extraction')
        counts['clear']+=1;counts['false_credits']+=recorded==1 and row['verdict']!='correct'
        counts['missed_correct']+=recorded==0 and row['verdict']=='correct'
    independent=all(stage['annotation_origin']=='independent_human' and stage['blinding_attested']
                    and stage['independence_attested'] for stage in [extraction,judged])
    review.write_new(directory/'sealed/gold-lock.json',judged)
    review.write_new(directory/'adjudication.json',dict(independently_attested=independent,counts=dict(counts),
                     cases=len(cases),gold_lock_sha256=digest(directory/'sealed/gold-lock.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('gold_form',type=Path);a=p.parse_args()
    finish(a.directory,a.gold_form)
