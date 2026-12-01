"""Blind, complete endpoint review; original-task extraction precedes gold."""
import argparse
import json
from math import comb
from pathlib import Path
from random import Random

from research import audit_learning_scores as common

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('research/audit_fixed8_replication.py','research/audit_learning_scores.py',
           'research/dev012_seed_replication.json','tests/test_replication_audit.py')


def packets(config, records, run_label, expected_questions=64):
    prompts = {r['prompt_id']:r for r in config['validation']}
    if len(prompts) != expected_questions:
        raise ValueError('Expected complete registered evaluation population')
    views = {}
    for r in records:
        if r['phase'] != 'evaluation' or r['step'] not in (0,20):
            continue
        identity = (r['prompt_id'],r['step'])
        if (identity in views or r['prompt_id'] not in prompts or r['completion_index'] != 0
                or type(r['reward']) is not int or r['reward'] not in (0,1)
                or type(r['truncated']) is not bool):
            raise ValueError('Duplicate or invalid evaluation view')
        views[identity] = r
    if set(views) != {(pid,step) for pid in prompts for step in (0,20)}:
        raise ValueError('Both endpoints must cover every evaluation question')
    unique = {}
    for (pid,step),r in views.items():
        identity = (pid,r['completion'],r['truncated'])
        item = unique.setdefault(identity,dict(problem=prompts[pid]['problem'],
            completion=r['completion'],truncated=r['truncated'],prompt_id=pid,
            gold_answer=prompts[pid]['gold_answer'],mappings=[]))
        if any(m['reward'] != r['reward'] or m['status'] != r['status'] for m in item['mappings']):
            raise ValueError('Identical response has inconsistent recorded scores')
        item['mappings'].append(dict(run=run_label,step=step,reward=r['reward'],status=r['status']))
    rows = list(unique.values())
    Random(9073).shuffle(rows)
    cases,keys = [],{}
    for i,r in enumerate(rows,1):
        cid = f'case-{i:03d}'
        cases.append(dict(case_id=cid,**{k:r[k] for k in ('problem','completion','truncated')}))
        keys[cid] = {k:r[k] for k in ('prompt_id','gold_answer','mappings')}
    return cases,keys


def prepare(config_path,rollouts,output,run_label):
    output = common.artifact(output)
    if output.exists():raise FileExistsError('Choose a fresh audit directory')
    cases,keys = packets(common.read(config_path),
        [json.loads(line) for line in Path(rollouts).read_text().splitlines()],run_label)
    review,sealed = output/'review',output/'sealed'
    review.mkdir(parents=True);sealed.mkdir()
    packet = review/'extraction-packet.json'
    common.write_new(packet,dict(stage='extraction',cases=cases))
    (review/'extraction-packet.md').write_text(common.readable_packet(cases))
    common.write_new(sealed/'reference-key.json',keys)
    common.write_new(review/'extraction-judgments-template.json',
                     common.template('extraction',common.digest(packet),cases))
    instructions = review/'instructions.md'
    instructions.write_text('# Blind endpoint review\n\n'
        'Review only the enclosed packet and template; do not inspect sealed/ or run reports. '
        'No gold, scores, seeds, checkpoint identities or selection reasons are included. '
        'Extract the complete answer actually present in each response. Do not finish arithmetic '
        'or reasoning. Choose complete_answer, unfinished_reasoning, no_answer or ambiguous. '
        'Truncation or parser failure alone does not establish mathematical error. '
        'Record uncertainty and a rationale for every case. Copy the template, set status=locked '
        'only after reviewing all cases, and declare annotation origin and independence/blinding. '
        'Automated judgments must use non_independent. Lock extraction before revealing gold. '
        'Gold verdicts: correct, incorrect, no_complete_answer or uncertain. '
        'Disputed references remain uncertain; locked extraction cannot be revised after gold.\n')
    common.write_new(output/'seal.json',dict(source_sha256={n:common.digest(ROOT/n) for n in SOURCES},
        packet_sha256=common.digest(packet),key_sha256=common.digest(sealed/'reference-key.json'),
        config_sha256=common.digest(config_path),rollouts_sha256=common.digest(rollouts),
        questions=64,unique_views=len(cases),source_views=128))
    common.bundle(output/'extraction-review-bundle.zip',list(review.iterdir()))
    return dict(questions=64,unique_views=len(cases),source_views=128,
                independent_judgments_completed=False)


def checked(output):
    output = common.artifact(output);seal = common.read(output/'seal.json')
    if (set(seal['source_sha256']) != set(SOURCES)
            or any(common.digest(ROOT/n) != h for n,h in seal['source_sha256'].items())
            or common.digest(output/'review/extraction-packet.json') != seal['packet_sha256']
            or common.digest(output/'sealed/reference-key.json') != seal['key_sha256']):
        raise ValueError('Audit source/packet/reference seal differs')
    cases = common.read(output/'review/extraction-packet.json')['cases']
    if (output/'review/extraction-packet.md').read_text() != common.readable_packet(cases):
        raise ValueError('Readable packet differs from sealed cases')
    return output,seal,cases


def lock(output,path):
    output,seal,cases = checked(output)
    data = common.judgments(path,'extraction',seal['packet_sha256'],cases)
    common.write_new(output/'sealed/extraction-lock.json',dict(judgments=data,
        original_sha256=common.digest(path),seal_sha256=common.digest(output/'seal.json')))
    return dict(locked_cases=len(cases))


def revealed_cases(output):
    output,seal,cases = checked(output)
    path = output/'sealed/extraction-lock.json';locked = common.read(path)
    if locked['seal_sha256'] != common.digest(output/'seal.json'):
        raise ValueError('Extraction lock changed')
    rows = {r['case_id']:r for r in locked['judgments']['rows']}
    keys = common.read(output/'sealed/reference-key.json')
    return [dict(c,extracted_answer=rows[c['case_id']]['answer'],
                 extraction_state=rows[c['case_id']]['extraction_state'],
                 gold_answer=keys[c['case_id']]['gold_answer']) for c in cases]


def reveal(output):
    output,_,_ = checked(output)
    cases = revealed_cases(output)
    lock_sha = common.digest(output/'sealed/extraction-lock.json')
    packet = output/'review/gold-packet.json'
    common.write_new(packet,dict(stage='gold',extraction_lock_sha256=lock_sha,cases=cases))
    template = output/'review/gold-judgments-template.json'
    common.write_new(template,common.template('gold',common.digest(packet),cases,lock_sha))
    common.bundle(output/'gold-review-bundle.zip',[packet,template,output/'review/instructions.md'])
    return dict(revealed_cases=len(cases))


def paired(initial,final):
    wins = sum(b>a for a,b in zip(initial,final,strict=True))
    losses = sum(a>b for a,b in zip(initial,final,strict=True))
    n = wins+losses
    p = sum(comb(n,k) for k in range(wins,n+1))/2**n if n else 1.
    return dict(initial_correct=sum(initial),final_correct=sum(final),wins=wins,losses=losses,
                net=wins-losses,one_sided_exact_p=p,
                registered_margin_passed=0<sum(initial)<len(initial) and wins-losses>=4 and p<=.05)


def report(output,path):
    output,seal,cases = checked(output)
    lock_path = output/'sealed/extraction-lock.json'
    locked = common.read(lock_path)['judgments']
    packet_path = output/'review/gold-packet.json';packet = common.read(packet_path)
    if packet['cases'] != revealed_cases(output) or packet['extraction_lock_sha256'] != common.digest(lock_path):
        raise ValueError('Gold packet differs from locked extraction')
    data = common.judgments(path,'gold',common.digest(packet_path),packet['cases'])
    if data.get('extraction_lock_sha256') != common.digest(lock_path):
        raise ValueError('Gold judgments bind a different extraction lock')
    independent = all(d['annotation_origin']=='independent_human' and d['independence_attested']
                      and d['blinding_attested'] for d in (locked,data))
    extracted = {r['case_id']:r for r in locked['rows']}
    keys = common.read(output/'sealed/reference-key.json')
    corrected,recorded = {},{}
    false_credits=missed_correct=unclear=0
    for row in data['rows']:
        e,k = extracted[row['case_id']],keys[row['case_id']]
        clear = not (row['uncertain'] or e['uncertain'] or row['reference_disputed'] or row['verdict']=='uncertain')
        if clear:
            absent = e['extraction_state'] in ('unfinished_reasoning','no_answer')
            if ((row['verdict']=='correct' and e['extraction_state']!='complete_answer')
                    or (absent and row['verdict']!='no_complete_answer')
                    or (row['verdict']=='no_complete_answer' and e['answer'] is not None)):
                raise ValueError('Gold judgment contradicts original-task extraction')
        correct = int(row['verdict']=='correct') if clear else None
        unclear += not clear
        false_credits += clear and k['mappings'][0]['reward']==1 and not correct
        missed_correct += clear and k['mappings'][0]['reward']==0 and bool(correct)
        for m in k['mappings']:
            identity = (k['prompt_id'],m['step'])
            corrected[identity]=correct;recorded[identity]=m['reward']
    ids = sorted({pid for pid,step in recorded})
    result = dict(questions=len(ids),unique_views=len(keys),unclear_views=unclear,
        false_credits=false_credits,missed_correct=missed_correct,independently_attested=independent,
        recorded=paired([recorded[p,0] for p in ids],[recorded[p,20] for p in ids]),
        corrected=paired([corrected[p,0] for p in ids],[corrected[p,20] for p in ids]) if not unclear else None,
        decision='independent_complete_review' if independent and not unclear else 'hold_for_independent_complete_review',
        independent_improvement_claim_allowed=False,can_promote_allocator=False,
        extraction_lock_sha256=common.digest(lock_path),gold_judgments_sha256=common.digest(path))
    common.write_new(output/'review-report.json',result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','lock-extraction','reveal-gold','report'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path);parser.add_argument('--rollouts',type=Path)
    parser.add_argument('--run-label',default='discovery');parser.add_argument('--judgments',type=Path)
    a = parser.parse_args()
    if a.command=='prepare':result=prepare(a.config,a.rollouts,a.output,a.run_label)
    elif a.command=='lock-extraction':result=lock(a.output,a.judgments)
    elif a.command=='reveal-gold':result=reveal(a.output)
    else:result=report(a.output,a.judgments)
    print(json.dumps(result,indent=2))
