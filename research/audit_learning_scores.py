"""Export blind score-audit packets and report explicitly locked judgments.

Response text and reviewer information stay under artifacts/. This program
does not annotate cases, change rewards, or authorize model execution.
"""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import re
import sys
from time import monotonic
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'research/dev008_readiness.json'
SOURCES = ('research/dev008_readiness.json', 'research/audit_learning_scores.py',
           'tests/test_learning_score_audit.py', 'verifier.py', 'verifier_v2.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        f.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def artifact(path):
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT/'artifacts').resolve()):
        raise ValueError('Review outputs must stay under artifacts/')
    return path


def packets(records, settings):
    by_question = {}
    for r in records:
        views = by_question.setdefault(r['prompt_id'], {})
        if r['checkpoint'] in views or r['checkpoint'] not in ('initial','4','8','16'):
            raise ValueError('Duplicate or unknown evaluation checkpoint')
        if type(r['reward']) is not int or r['reward'] not in (0,1):
            raise ValueError('Invalid recorded reward')
        views[r['checkpoint']] = r
    if any(set(v) != {'initial','4','8','16'} for v in by_question.values()):
        raise ValueError('Each audit question needs all four evaluation views')
    ids = sorted(by_question)
    sampled = set(Random(settings['random_question_seed']).sample(ids, settings['random_question_count']))
    discordant = {p for p,v in by_question.items() if len({r['reward'] for r in v.values()}) > 1}
    critical = {p for p,v in by_question.items() if any(v[k]['reward'] != v['8']['reward'] for k in ('4','16'))}
    selected = {}
    for pid in ids:
        views = by_question[pid]
        if len({(r['problem'],r['gold_answer']) for r in views.values()}) != 1:
            raise ValueError('Question or reference changes between checkpoints')
        for checkpoint in ('initial','4','8','16'):
            r = views[checkpoint]
            reasons = ([x for x,yes in [('unparseable',r['status']=='unparseable'),
                        ('discordant_question',pid in discordant),('random_question',pid in sampled)] if yes])
            if not reasons:
                continue
            identity = (pid, r['completion'], r['truncated'])
            row = selected.setdefault(identity, dict(view=r, mappings=[], reasons=set(), primary_critical=pid in critical))
            if any(m['reward'] != r['reward'] or m['status'] != r['status'] for m in row['mappings']):
                raise ValueError('Identical response has inconsistent recorded labels')
            row['mappings'].append(dict(checkpoint=checkpoint,reward=r['reward'],status=r['status']))
            row['reasons'].update(reasons)
    values = list(selected.values())
    Random(settings['packet_shuffle_seed']).shuffle(values)
    cases, keys = [], {}
    for index,row in enumerate(values,1):
        case_id = f'case-{index:03d}'
        r = row['view']
        cases.append(dict(case_id=case_id,problem=r['problem'],completion=r['completion'],truncated=r['truncated']))
        keys[case_id] = dict(prompt_id=r['prompt_id'],gold_answer=r['gold_answer'],
            mappings=row['mappings'],selection_reasons=sorted(row['reasons']),primary_critical=row['primary_critical'],
            completion_sha256=hashlib.sha256(r['completion'].encode()).hexdigest())
    return cases, keys, dict(population_questions=len(ids),random_questions=len(sampled),
        discordant_questions=len(discordant),primary_critical_questions=len(critical),
        selected_questions=len({k['prompt_id'] for k in keys.values()}),unique_views=len(cases),
        source_views=sum(len(k['mappings']) for k in keys.values()))


def template(stage, packet_hash, cases, prior=None):
    result = dict(stage=stage,status='draft',packet_sha256=packet_hash,reviewer_id='',
        annotation_origin='',independence_attested=None,blinding_attested=None,rows=[])
    if prior:
        result['extraction_lock_sha256'] = prior
    for case in cases:
        row = dict(case_id=case['case_id'],uncertain=None,rationale='')
        row.update(dict(answer=None,extraction_state=None) if stage=='extraction'
                   else dict(verdict=None,reference_disputed=None))
        result['rows'].append(row)
    return result


def bundle(path, files):
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.name)


def readable_packet(cases):
    def block(text):
        longest=max([len(x) for x in re.findall(r'`+',text)]+[2])
        fence='`'*(longest+1)
        return fence+'text\n'+text+'\n'+fence+'\n'
    sections=['# Blind original-task extraction review\n\nNo references or recorded scores are included.\n']
    for c in cases:
        sections.append(f"## {c['case_id']}\n\nTruncated: {c['truncated']}\n\nProblem:\n\n"
                        +block(c['problem'])+'\nResponse:\n\n'+block(c['completion']))
    return '\n'.join(sections)


def prepare(archive, output):
    started = monotonic()
    output = artifact(output)
    if output.exists():
        raise FileExistsError('Choose a new audit output directory')
    protocol = read(PROTOCOL)
    if digest(archive) != protocol['inputs']['dev007_archive_sha256']:
        raise ValueError('Unexpected DEV-007 archive')
    for name,key in [('verifier_v2.py','scorer_sha256'),('verifier.py','scorer_dependency_sha256')]:
        if digest(ROOT/name) != protocol['inputs'][key]:
            raise ValueError('Scorer source drift')
    with zipfile.ZipFile(archive) as z:
        raw = z.read('v2/config.json')
        if hashlib.sha256(raw).hexdigest() != protocol['inputs']['dev007_config_sha256']:
            raise ValueError('Unexpected DEV-007 config')
        config = json.loads(raw)
        prompts = {r['prompt_id']:r for r in config['validation']}
        eos = set(json.loads(z.read('execution-metadata.json'))['eos_token_ids'])
        records = []
        for line in z.read('v2/artifacts/comparison-v2/rollouts.jsonl').decode().splitlines():
            if monotonic()-started > protocol['audit']['cpu_wall_seconds']:
                raise TimeoutError('Audit export exceeded the CPU budget')
            row = json.loads(line)
            if row['phase'] != 'evaluation':
                continue
            prompt = prompts[row['prompt_id']]
            records.append(dict(prompt_id=row['prompt_id'],problem=prompt['problem'],gold_answer=prompt['gold_answer'],
                checkpoint='initial' if row['group_size'] is None else str(row['group_size']),
                completion=row['completion'],truncated=row['token_ids'][-1] not in eos,
                reward=row['reward'],status=row['status']))
    if len(records) != 256 or len(prompts) != 64:
        raise ValueError('Expected the complete 64-question evaluation matrix')
    cases,keys,counts = packets(records,protocol['audit'])
    if len(cases) > protocol['audit']['maximum_unique_views']:
        raise ValueError('Audit case ceiling exceeded')
    review, sealed = output/'review', output/'sealed'
    review.mkdir(parents=True); sealed.mkdir()
    packet = review/'extraction-packet.json'
    write_new(packet,dict(stage='extraction',cases=cases))
    (review/'extraction-packet.md').write_text(readable_packet(cases),encoding='utf-8')
    write_new(sealed/'reference-key.json',keys)
    write_new(review/'extraction-judgments-template.json',template('extraction',digest(packet),cases))
    instructions = review/'instructions.md'
    instructions.write_text('# Blind original-task review\n\n'
        'Read extraction-packet.md (or the equivalent JSON). Do not open sealed/ or prior run reports.\n'
        'Copy the judgment template; use an opaque reviewer ID and explicitly record annotation origin and independence/blinding attestations.\n'
        'For every case extract a complete original-task answer without completing arithmetic. '
        'Choose complete_answer, unfinished_reasoning, no_answer or ambiguous; mark ambiguity uncertain.\n'
        'Do not treat truncation or parser failure as proof of mathematical error. '
        'Set status to locked only when every case is reviewed.\n'
        'Run lock-extraction, then reveal-gold. Complete and lock the gold-stage judgments before report. '
        'Gold verdicts are correct, incorrect, no_complete_answer or uncertain. '
        'A disputed reference requires uncertainty. Do not revise the locked extraction after gold is shown.\n'
        'Automated annotations must be identified as non_independent; the exporter does not certify independence.\n',encoding='utf-8')
    write_new(output/'seal.json',dict(source_sha256={p:digest(ROOT/p) for p in SOURCES},
        packet_sha256=digest(packet),key_sha256=digest(sealed/'reference-key.json'),
        archive_sha256=digest(archive),counts=counts,new_model_tokens=0,gpu_allocations=0))
    bundle(output/'extraction-review-bundle.zip',[packet,review/'extraction-packet.md',review/'extraction-judgments-template.json',instructions])
    return counts


def check_seal(output):
    output = artifact(output)
    seal = read(output/'seal.json')
    if set(seal['source_sha256']) != set(SOURCES):
        raise ValueError('Incomplete audit source seal')
    for name,expected in seal['source_sha256'].items():
        if digest(ROOT/name) != expected:
            raise ValueError('Audit source or protocol drift')
    for path,expected in [(output/'review/extraction-packet.json',seal['packet_sha256']),
                          (output/'sealed/reference-key.json',seal['key_sha256'])]:
        if digest(path) != expected:
            raise ValueError('Audit packet/key drift')
    packet = read(output/'review/extraction-packet.json')
    if (output/'review/extraction-packet.md').read_text(encoding='utf-8') != readable_packet(packet['cases']):
        raise ValueError('Readable review packet differs from the sealed cases')
    return output,seal


def judgments(path, stage, packet_hash, cases):
    data = read(path)
    if data.get('status') != 'locked' or data.get('stage') != stage or data.get('packet_sha256') != packet_hash:
        raise ValueError('Judgments must be explicitly locked against this packet')
    if (not isinstance(data.get('reviewer_id'),str) or not data['reviewer_id'].strip()
            or data.get('annotation_origin') not in ('independent_human','non_independent')):
        raise ValueError('Explicit reviewer and annotation origin are required')
    if any(type(data.get(k)) is not bool for k in ('independence_attested','blinding_attested')):
        raise ValueError('Independence and blinding must be explicitly declared')
    rows = data['rows']
    if len({r['case_id'] for r in rows}) != len(rows) or {r['case_id'] for r in rows} != {r['case_id'] for r in cases}:
        raise ValueError('Every case needs exactly one judgment')
    for r in rows:
        if (type(r.get('uncertain')) is not bool or not isinstance(r.get('rationale'),str)
                or not r['rationale'].strip()):
            raise ValueError('Explicit uncertainty and rationale are required')
        if stage == 'extraction':
            if r.get('extraction_state') not in ('complete_answer','unfinished_reasoning','no_answer','ambiguous'):
                raise ValueError('Invalid extraction state')
            if 'answer' not in r or (r['answer'] is not None and (not isinstance(r['answer'],str) or not r['answer'].strip())):
                raise ValueError('An explicit answer or null is required')
            if r['extraction_state']=='complete_answer' and r['answer'] is None:
                raise ValueError('A complete answer needs its extracted text')
            if r['extraction_state'] in ('unfinished_reasoning','no_answer') and r['answer'] is not None:
                raise ValueError('No complete answer must be explicit null')
            if r['extraction_state']=='ambiguous' and not r['uncertain']:
                raise ValueError('Ambiguity requires uncertainty')
        else:
            if r.get('verdict') not in ('correct','incorrect','no_complete_answer','uncertain') or type(r.get('reference_disputed')) is not bool:
                raise ValueError('Invalid gold-stage verdict')
            if (r['reference_disputed'] or r['verdict']=='uncertain') and not r['uncertain']:
                raise ValueError('Unresolved reference/verdict must stay uncertain')
    return data


def lock_extraction(output, path):
    output,seal = check_seal(output)
    packet = read(output/'review/extraction-packet.json')
    data = judgments(path,'extraction',seal['packet_sha256'],packet['cases'])
    write_new(output/'sealed/extraction-lock.json',dict(judgments=data,original_sha256=digest(path),
        seal_sha256=digest(output/'seal.json')))
    return dict(locked_cases=len(data['rows']))


def reveal_gold(output):
    output,seal = check_seal(output)
    lock_path = output/'sealed/extraction-lock.json'
    lock = read(lock_path)
    if lock['seal_sha256'] != digest(output/'seal.json'):
        raise ValueError('Extraction lock belongs to a different seal')
    packet = read(output/'review/extraction-packet.json')
    by_id = {r['case_id']:r for r in lock['judgments']['rows']}
    keys = read(output/'sealed/reference-key.json')
    cases = [dict(c,extracted_answer=by_id[c['case_id']]['answer'],
                  extraction_state=by_id[c['case_id']]['extraction_state'],gold_answer=keys[c['case_id']]['gold_answer'])
             for c in packet['cases']]
    path = output/'review/gold-packet.json'
    write_new(path,dict(stage='gold',extraction_lock_sha256=digest(lock_path),cases=cases))
    template_path = output/'review/gold-judgments-template.json'
    write_new(template_path,template('gold',digest(path),cases,digest(lock_path)))
    bundle(output/'gold-review-bundle.zip',[path,template_path,output/'review/instructions.md'])
    return dict(revealed_cases=len(cases))


def assess(metrics, gates):
    if not metrics['independently_attested']:
        return 'preliminary_only'
    if (metrics['questions'] < gates['minimum_questions'] or metrics['clear_views'] < gates['minimum_clear_unique_views']
            or metrics['clear_fraction'] < gates['minimum_clear_fraction'] or metrics['unresolved_critical_views']):
        return 'inconclusive'
    if metrics['false_credits'] > gates['maximum_false_credits'] or metrics['missed_correct'] > gates['maximum_missed_correct']:
        return 'hold_for_separate_scorer_validation'
    return gates['pass_status']


def report(output, path):
    started = monotonic()
    output,seal = check_seal(output)
    protocol = read(PROTOCOL)
    lock_path = output/'sealed/extraction-lock.json'
    lock = read(lock_path)
    gold_path = output/'review/gold-packet.json'
    packet = read(gold_path)
    if packet['extraction_lock_sha256'] != digest(lock_path) or lock['seal_sha256'] != digest(output/'seal.json'):
        raise ValueError('Prior extraction lock changed')
    data = judgments(path,'gold',digest(gold_path),packet['cases'])
    if data.get('extraction_lock_sha256') != digest(lock_path):
        raise ValueError('Gold judgments must bind the extraction lock')
    extracted = {r['case_id']:r for r in lock['judgments']['rows']}
    keys = read(output/'sealed/reference-key.json')
    blind = read(output/'review/extraction-packet.json')
    expected_cases = [dict(c,extracted_answer=extracted[c['case_id']]['answer'],
        extraction_state=extracted[c['case_id']]['extraction_state'],gold_answer=keys[c['case_id']]['gold_answer'])
        for c in blind['cases']]
    if packet['cases'] != expected_cases:
        raise ValueError('Gold packet differs from the sealed extraction/reference data')
    independent = all(d['annotation_origin']=='independent_human' and d['independence_attested'] and d['blinding_attested']
                      for d in (lock['judgments'],data))
    metrics = dict(questions=len({v['prompt_id'] for v in keys.values()}),unique_views=len(keys),clear_views=0,
        unresolved_critical_views=0,false_credits=0,missed_correct=0,unparseable_complete_correct=0,
        unfinished_views=0,independently_attested=independent)
    details=[]
    for r in data['rows']:
        if monotonic()-started > protocol['audit']['cpu_wall_seconds']:
            raise TimeoutError('Diagnostic report exceeded CPU budget')
        e,k = extracted[r['case_id']],keys[r['case_id']]
        clear = not (r['uncertain'] or e['uncertain'] or r['reference_disputed'] or r['verdict']=='uncertain')
        if clear and r['verdict']=='correct' and e['extraction_state']!='complete_answer':
            raise ValueError('Correctness cannot invent an answer absent at the extraction lock')
        if clear and r['verdict']=='no_complete_answer' and e['answer'] is not None:
            raise ValueError('Gold-stage answer presence contradicts extraction lock')
        if clear and e['extraction_state'] in ('unfinished_reasoning','no_answer') and r['verdict']!='no_complete_answer':
            raise ValueError('An absent answer must remain distinct from an explicit incorrect answer')
        recorded = k['mappings'][0]['reward']
        correct = r['verdict']=='correct'
        metrics['clear_views'] += clear
        metrics['unresolved_critical_views'] += k['primary_critical'] and not clear
        metrics['false_credits'] += clear and recorded==1 and not correct
        metrics['missed_correct'] += clear and recorded==0 and correct
        metrics['unparseable_complete_correct'] += clear and correct and k['mappings'][0]['status']=='unparseable'
        metrics['unfinished_views'] += clear and e['extraction_state']=='unfinished_reasoning'
        details.append(dict(case_id=r['case_id'],clear=clear,recorded_reward=recorded,reviewed_correct=correct if clear else None,
                            mappings=k['mappings'],extraction_state=e['extraction_state']))
    metrics['clear_fraction']=metrics['clear_views']/metrics['unique_views']
    result=dict(metrics=metrics,decision=assess(metrics,protocol['audit']['gates']),cases=details,
        annotation_scope='targeted overlapping diagnostic sample; independence is reviewer-attested, not authenticated',
        can_execute_gpu=False,can_promote_method=False,historical_results_changed=False,new_model_tokens=0,
        extraction_lock_sha256=digest(lock_path),gold_judgments_sha256=digest(path))
    write_new(output/'diagnostic-report.json',result)
    return {k:v for k,v in result.items() if k!='cases'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','lock-extraction','reveal-gold','report'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--judgments',type=Path)
    a=p.parse_args()
    if a.command=='prepare': result=prepare(a.archive,a.output)
    elif a.command=='lock-extraction': result=lock_extraction(a.output,a.judgments)
    elif a.command=='reveal-gold': result=reveal_gold(a.output)
    else: result=report(a.output,a.judgments)
    print(json.dumps(result,indent=2))
