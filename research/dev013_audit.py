"""Score reproduction and reference-blind terminal-literal extraction for DEV-013."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
from random import Random
import re

from research import audit_learning_scores as review
from research.dev013_inputs import ROOT, PROTOCOL, digest, load
from verifier import BOX, NEW_PROBLEM, parse_answer
from verifier_v2 import TASK, grade_answer

VERSION = 'terminal-rational-v1'
NUMBER = r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)'
FRAC = r'([+-]?)\\(?:d|t)?frac\s*\{\s*([+-]?[0-9]+)\s*\}\s*\{\s*([+-]?[0-9]+)\s*\}'
TERMINAL = re.compile(r'\\boxed\s*\{\s*(?P<num>' + FRAC + '|' + NUMBER +
                      r'(?:\s*/\s*[+-]?[0-9]+)?)\s*\}(?:\s|\$|\\\]|\\\)|[.!])*\Z')


def rational(text):
    text = text.strip()
    match = re.fullmatch(FRAC, text)
    if match:
        sign, top, bottom = match.groups()
        return Fraction((-1 if sign == '-' else 1) * int(top), int(bottom)) if int(bottom) else None
    if re.fullmatch(NUMBER + r'(?:\s*/\s*[+-]?[0-9]+)?', text):
        left, _, right = text.partition('/')
        if right and not int(right):
            return None
        return Fraction(left.strip()) / (int(right) if right else 1)
    return None


def extract(text, truncated):
    if truncated or len(BOX.findall(text)) != 1 or NEW_PROBLEM.search(text) or TASK.search(text):
        return None
    terminal = TERMINAL.search(text)
    return rational(terminal['num']) if terminal else None


def audit(cache, output):
    spec, prompts, groups, (_, _, decision) = load(cache)
    output = review.artifact(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    selected = []
    narrow = {}
    for pid, rows in groups.items():
        prompt = prompts[pid]
        gold = parse_answer(prompt['gold_answer'])
        numeric = rational(prompt['gold_answer'])
        if numeric is not None:
            narrow[pid] = []
        for row in rows:
            grade = grade_answer(row['completion'], prompt['problem'], gold, truncated=row['truncated'])
            if (grade.reward, grade.status) != (row['reward'], row['verifier_status']):
                raise ValueError(f'v2 reproduction failed at {pid}/{row["completion_index"]}')
            counts['reproduced'] += 1
            counts[grade.status] += 1
            counts['truncated'] += row['truncated']
            answer = extract(row['completion'], row['truncated'])
            eligible = answer is not None and numeric is not None
            mismatch = eligible and int(answer == numeric) != grade.reward
            if eligible:
                counts['covered'] += 1
                counts['covered_correct'] += answer == numeric
                counts['missed_literal'] += mismatch and grade.reward == 0
                counts['false_credit_literal'] += mismatch and grade.reward == 1
            if numeric is not None:
                narrow[pid].append(int(eligible and answer == numeric))
            if mismatch or (pid in decision and row['completion_index'] == 0):
                selected.append((prompt, row))
    Random(spec['audit_shuffle_seed']).shuffle(selected)
    cases, keys = [], {}
    for i, (prompt, row) in enumerate(selected, 1):
        case_id = f'case-{i:03}'
        cases.append(dict(case_id=case_id, problem=prompt['problem'], completion=row['completion'],
                          truncated=row['truncated']))
        keys[case_id] = dict(prompt_id=row['prompt_id'], completion_index=row['completion_index'],
                             gold_answer=prompt['gold_answer'], recorded_reward=row['reward'])
    public, sealed = output/'review', output/'sealed'
    public.mkdir(); sealed.mkdir()
    packet = public/'extraction-packet.json'
    review.write_new(packet, dict(stage='extraction', cases=cases))
    form = public/'extraction-template.json'
    review.write_new(form, review.template('extraction', digest(packet), cases))
    review.bundle(output/'blind-review.zip', [packet, form])
    review.write_new(sealed/'key.json', keys)
    review.write_new(sealed/'literal-events.json', narrow)
    summary = dict(version=VERSION, protocol_sha256=digest(PROTOCOL), cache_sha256=digest(cache),
                   extraction_packet_sha256=digest(packet), key_sha256=digest(sealed/'key.json'),
                   literal_events_sha256=digest(sealed/'literal-events.json'), numeric_reference_prompts=len(narrow),
                   counts=dict(counts), pending_blind_cases=len(cases), independent_reviews=0)
    review.write_new(output/'summary.json', summary)
    return summary


def reveal(output, form):
    output = review.artifact(output)
    seal = review.read(output/'summary.json')
    packet, key = output/'review/extraction-packet.json', output/'sealed/key.json'
    if digest(packet) != seal['extraction_packet_sha256'] or digest(key) != seal['key_sha256']:
        raise ValueError('Packet identity mismatch')
    cases = review.read(packet)['cases']
    locked = review.judgments(form, 'extraction', digest(packet), cases)
    lockfile = output/'sealed/extraction-lock.json'
    if lockfile.exists():
        if review.read(lockfile) != locked:
            raise ValueError('A different extraction is already locked')
    else:
        review.write_new(lockfile, locked)
    answers = {r['case_id']: r for r in locked['rows']}
    keys = review.read(key)
    gold_cases = [dict(c, extracted_answer=answers[c['case_id']]['answer'],
                       gold_answer=keys[c['case_id']]['gold_answer']) for c in cases]
    gold_packet = output/'review/gold-packet.json'
    review.write_new(gold_packet, dict(stage='gold', extraction_lock_sha256=digest(lockfile), cases=gold_cases))
    review.write_new(output/'review/gold-template.json', review.template('gold', digest(gold_packet), gold_cases, digest(lockfile)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('prepare'); make.add_argument('cache', type=Path); make.add_argument('output', type=Path)
    gold = sub.add_parser('reveal'); gold.add_argument('output', type=Path); gold.add_argument('form', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(audit(args.cache, args.output), indent=2))
    else:
        reveal(args.output, args.form)
