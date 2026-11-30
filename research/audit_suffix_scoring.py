"""Export a blinded, hash-bound audit of fresh paired short/long responses.

This reads recorded grades without regrading or changing any collection label.
Targeted strata diagnose failures; only the separately identified uniform random
component could support a prevalence estimate after independent adjudication.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'suffix-scoring-audit-v1'
STATUSES = ('correct', 'incorrect', 'unparseable')


def digest(value):
    return sha256(value).hexdigest()


def dumps(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'


def verify_frozen_scorer(config):
    """Fail before export if recorded grades cannot be tied to the frozen sources."""
    if config.get('verifier') != 'final-answer-v2':
        raise ValueError('Audit requires the frozen final-answer-v2 scorer contract')
    frozen = {'verifier_v2.py': config.get('verifier_sha256'),
              'verifier.py': config.get('verifier_dependency_sha256')}
    actual = {name:digest((ROOT/name).read_bytes()) for name in frozen}
    for name, expected in frozen.items():
        if not isinstance(expected, str) or actual[name] != expected:
            raise ValueError(f'Frozen scorer source identity mismatch: {name}')
    return actual


def validate_pairs(config, rows):
    """Check pair identities and exact token-prefix coupling without a tokenizer."""
    prompts = {p['prompt_id']: p for p in config['prompts']}
    if len(prompts) != len(config['prompts']) or not prompts:
        raise ValueError('Missing or duplicate prompt manifest')
    seen = set()
    for row in rows:
        key = (row['prompt_id'], row['completion_index'])
        if (key[0] not in prompts or type(key[1]) is not int or not 0 <= key[1] < 8
                or key in seen):
            raise ValueError('Unknown or duplicate paired response')
        seen.add(key)
        for name in ('short', 'long'):
            side = row[name]
            if (not isinstance(side['completion'], str)
                    or type(side['reward']) is not int or side['reward'] not in (0, 1)
                    or side['verifier_status'] not in STATUSES
                    or side['reward'] != int(side['verifier_status'] == 'correct')
                    or type(side['truncated']) is not bool
                    or type(side['generated_tokens']) is not int
                    or side['generated_tokens'] < 1
                    or len(side['token_ids']) != side['generated_tokens']
                    or any(type(t) is not int or t < 0 for t in side['token_ids'])):
                raise ValueError('Invalid recorded paired response')
        short, long = row['short'], row['long']
        if (short['token_ids'] != long['token_ids'][:short['generated_tokens']]
                or short['generated_tokens'] > long['generated_tokens']
                or row['generated_tokens'] != long['generated_tokens']
                or row['token_ids'] != long['token_ids']):
            raise ValueError('Short endpoint is not the recorded long token prefix')
    if not rows:
        raise ValueError('No paired responses to audit')
    return prompts


def possible_unclosed_math(text):
    """A diagnostic flag only; it never repairs text or determines a reward."""
    dollars = sum(text[i] == '$' and (i == 0 or text[i-1] != '\\') for i in range(len(text)))
    return (dollars % 2 == 1 or text.count(r'\[') != text.count(r'\]')
            or text.count(r'\(') != text.count(r'\)'))


def strata_for(row):
    a, b = row['short'], row['long']
    result = []
    if a['reward'] == 0 and b['reward'] == 1:
        result.append('reward_recovery')
    elif a['reward'] == 1 and b['reward'] == 0:
        result.append('reward_reversal')
    elif a['reward'] == b['reward'] == 1:
        result.append('unchanged_correct')
    else:
        result.append('unchanged_zero_reward')
    if (a['verifier_status'] == 'unparseable') != (b['verifier_status'] == 'unparseable'):
        result.append('parseability_changed')
    if a.get('answer_source') != b.get('answer_source'):
        result.append('extraction_source_changed')
    if a['truncated'] and a['reward'] == 1:
        result.append('complete_answer_at_short_cap')
    if possible_unclosed_math(a['completion']) or possible_unclosed_math(b['completion']):
        result.append('possible_unclosed_math')
    # Lexical flags are deliberately broad and are evaluated only after collection.
    boundary_markers = ('Human:', 'User:', 'Another problem', 'Next problem', '\n\nSolve ')
    if any(marker.casefold() in b['completion'].casefold() for marker in boundary_markers):
        result.append('possible_task_boundary')
    return result


def gate_critical_selection(config, rows, analysis):
    """Cover the complete scored evidence for the frozen all-fail recovery gate."""
    indexed = {(r['prompt_id'], r['completion_index']): r for r in rows}
    questions = {q['prompt_id']: q for q in analysis['questions']}
    prompt_ids = {p['prompt_id'] for p in config['prompts']}
    if len(questions) != len(analysis['questions']) or set(questions) != prompt_ids:
        raise ValueError('Analysis questions do not match the collection manifest')
    critical = defaultdict(list)
    for pid in sorted(prompt_ids):
        if any((pid, i) not in indexed for i in range(4)):
            raise ValueError('Analysis gate prefix is absent from available collection')
        prefix = [indexed[(pid, i)]['short'] for i in range(4)]
        initial_correct = sum(v['reward'] for v in prefix)
        question = questions[pid]
        if question['initial_correct'] != initial_correct:
            raise ValueError('Analysis initial rewards do not match paired responses')
        eligible_uniform = initial_correct in (0, 4) and any(v['truncated'] for v in prefix)
        if question['eligible_uniform_truncated'] != eligible_uniform:
            raise ValueError('Analysis eligibility does not match common short prefix')
        if not eligible_uniform or initial_correct != 0:
            continue
        for i in range(4):
            critical[(pid, i)].append('gate_common_prefix_short')
        for arm, view_name, allowed in [('extension', 'long', range(4)),
                                        ('restart', 'short', range(4, 8))]:
            seen = set()
            for action in question[arm]['actions']:
                index = action['index']
                if type(index) is not int or index not in allowed or index in seen or (pid, index) not in indexed:
                    raise ValueError('Analysis contains an invalid or missing selected action')
                seen.add(index)
                if action['after_reward'] != indexed[(pid, index)][view_name]['reward']:
                    raise ValueError('Analysis action reward does not match paired response')
                critical[(pid, index)].append(f'gate_{arm}_{view_name}_action')
    # Every reversal matters for interpreting answer stability, not only two samples.
    for key, row in indexed.items():
        if row['short']['reward'] == 1 and row['long']['reward'] == 0:
            critical[key].append('all_reward_reversals_both_views')
    return dict(critical)


def build_audit(config, rows, provenance, *, seed=907, per_stratum=2, random_pairs=12,
                critical=None):
    if (type(seed) is not int or type(per_stratum) is not int or not 1 <= per_stratum <= 4
            or type(random_pairs) is not int or not 1 <= random_pairs <= 20):
        raise ValueError('Audit requires a bounded targeted and random sample')
    prompts = validate_pairs(config, rows)
    indexed = {(r['prompt_id'], r['completion_index']): r for r in rows}
    keys = sorted(indexed)
    rng = Random(seed)
    # Draw from the ENTIRE available population before any targeted selection.
    random_keys = set(rng.sample(keys, min(random_pairs, len(keys))))
    families = defaultdict(list)
    for key in keys:
        for label in strata_for(indexed[key]):
            families[label].append(key)
    targeted = defaultdict(list)
    for label in sorted(families):
        for key in rng.sample(families[label], min(per_stratum, len(families[label]))):
            targeted[key].append(label)
    critical = critical or {}
    if not set(critical) <= set(indexed):
        raise ValueError('Critical audit response is not in the collection')
    selected = sorted(random_keys | set(targeted) | set(critical))
    Random(seed+1).shuffle(selected)
    cases, references, templates = [], [], []
    for number, key in enumerate(selected, 1):
        row = indexed[key]
        prompt = prompts[key[0]]
        case_id = f'pair-{number:03d}'
        sides = {name:dict(completion=row[name]['completion'], truncated=row[name]['truncated'],
                            generated_tokens=row[name]['generated_tokens'],
                            completion_sha256=digest(row[name]['completion'].encode()),
                            token_ids_sha256=digest(json.dumps(row[name]['token_ids'], separators=(',', ':')).encode()))
                 for name in ('short', 'long')}
        cases.append(dict(case_id=case_id, problem=prompt['problem'], **sides))
        references.append(dict(case_id=case_id, prompt_id=key[0], completion_index=key[1],
            reference_answer=prompt.get('gold_answer'),
            uniform_random_component=key in random_keys,
            targeted_strata=targeted.get(key, []),
            gate_critical_reasons=critical.get(key, []),
            recorded={name:{k:row[name].get(k) for k in ['reward','verifier_status','answer','answer_source']}
                      for name in ('short','long')}))
        templates.append(dict(case_id=case_id, short_extracted_original_task_answer=None,
            long_extracted_original_task_answer=None, short_reviewed_reward=None,
            long_reviewed_reward=None, rationale=None, reviewer=None,
            independent_human_confirmation=False))
    packet = dict(version=VERSION, provenance=provenance, judgment_status='pending',
        can_advance=False, cases=cases,
        instructions=[
            'Complete and lock the short-view judgments before opening long-packet.json or the reference key.',
            'Never use the long continuation to repair, infer or complete an answer missing from the short view.',
            'Extract each intended original-task answer from problem and response before consulting the reference key.',
            'Record extraction and completion/task-boundary judgments before checking mathematical correctness.',
            'Do not repair an incomplete delimiter by inspecting the gold answer.',
            'A complete answer can remain valid when generation later hits its cap.',
            'A longer response can change the selected task/answer; inspect every sampled reward reversal.',
            'The packet contains no automated scores or selection-stratum labels; these are in reference-key.json.',
            'All judgments are evaluation annotations; never feed this packet or its key into allocation.',
        ])
    key = dict(version=VERSION, provenance=provenance, judgment_status='pending', can_advance=False,
        sampling=dict(seed=seed, per_stratum=per_stratum, random_pairs_requested=random_pairs,
            uniform_random_pairs=len(random_keys), population_pairs=len(rows), selected_pairs=len(selected),
            gate_critical_pairs=len(critical),
            gate_critical_coverage=('complete_for_hash_matched_analysis' if provenance.get('analysis_sha256') else 'not_assessed'),
            stratum_population={name:len(values) for name, values in sorted(families.items())},
            incomplete_collection=len(rows) != len(prompts)*8,
            judgment_status='pending', can_advance=False,
            limits=['Targeted rows are not a random prevalence sample.',
                    'Random pairs are sampled from available responses; an incomplete run does not represent all planned generation.',
                    'No independent adjudication is implied by exporting an audit.']),
        references=references)
    template = dict(version=VERSION, provenance=provenance, scope='pending_post_collection_audit',
                    judgment_status='pending', can_advance=False, short_judgments_locked=False,
                    judgments=templates)
    return packet, key, template


def export_audit(run_dir, output_dir, *, seed=907, per_stratum=2, random_pairs=12):
    if output_dir.exists():
        raise FileExistsError('Choose a new audit output directory')
    raw_path, config_path = run_dir/'rollouts.jsonl', run_dir/'config.json'
    raw, config_raw = raw_path.read_bytes(), config_path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    config = json.loads(config_raw)
    scorer_sources = verify_frozen_scorer(config)
    analysis_raw = (run_dir/'analysis.json').read_bytes()
    analysis = json.loads(analysis_raw)
    if (analysis.get('cache_sha256') != digest(raw)
            or analysis.get('config_sha256') != digest(config_raw)):
        raise ValueError('Analysis is not bound to this raw collection and configuration')
    validate_pairs(config, rows)
    critical = gate_critical_selection(config, rows, analysis)
    provenance = dict(raw_sha256=digest(raw), config_sha256=digest(config_raw),
        analysis_sha256=digest(analysis_raw),
        exporter_sha256=digest(Path(__file__).read_bytes()),
        scorer_source_sha256=scorer_sources,
        scorer_source_verification='matches_frozen_collection_config',
        note='Recorded labels only; frozen scorer source identities verified, but exporter does not execute the scorer or adjudicate any answer.')
    packet, key, template = build_audit(config, rows, provenance,
        seed=seed, per_stratum=per_stratum, random_pairs=random_pairs, critical=critical)
    # Physical separation prevents suffix/reference information appearing in the
    # first extraction task. The long packet is opened only after short lock-in.
    long_packet = dict(packet, review_stage='long_after_short_judgments_locked',
        cases=[{k:v for k,v in case.items() if k != 'short'} for case in packet['cases']])
    packet = dict(packet, review_stage='short_first',
        cases=[{k:v for k,v in case.items() if k != 'long'} for case in packet['cases']])
    files = {'packet.json':dumps(packet), 'long-packet.json':dumps(long_packet),
             'reference-key.json':dumps(key),
             'judgments.template.json':dumps(template)}
    manifest = dict(version=VERSION, provenance=provenance, judgment_status='pending',
                    can_advance=False,
                    output_sha256={name:digest(text.encode()) for name, text in files.items()})
    files['manifest.json'] = dumps(manifest)
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, text in files.items():
        (output_dir/name).write_text(text)
    return manifest, key['sampling']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=907)
    parser.add_argument('--per-stratum', type=int, default=2)
    parser.add_argument('--random-pairs', type=int, default=12)
    args = parser.parse_args()
    if not args.output_dir.resolve().is_relative_to((ROOT/'artifacts').resolve()):
        parser.error('Audit responses and labels belong under ignored artifacts/')
    _, sampling = export_audit(args.run_dir, args.output_dir, seed=args.seed,
                               per_stratum=args.per_stratum, random_pairs=args.random_pairs)
    print(dumps(sampling), end='')


if __name__ == '__main__':
    main()
