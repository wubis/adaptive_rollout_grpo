"""Reconcile the complete downloaded CUDA attempt against source, raw draws and snapshots."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from random import Random
import zipfile

from tokenizers import Tokenizer
from research.analyze_dev014 import analyze
from research.dev013_audit import extract, rational
from research.dev013_inputs import ROOT, digest
from research.run_dev013 import TOKENIZER_SHA
from verifier import parse_answer
from verifier_v2 import grade_answer


def verify(archive, tokenizer_path):
    spec_path=ROOT/'research/dev014_protocol.json'
    spec=json.loads(spec_path.read_text())
    prompts={r['prompt_id']:r for r in json.loads((ROOT/'calibration_study.json').read_text())['calibration']}
    selected=sorted(prompts);Random(spec['split_seed']).shuffle(selected);selected=selected[:spec['questions']]
    fixture=[json.loads(line) for line in (ROOT/'validation_smoke.jsonl').read_text().splitlines()]
    smoke=[r for r in fixture if r['prompt_id'] in ('math-algebra-train-3','math-algebra-train-5')]
    plan=[(q,'smoke',8,spec['smoke_seed']+i,128) for i,q in enumerate(smoke)]
    for i,p in enumerate(selected):
        for role,phase,n in [(0,'history',4),(1,'fresh',8),(2,'reference-0',8),(3,'reference-1',8),(4,'reference-2',8)]:
            plan.append((prompts[p],phase,n,spec['sample_seed']+10*i+role,spec['cap']))
    if digest(tokenizer_path)!=TOKENIZER_SHA: raise ValueError('Wrong pinned tokenizer')
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    counts=Counter(); tokens=Counter(); inputs=Counter(); literal=Counter(); short=Counter(); last4=Counter()
    backward_counts=Counter(); backward_tokens=Counter()
    covered_by_prompt=Counter()
    with zipfile.ZipFile(archive) as z:
        if z.testzip(): raise ValueError('Archive CRC failure')
        report=json.loads(z.read('run/summary.json')); ledger=json.loads(z.read('run/ledger.json'))
        sources=json.loads(z.read('source-manifest.json'))
        if (report['source_manifest']!=sources or report['questions']!=selected or report['config_sha256']!=digest(spec_path)
                or any(digest(ROOT/name)!=value for name,value in sources.items())):
            raise ValueError('Execution source or selection identity differs')
        raw=z.read('run/rollouts.jsonl').splitlines(keepends=True)
        rows=[json.loads(line) for line in raw]
        if len(rows)!=sum(n for _,_,n,_,_ in plan): raise ValueError('Incomplete registered response matrix')
        offset=0
        for q,phase,n,seed,cap in plan:
            gold=parse_answer(q['gold_answer']); exact_gold=rational(q['gold_answer'])
            prompt='Solve the problem and put the final answer in \\boxed{}.\n\n'+f'Problem: {q["problem"]}\nSolution:'
            inputs[phase]+=n*len(tokenizer.encode(prompt).ids)
            for i,r in enumerate(rows[offset:offset+n]):
                if (r['prompt_id'],r['phase'],r['seed'],r['index'])!=(q['prompt_id'],phase,seed,i):
                    raise ValueError('Draw identity, order or seed differs')
                cost=len(r['ids'])
                if not 1<=cost<=cap or cost!=len(r['old_logps']) or not all(map(math.isfinite,r['old_logps'])):
                    raise ValueError('Invalid token or log-probability ledger')
                if tokenizer.decode(r['ids'],skip_special_tokens=True)!=r['completion']:
                    raise ValueError('Token sequence differs from logged response')
                g=grade_answer(r['completion'],q['problem'],gold,truncated=r['truncated'])
                if (g.reward,g.status)!=(r['reward'],r['status']): raise ValueError('Recomputed reward/status differs')
                answer=extract(r['completion'],r['truncated'])
                if answer is not None and exact_gold is not None:
                    literal['covered']+=1; literal['strict_correct']+=answer==exact_gold
                    literal['disagreements']+=int(answer==exact_gold)!=g.reward
                    if phase != 'smoke':
                        covered_by_prompt[q['prompt_id']] += 1
                counts[g.status]+=1; counts['truncated']+=r['truncated']; tokens[phase]+=cost
                short[q['prompt_id'],phase]+=cost
                if phase=='fresh' and i>=4:last4[q['prompt_id']]+=cost
            block=rows[offset:offset+n]
            if phase!='smoke':
                chunks=[block[:2],block[2:]] if phase=='history' else [block]
                for chunk in chunks:
                    if len({r['reward'] for r in chunk})==2:
                        backward_counts[phase]+=len(chunk)
                        backward_tokens[phase]+=sum(len(r['ids']) for r in chunk)
            offset+=n
        for r in report['prompts']:
            pid=r['prompt_id']
            if (short[pid,'history']!=r['history_tokens'] or short[pid,'fresh']!=r['fresh_tokens']
                    or last4[pid]!=r['extra_tokens'] or sum(short[pid,'reference-'+str(i)] for i in range(3))!=r['reference_tokens']):
                raise ValueError('Question-level costs differ')
        adapter_hashes = {}
        for step,(folder,field,n) in enumerate([('initial','initial_checkpoint',0),('trained','smoke_checkpoint',16)]):
            prefix=f'run/{folder}/'; data=z.read(prefix+'manifest.json'); manifest=json.loads(data)
            if (manifest['step']!=step or hashlib.sha256(data).hexdigest()!=report[field]
                    or manifest['identities']!={'protocol':digest(spec_path)}
                    or hashlib.sha256(b''.join(raw[:n])).hexdigest()!=manifest['rollout_sha256']
                    or any(hashlib.sha256(z.read(prefix+k)).hexdigest()!=h for k,h in manifest['files'].items())):
                raise ValueError('Checkpoint member, protocol or rollout-prefix identity differs')
            adapter_hashes[folder] = manifest['files']['weights.pt']
        if (adapter_hashes['initial'] == adapter_hashes['trained'] or report['optimizer_updates'] != 1
                or report['smoke']['optimizer_steps'] != 1):
            raise ValueError('Fixed-eight smoke update was not completed')
        if (sum(tokens.values())!=ledger['generated_tokens'] or sum(inputs.values())!=ledger['input_tokens']
                or ledger['pending'] is not None or tokens['smoke']!=report['smoke']['optimized_tokens']):
            raise ValueError('Consumption or smoke-update reconciliation failed')
        boundary=json.loads(z.read('run/progress.json'))
        if (boundary['rollouts_sha256']!=hashlib.sha256(b''.join(raw)).hexdigest()
                or boundary['ledger_sha256']!=hashlib.sha256(z.read('run/ledger.json')).hexdigest()):
            raise ValueError('Last clean boundary differs from terminal data')
    responses_per_prompt = spec['history_size'] + spec['fresh_size'] + spec['reference_size']
    literal['fully_covered_measurement_prompts'] = sum(
        covered_by_prompt[pid] == responses_per_prompt for pid in selected
    )
    return dict(archive_sha256=digest(archive),verified_responses=len(rows),tokens_by_role=dict(tokens),
                input_by_role=dict(inputs),recorded_status_counts=dict(counts),strict_literal=dict(literal),
                checkpoint_hashes_verified=2,adapter_checkpoint_sha256=adapter_hashes,
                diagnostic_backward_passes=dict(backward_counts),
                diagnostic_backward_completion_tokens=dict(backward_tokens),statistics=analyze(report,spec),execution=report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('tokenizer',type=Path);args=p.parse_args()
    print(json.dumps(verify(args.archive,args.tokenizer),indent=2,allow_nan=False))
