"""Execute or resume a single registered DEV-015 trajectory on CUDA."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import subprocess
from time import monotonic

import torch
from learning_controls import ROOT, identity, save, sha
from methods.probe_reuse import step_cap
from research.dev015_archives import archive_boundary
from research.dev015_runtime import evaluate, policy, train
from training_checkpoint import load_checkpoint, save_checkpoint

SPEC = ROOT/'research/dev015_protocol.json'
MANIFEST = ROOT/'research/dev015_manifest.json'


def read(path):
    return json.loads(Path(path).read_text())


def verify_rows(data, manifest):
    if set(data) != {'train','evaluation'}:
        raise ValueError('Missing study split')
    seen_ids, seen_text = set(), set()
    for role in ('train','evaluation'):
        for row, seal in zip(data[role],manifest[role],strict=True):
            norm = hashlib.sha256(' '.join(row['problem'].casefold().split()).encode()).hexdigest()
            if (row['prompt_id'] != seal['prompt_id'] or norm != seal['problem_sha256']
                    or row['level'] != seal['level'] or row['prompt_id'] in seen_ids or norm in seen_text
                    or hashlib.sha256(row['gold_answer'].encode()).hexdigest() != seal['gold_sha256']):
                raise ValueError('Overlapping or changed data')
            seen_ids.add(row['prompt_id']); seen_text.add(norm)


def run(data_file, seed, arm, output, resume=False):
    spec=read(SPEC); manifest=read(MANIFEST); data=read(data_file)
    if seed not in spec['seeds'] or arm not in spec['arms']:
        raise ValueError('Unregistered trajectory')
    verify_rows(data,manifest)
    if sha(MANIFEST) != spec['manifest_sha256']:
        raise ValueError('Unexpected study population')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','diff','--quiet','HEAD'],cwd=ROOT,check=True)
    ids=dict(protocol=sha(SPEC),manifest=sha(MANIFEST),source=source,seed=str(seed),arm=arm)
    output.mkdir(parents=True,exist_ok=resume)
    path=output/'draws.jsonl'
    started=monotonic()
    context=policy(seed)
    backend,model,tokenizer,optimizer=context
    resources=backend.resources()
    torch.cuda.reset_peak_memory_stats()
    order=list(data['train']); random.Random(seed+spec['order_seed_offset']).shuffle(order)
    state=dict(status='running',step=0,updates=[],evaluations={},train_tokens=0,eval_tokens=0,
               resources=resources,identities=ids,initial_adapter=identity(model),seconds=0,peak_bytes=0)
    ledger=dict(limit=spec['max_generated_per_arm'],generated_tokens=0,input_tokens=0,pending=None)
    prior_time=0
    if resume:
        last=read(output/'progress.json')
        if last['complete']: raise ValueError('Trajectory is complete')
        checkpoint=output/last['checkpoint']
        if sha(checkpoint/'manifest.json')!=last['sha256']: raise ValueError('Checkpoint changed')
        saved,receipt=load_checkpoint(checkpoint,model,optimizer,ids)
        if (saved['ledger']!=read(output/'ledger.json') or saved['ledger']['pending'] is not None
                or sha(path)!=receipt['rollout_sha256'] or saved['resources']!=resources):
            raise ValueError('Cannot rewind an advanced log, expenditure or runtime')
        state=saved; ledger=state['ledger'].copy();prior_time=state['seconds']
    ledger['path']=str(output/'ledger.json')
    if not resume: save(output/'ledger.json',{k:v for k,v in ledger.items() if k!='path'})

    def snapshot(final=False):
        state['ledger']={k:v for k,v in ledger.items() if k!='path'}
        state['seconds']=prior_time+monotonic()-started
        state['peak_bytes']=max(state['peak_bytes'],torch.cuda.max_memory_allocated())
        state['adapter']=identity(model)
        if state['train_tokens']+state['eval_tokens']!=ledger['generated_tokens']:
            raise ValueError('Training and evaluation spend failed reconciliation')
        tag=f"step-{state['step']:03d}"
        digest=save_checkpoint(output/tag,model,optimizer,deepcopy(state),ids,path)
        save(output/'progress.json',dict(checkpoint=tag,sha256=digest,complete=final,
                                        step=state['step'],train_tokens=state['train_tokens']))
        save(output/'summary.json',state)

    with path.open('a' if resume else 'x',buffering=1) as log:
        def score(target):
            result=evaluate(context,data['evaluation'],state['step'],spec['answer_cap'],
                            spec['eval_batch'],ledger,log)
            result.update(train_tokens=state['train_tokens'],step=state['step'])
            state['evaluations'][str(target)]=result
            state['eval_tokens']+=result['generated']

        if not resume:
            score(0)
            snapshot()
            archive_boundary(output,output.parent/'archives',f'{output.name}-0')
        for target in spec['targets']:
            if str(target) in state['evaluations']: continue
            while (cap:=step_cap(state['train_tokens'],target,spec['answer_cap'])):
                step=state['step']+1
                if 2*step>len(order) or prior_time+monotonic()-started>spec['max_seconds_per_arm']:
                    raise RuntimeError('Registered prompt or time limit reached')
                rows=order[2*step-2:2*step]
                result=train(context,rows,arm,seed,step,cap,ledger,log,output/'decision.json')
                state['step']=step
                state['updates'].append(result); state['train_tokens']+=result['generated']
                reached=step_cap(state['train_tokens'],target,spec['answer_cap'])==0
                final=reached and target==spec['targets'][-1]
                if reached: score(target)
                if final: state['status']='complete'
                snapshot(final)
                if reached:
                    archive_boundary(output,output.parent/'archives',f'{output.name}-{target}')
                print('STEP',step,state['train_tokens'],'target',target,flush=True)
    return state


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('data',type=Path)
    parser.add_argument('seed',type=int); parser.add_argument('arm');parser.add_argument('output',type=Path)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    run(args.data,args.seed,args.arm,args.output,args.resume)
