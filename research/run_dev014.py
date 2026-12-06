"""Bounded, per-prompt checkpointed CUDA gradient measurement for DEV-014."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

os.environ.setdefault('USE_TF','0')
import torch
from fixed8 import group_advantages
from learning_controls import collected, identity, init_metrics, save
from memory_checkpointing import enable, update
from methods.gradient_disagreement import combine, mse_reduction, priority
from research.dev013_inputs import ROOT, digest, load
from smoke_fixed8 import (Completion, LOGPROB_TOLERANCE, MODEL_REVISION, completion_logps,
                          load_fixture, load_policy, make_optimizer)
from training_checkpoint import load_checkpoint, save_checkpoint
from verifier import parse_answer
from verifier_v2 import grade_answer

SPEC = ROOT/'research/dev014_protocol.json'


def sync_time():
    torch.cuda.synchronize()
    return time.monotonic()


def sample(model, tokenizer, question, n, cap, seed, ledger, phase, log):
    torch.manual_seed(seed)
    start = sync_time()
    prompt, answers, inputs = collected(model,tokenizer,question['problem'],n,cap,ledger,
                                        phase=phase,microbatch=min(4,n))
    elapsed = sync_time()-start
    gold = parse_answer(question['gold_answer'])
    rewards = []
    for i,c in enumerate(answers):
        g = grade_answer(c.text,question['problem'],gold,truncated=c.truncated)
        rewards.append(g.reward)
        log.write(json.dumps(dict(prompt_id=question['prompt_id'],phase=phase,index=i,seed=seed,completion=c.text,
                                  ids=c.ids.tolist(),old_logps=c.old_logps.tolist(),reward=g.reward,status=g.status,
                                  truncated=c.truncated))+'\n')
    return prompt, answers, rewards, elapsed, inputs


def gradients(model, prompt, answers, rewards, params, *, also_four=False):
    """Each needed token-mean score gets one backward, even for nested 4 and 8."""
    sizes = [len(answers)] + ([4] if also_four else [])
    needed = set()
    for n in sizes:
        if len(set(rewards[:n])) == 2:
            needed.update(range(n))
    dim = sum(p.numel() for p in params)
    zero = torch.zeros(dim)
    scores = [zero]*len(answers)
    max_error = 0.
    model.train()
    try:
        for i in sorted(needed):
            c = answers[i]
            logps = completion_logps(model,prompt,c.ids)
            if c.old_logps is not None:
                error = (logps.detach()-c.old_logps).abs().max().item()
                if not math.isfinite(error) or error > LOGPROB_TOLERANCE:
                    raise RuntimeError(f'Old/current log-probability discrepancy {error}')
                max_error = max(max_error,error)
            grad = torch.autograd.grad(logps.mean(),params)
            scores[i] = torch.cat([x.detach().flatten() for x in grad]).cpu()
            if not scores[i].isfinite().all():
                raise ValueError('Nonfinite response gradient')
    finally:
        model.eval()
    return {n:combine(scores[:n],rewards[:n]) for n in sizes}, max_error


def experiment(cache, out, resume=False):
    started = time.monotonic()
    spec = json.loads(SPEC.read_text())
    _, prompts, cached, _ = load(cache)
    if MODEL_REVISION != spec['model_revision'] or digest(cache) != spec['cache_sha256']:
        raise ValueError('Frozen checkpoint or response cache mismatch')
    ids = sorted(prompts); random.Random(spec['split_seed']).shuffle(ids); ids = ids[:spec['questions']]
    if resume and not (out/'progress.json').is_file():
        raise ValueError('A completed checkpoint boundary is required')
    out.mkdir(parents=True,exist_ok=resume)
    ledger = dict(path=str(out/'ledger.json'),limit=spec['maximum_generated_tokens'],generated_tokens=0,input_tokens=0,pending=None)
    path = out/'rollouts.jsonl'
    report = dict(status='running',study=spec['study'],config_sha256=digest(SPEC),questions=ids,prompts=[],
                  source_manifest=json.loads((ROOT/'source-manifest.json').read_text()),
                  packages={name:version(name) for name in ['torch','peft','transformers','math-verify']},
                  device=torch.cuda.get_device_name(0),memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                  evaluation_tokens=0,reference_cache_tokens=0,reference_cache_input_tokens=0,optimizer_updates=0)
    if resume:
        boundary=json.loads((out/'progress.json').read_text())
        old=boundary['report']
        if (old['config_sha256']!=report['config_sha256'] or old['source_manifest']!=report['source_manifest']
                or old['packages']!=report['packages'] or old['questions']!=ids or old['device']!=report['device']
                or digest(path)!=boundary['rollouts_sha256'] or digest(out/'ledger.json')!=boundary['ledger_sha256']
                or old['status']!='running' or (out/'summary.json').exists() and json.loads((out/'summary.json').read_text())['status']=='complete'):
            raise ValueError('Source, runtime, ledger, or raw prefix changed after the checkpoint')
        ledger.update(json.loads((out/'ledger.json').read_text()))
        if ledger['pending'] is not None or ledger['generated_tokens'] != old['generated']:
            raise ValueError('Cannot rewind outstanding or uncheckpointed spend')
        report=old
    else:
        save(out/'deadline.json',dict(unix=time.time()+spec['worker_seconds']))
    def publish():
        report.update(generated=ledger['generated_tokens'],input_tokens=ledger['input_tokens'],
                      elapsed_seconds=time.time()-(json.loads((out/'deadline.json').read_text())['unix']-spec['worker_seconds']))
        save(out/'summary.json',report)
        save(out/'progress.json',dict(report=report,rollouts_sha256=digest(path),ledger_sha256=digest(out/'ledger.json')))
    save(out/'summary.json',report)
    try:
        random.seed(spec['init_seed']); torch.manual_seed(spec['init_seed']); torch.set_num_threads(1)
        model, tokenizer = load_policy(lora=True); enable(model); model.eval()
        optimizer = make_optimizer(model); initial = identity(model)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        report['coordinates'] = sum(p.numel() for p in params)
        torch.cuda.reset_peak_memory_stats()
        with path.open('a' if resume else 'x',buffering=1) as log:
            def checkpoint(label,step):
                state = dict(step=step,ledger={k:v for k,v in ledger.items() if k!='path'})
                return save_checkpoint(out/label,model,optimizer,state,dict(protocol=digest(SPEC)),path)
            if not resume:
                report['initial_checkpoint'] = checkpoint('initial',0)
                smoke_start = sync_time()
                smoke_rows=[p for p in load_fixture(ROOT/'validation_smoke.jsonl') if p['prompt_id'] in
                            ('math-algebra-train-3','math-algebra-train-5')]
                groups=[]; metrics=init_metrics()
                for i,q in enumerate(smoke_rows):
                    prompt, answers, rewards, _, _ = sample(model,tokenizer,q,8,128,spec['smoke_seed']+i,ledger,'smoke',log)
                    metrics['mixed_groups'] += len(set(rewards)) == 2
                    groups.append((prompt,answers,group_advantages(rewards)))
                update(model,groups,metrics,optimizer)
                if not metrics['mixed_groups'] or identity(model)==initial:
                    raise ValueError('Smoke did not produce a policy change')
                report.update(optimizer_updates=1, smoke=metrics,smoke_generated=ledger['generated_tokens'],
                              smoke_input=ledger['input_tokens'],smoke_seconds=sync_time()-smoke_start,
                              smoke_checkpoint=checkpoint('trained',1))
            load_checkpoint(out/'initial',model,optimizer,dict(protocol=digest(SPEC)))
            if identity(model)!=initial:
                raise ValueError('Did not restore the frozen checkpoint')
            model.zero_grad(set_to_none=True)
            if not resume:
                del groups,answers
            del optimizer
            report['frozen_adapter_sha256']=initial
            publish()
            completed=len(report['prompts'])
            for index,pid in enumerate(ids[completed:],completed):
                q=prompts[pid]; seed=spec['sample_seed']+10*index
                history=sample(model,tokenizer,q,4,spec['cap'],seed,ledger,'history',log)
                prompt,answers,rewards,history_s,history_input=history
                history_tokens=sum(c.ids.numel() for c in answers)
                start=sync_time()
                left,e1=gradients(model,prompt,answers[:2],rewards[:2],params)
                right,e2=gradients(model,prompt,answers[2:],rewards[2:],params)
                score=priority(left[2],right[2],history_tokens)
                binary=(int(len(set(rewards[:2]))==2)+int(len(set(rewards[2:]))==2))/history_tokens
                online_s=sync_time()-start
                # Priority is fixed before generating either fresh or reference responses.
                save(out/'pending-point.json',dict(index=index,prompt_id=pid,priority=score,history_tokens=history_tokens))
                prompt,fresh,fresh_rewards,fresh_s,fresh_input=sample(model,tokenizer,q,8,spec['cap'],seed+1,ledger,'fresh',log)
                fresh_grad,e3=gradients(model,prompt,fresh,fresh_rewards,params,also_four=True)
                prompt,extra,ref_rewards,reference_s,ref_input=sample(model,tokenizer,q,8,spec['cap'],seed+2,ledger,'reference',log)
                ref,e4=gradients(model,prompt,extra,ref_rewards,params)
                ref_blocks=[]
                for j in (0,8):
                    block=cached[pid][j:j+8]
                    responses=[Completion(torch.tensor(r['token_ids'],device=model.device),None,'',r['truncated']) for r in block]
                    vector,_=gradients(model,prompt,responses,[r['reward'] for r in block],params)
                    ref_blocks.append(vector[8])
                cached_ref=(ref_blocks[0]+ref_blocks[1])/2
                ref_mean=(ref_blocks[0]+ref_blocks[1]+ref[8])/3
                row=dict(prompt_id=pid,priority=score,binary=binary,
                         mse_reduction=mse_reduction(fresh_grad[4],fresh_grad[8],ref_mean),
                         cached_mse_reduction=mse_reduction(fresh_grad[4],fresh_grad[8],cached_ref),
                         history_tokens=history_tokens,fresh_tokens=sum(c.ids.numel() for c in fresh),
                         extra_tokens=sum(c.ids.numel() for c in fresh[4:]),reference_tokens=sum(c.ids.numel() for c in extra),
                         cached_tokens=sum(r['generated_tokens'] for r in cached[pid]),
                         mixed4=len(set(fresh_rewards[:4]))==2,mixed8=len(set(fresh_rewards))==2,
                         input_tokens=history_input+fresh_input+ref_input,history_seconds=history_s,
                         fresh_seconds=fresh_s,reference_seconds=reference_s,online_seconds=online_s,
                         max_logprob_error=max(e1,e2,e3,e4))
                report['prompts'].append(row); report['reference_cache_tokens']+=row['cached_tokens']
                report['reference_cache_input_tokens']+=16*prompt.numel()
                report.update(elapsed_seconds=time.monotonic()-started,generated=ledger['generated_tokens'],
                              input_tokens=ledger['input_tokens'],peak_bytes=torch.cuda.max_memory_allocated())
                publish()
                print('COMPLETED',index+1,'of',len(ids),flush=True)
            if identity(model)!=initial:
                raise ValueError('Measurement changed the frozen adapter')
        report['status']='complete'
    except Exception as e:
        report.update(status='failed',error=f'{type(e).__name__}: {e}')
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-started,generated=ledger['generated_tokens'],
                      input_tokens=ledger['input_tokens'],peak_bytes=torch.cuda.max_memory_allocated(),pending=ledger['pending'])
        save(out/'summary.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--worker',action='store_true');args=p.parse_args()
    if args.worker:
        experiment(args.cache,args.output,args.resume)
    else:
        seconds=json.loads(SPEC.read_text())['worker_seconds']
        if args.resume:
            seconds=min(seconds,json.loads((args.output/'deadline.json').read_text())['unix']-time.time())
            if seconds<=0: raise TimeoutError('Original deadline expired')
        subprocess.run([sys.executable,'-u','-m','research.run_dev014',str(args.cache),str(args.output),'--worker']+(['--resume'] if args.resume else []),
                       timeout=seconds,check=True)
