"""T4 execution optimization; retain every prior diagnostic debit and gate."""
import os
os.environ['USE_TF']='0'
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import monotonic
import zipfile

import fixed8_diagnostic as original
from learning_controls import init_metrics, save, sha
import warmup_fixed8 as warmup

ROOT=Path(__file__).resolve().parent
PROTOCOL=ROOT/'research/dev009_cached_execution.json'
SOURCES=original.SOURCES+('fixed8_diagnostic_t4.py','research/dev009_t4_execution.json','research/dev009_cached_execution.json','tests/test_diagnostic_t4.py')


class BatchedBackend(warmup.Backend):
    def collect(self,model,tokenizer,row,settings,ledger):
        from smoke_fixed8 import generate
        reservation=8*settings['answer_cap']
        if ledger['generated_tokens']+reservation>ledger['limit']:raise RuntimeError('Whole-group reservation cannot fit')
        ledger['pending']=dict(phase='training',tokens=reservation)
        save(ledger['path'],{k:v for k,v in ledger.items() if k!='path'})
        prompt,answers=generate(model,tokenizer,row['problem'],settings['answer_cap'],sample=True,group_size=8)
        ledger['generated_tokens']+=sum(a.ids.numel() for a in answers)
        ledger['input_tokens']+=prompt.numel()*len(answers)
        if len(answers)!=8 or any(not 1<=a.ids.numel()<=settings['answer_cap'] for a in answers):
            save(ledger['path'],{k:v for k,v in ledger.items() if k!='path'})
            raise ValueError('Unexpected whole-group response count or cap')
        ledger['pending']=None;save(ledger['path'],{k:v for k,v in ledger.items() if k!='path'})
        return prompt,answers,prompt.numel()*8


def forecast(prior,probe):
    generation=probe['generation_seconds']*2*384/probe['maximum_response_tokens']
    update=prior['update']['update_seconds']*6144/prior['update']['generated_tokens']
    return (probe['load_seconds']+20*(generation+update)+48*prior['evaluation_batch_seconds'])*1.15+90


def prepare(base,carry,output):
    base=Path(base);warmup.validate_config(base/'base-config.json');p=warmup.read(PROTOCOL)
    if sha(base/'preflight-inputs.json')!=warmup.read(base/'plan.json')['preflight_inputs_sha256']:
        raise ValueError('Preflight input drift')
    if sha(carry)!=p['carry_archive_sha256'] or sha(original.PROTOCOL)!=p['prior_protocol_sha256']:
        raise ValueError('Carry/prior protocol identity mismatch')
    with zipfile.ZipFile(carry) as z:
        s=json.loads(z.read('summary.json'))
        if any(n.startswith('training/') for n in z.namelist()) or s['generated_tokens']!=p['carry_generated_tokens'] or s['supervised_seconds']!=p['carry_supervised_seconds']:
            raise ValueError('Only the registered pre-training resource abort may carry')
    output=warmup.output_path(output);output.mkdir(parents=True,exist_ok=False)
    for n in ('base-config.json','preflight-inputs.json'):shutil.copyfile(Path(base)/n,output/n)
    shutil.copyfile(carry,output/'carry-results.zip')
    plan=dict(version=p['version'],protocol_sha256=sha(PROTOCOL),config_sha256=sha(output/'base-config.json'),
        preflight_inputs_sha256=sha(output/'preflight-inputs.json'),carry_sha256=sha(carry),
        source_sha256={n:sha(ROOT/n) for n in SOURCES})
    save(output/'plan.json',plan)
    data={n:(ROOT/n).read_bytes() for n in SOURCES}
    for n in ('plan.json','base-config.json','preflight-inputs.json','carry-results.zip'):data['plan/'+n]=(output/n).read_bytes()
    manifest={n:hashlib.sha256(b).hexdigest() for n,b in data.items()}
    with zipfile.ZipFile(output/'execution-package.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n,b in data.items():z.writestr(n,b)
        z.writestr('source-manifest.json',json.dumps(manifest,indent=2))
    return dict(package_sha256=sha(output/'execution-package.zip'),files=len(manifest))


def checked(directory):
    directory=Path(directory);plan=warmup.read(directory/'plan.json');p=warmup.read(PROTOCOL)
    if (plan['protocol_sha256']!=sha(PROTOCOL) or plan['version']!=p['version']
            or sha(directory/'carry-results.zip')!=plan['carry_sha256'] or plan['carry_sha256']!=p['carry_archive_sha256']
            or sha(directory/'base-config.json')!=plan['config_sha256']
            or sha(directory/'preflight-inputs.json')!=plan['preflight_inputs_sha256']
            or set(plan['source_sha256'])!=set(SOURCES) or any(sha(ROOT/n)!=h for n,h in plan['source_sha256'].items())):
        raise ValueError('Optimized diagnostic execution seal differs')
    return plan,p,warmup.validate_config(directory/'base-config.json')


class CachedBackend(BatchedBackend):
    def load(self,seed):
        if not hasattr(self,'loaded'):
            self.loaded=super().load(seed);self.initial_seed=seed
        elif seed!=self.initial_seed:
            raise ValueError('Cached initialization seed differs')
        return self.loaded


def cached_forecast(prior,earlier_probe,probe_report):
    generation=earlier_probe['generation_seconds']*2*384/earlier_probe['maximum_response_tokens']
    update=prior['update']['update_seconds']*6144/prior['update']['generated_tokens']
    evaluation=probe_report['generation_seconds']*384/probe_report['maximum_response_tokens']
    return (20*(generation+update)+24*evaluation)*1.15+90


def probe_and_train(directory,output,plan,p,config):
    import torch
    output=Path(output);probe_output=output/'probe';probe_output.mkdir();started=monotonic()
    budget=warmup.read(output/'deadlines.json');backend=CachedBackend()
    ledger=dict(path=str(probe_output/'ledger.json'),limit=7680-p['carry_generated_tokens'],generated_tokens=0,input_tokens=0,pending=None)
    save(ledger['path'],{k:v for k,v in ledger.items() if k!='path'})
    model,tok=backend.load(83);load=monotonic()-started
    settings=deepcopy(config['warmup']);settings['answer_cap']=p['probe_cap']
    rows=warmup.read(Path(directory)/'preflight-inputs.json')['validation']*2
    batches=[];times=[]
    with (probe_output/'rollouts.jsonl').open('x') as log:
        for repeat in range(p['probe_repetitions']):
            before=monotonic();batch=backend.evaluate(model,tok,rows,settings,ledger);times.append(monotonic()-before)
            batches.append(batch)
            for row,(_,a) in zip(rows,batch,strict=True):
                log.write(json.dumps(dict(phase='greedy_probe',repeat=repeat,prompt_id=row['prompt_id'],token_ids=a.ids.tolist(),completion=a.text))+'\n')
    if not all(torch.equal(a.ids,b.ids) for (_,a),(_,b) in zip(*batches,strict=True)):
        raise ValueError('Greedy eight-question repeat differs')
    report=dict(status='passed',load_seconds=load,generation_seconds=sum(times)/len(times),
        maximum_response_tokens=max(a.ids.numel() for batch in batches for _,a in batch),
        generated_tokens=ledger['generated_tokens'],deterministic_repeat=True,model_updated=False,
        peak_allocated_bytes=backend.peak_memory(),resources=backend.resources(),elapsed_seconds=monotonic()-started)
    if monotonic()>budget['preflight_deadline']:raise TimeoutError('Combined preflight deadline exhausted')
    save(probe_output/'report.json',report)
    prior=warmup.read(output/'preflight/report.json');earlier=warmup.read(output/'prior-probe/report.json')
    estimate=cached_forecast(prior,earlier,report);remaining=budget['whole_deadline']-monotonic()
    save(output/'forecast.json',dict(estimated_main_seconds=estimate,remaining_seconds=remaining,cached_model=True))
    if estimate>remaining:raise RuntimeError('Cached/eight-evaluation forecast exceeds remaining allowance')
    runtime=deepcopy(config);runtime['warmup'].update(generation_microbatch=8,evaluation_batch_size=8,
        maximum_generated_tokens=196608-p['carry_generated_tokens']-report['generated_tokens'],worker_wall_seconds=remaining)
    save(output/'runtime-config.json',runtime)
    warmup.train_loop(runtime,output/'training',plan,backend)


def run(directory,output):
    plan,p,config=checked(directory);output=warmup.output_path(output);output.mkdir(parents=True,exist_ok=False)
    started=monotonic();error=None;prior_seconds=p['carry_supervised_seconds']
    with zipfile.ZipFile(Path(directory)/'carry-results.zip') as z:
        for name in z.namelist():
            if '..' in Path(name).parts:raise ValueError('Unsafe carry member')
            if name.startswith('preflight/'):relative=name
            elif name.startswith('probe/'):relative='prior-probe/'+name.removeprefix('probe/')
            else:continue
            target=output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
    prior_ledger=warmup.read(output/'preflight/ledger.json')
    save(output/'prior-preflight-ledger.json',prior_ledger);save(output/'plan.json',plan)
    deadlines=dict(preflight_deadline=started+300-prior_seconds,whole_deadline=started+3600-prior_seconds)
    save(output/'deadlines.json',deadlines)
    process=None
    try:
        command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--plan',str(directory),'--output',str(output)]
        with (output/'training.console.log').open('x') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while process.poll() is None and not (output/'probe/report.json').exists():
                if monotonic()>=deadlines['preflight_deadline']:
                    process.kill();process.wait();raise TimeoutError('Combined preflight supervisor deadline exhausted')
                try:process.wait(timeout=.25)
                except subprocess.TimeoutExpired:pass
            try:code=process.wait(timeout=max(0,deadlines['whole_deadline']-monotonic()))
            except subprocess.TimeoutExpired:
                process.kill();process.wait();raise TimeoutError('Combined study supervisor deadline exhausted')
        if code:raise RuntimeError('Diagnostic worker failed; retain all consumption, no learning retry')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)
    finally:
        if process is not None and process.poll() is None:process.kill();process.wait()
        combined=deepcopy(prior_ledger)
        if (output/'probe/ledger.json').exists():
            extra=warmup.read(output/'probe/ledger.json')
            combined['generated_tokens']+=extra['generated_tokens'];combined['input_tokens']+=extra['input_tokens'];combined['pending']=extra['pending']
        save(output/'preflight/ledger.json',combined)
        result=original.summarize(output,warmup.read(original.PROTOCOL),prior_seconds+monotonic()-started,error)
        archive=output.with_suffix('.results.zip')
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(output.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(output))
        print(json.dumps(dict(summary=result,archive=str(archive),archive_sha256=sha(archive)),indent=2),flush=True)
    if error:raise RuntimeError(error)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('command',choices=['prepare','run','worker'])
    for name in ('base','carry','plan','output'):a.add_argument('--'+name,type=Path,required=name=='output')
    args=a.parse_args()
    if args.command=='prepare':print(json.dumps(prepare(args.base,args.carry,args.output),indent=2))
    elif args.command=='run':run(args.plan,args.output)
    else:
        plan,p,config=checked(args.plan)
        probe_and_train(args.plan,args.output,plan,p,config)
