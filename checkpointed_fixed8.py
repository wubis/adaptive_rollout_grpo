"""Fresh fixed-eight learning with verified activation memory and recovery snapshots."""
import os
os.environ['USE_TF']='0'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
import zipfile

import bounded_fixed8
from learning_controls import collected,init_metrics,save,sha
import memory_checkpointing
import warmup_fixed8 as warmup

ROOT=Path(__file__).resolve().parent
PROTOCOL=ROOT/'research/dev011_memory_repair.json'
MANIFEST=ROOT/'research/dev011_manifest.json'
SOURCES=tuple(dict.fromkeys(bounded_fixed8.SOURCES+('checkpointed_fixed8.py','memory_checkpointing.py',
    'research/dev011_memory_repair.json','research/dev011_manifest.json','tests/test_memory_checkpointing.py',
    'tests/test_checkpointed_fixed8.py')))


def formatted(problem):
    return 'Solve the problem and put the final answer in \\boxed{}.\n\nProblem: '+problem+'\nSolution:'


class MemoryBackend(warmup.Backend):
    def load(self,seed):
        if not hasattr(self,'loaded'):
            self.loaded=super().load(seed);memory_checkpointing.enable(self.loaded[0]);self.seed=seed
        elif self.seed!=seed:raise ValueError('Cached initialization seed differs')
        return self.loaded

    def collect(self,model,tokenizer,row,settings,ledger):
        length=len(tokenizer(formatted(row['problem']))['input_ids'])
        size=8 if length<=512 else 4 if length<=1024 else 2
        return collected(model,tokenizer,row['problem'],8,settings['answer_cap'],ledger,
            phase='training',arm=8,microbatch=size)

    def update(self,model,groups,metrics,optimizer):
        memory_checkpointing.update(model,groups,metrics,optimizer)

    def resources(self):
        return dict(super().resources(),activation_checkpointing=True,use_reentrant=False,
                    generation_memory_rule='input<=512:8;<=1024:4;otherwise:2')


def validate_config(path):
    p=warmup.read(PROTOCOL);m=warmup.read(MANIFEST);c=warmup.read(path)
    if sha(path)!=p['config_sha256'] or sha(MANIFEST)!=p['manifest_sha256'] or sha(ROOT/'verifier_v2.py')!=p['scorer_sha256']:
        raise ValueError('Memory-repair data/scorer identity mismatch')
    seen=set(c['excluded_ids']);texts=set()
    if len(seen)!=636:raise ValueError('Expected all prior assignments excluded')
    for split,size in (('training',40),('validation',64)):
        if len(c[split])!=size:raise ValueError('Fresh split size differs')
        for row,expected in zip(c[split],m['splits'][split],strict=True):
            text=' '.join(row['problem'].casefold().split())
            if row['prompt_id'] in seen or text in texts or row['prompt_id']!=expected['prompt_id']:
                raise ValueError('Duplicate or previously assigned question')
            if (hashlib.sha256(row['problem'].encode()).hexdigest()!=expected['problem_sha256']
                    or hashlib.sha256(row['gold_answer'].encode()).hexdigest()!=expected['gold_sha256']):
                raise ValueError('Question/reference differs')
            seen.add(row['prompt_id']);texts.add(text)
    return c


def prepare(config,stress,output):
    validate_config(config);output=warmup.output_path(output);output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(config,output/'config.json');save(output/'stress-input.json',stress)
    plan=dict(experiment='DEV-011',protocol_sha256=sha(PROTOCOL),config_sha256=sha(config),
        stress_sha256=sha(output/'stress-input.json'),source_sha256={n:sha(ROOT/n) for n in SOURCES})
    save(output/'plan.json',plan)
    data={n:(ROOT/n).read_bytes() for n in SOURCES}
    for n in ('config.json','stress-input.json','plan.json'):data['plan/'+n]=(output/n).read_bytes()
    manifest={n:hashlib.sha256(b).hexdigest() for n,b in data.items()}
    with zipfile.ZipFile(output/'execution-package.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n,b in data.items():z.writestr(n,b)
        z.writestr('source-manifest.json',json.dumps(manifest,indent=2))
    return dict(files=len(manifest),package_sha256=sha(output/'execution-package.zip'))


def checked(directory):
    directory=Path(directory);plan=warmup.read(directory/'plan.json')
    if (plan['protocol_sha256']!=sha(PROTOCOL) or sha(directory/'config.json')!=plan['config_sha256']
            or sha(directory/'stress-input.json')!=plan['stress_sha256']
            or set(plan['source_sha256'])!=set(SOURCES) or any(sha(ROOT/n)!=h for n,h in plan['source_sha256'].items())):
        raise ValueError('Memory-repair source/config seal differs')
    return plan,warmup.read(PROTOCOL),validate_config(directory/'config.json')


def verify_memory(model,tokenizer,backend,config,stress,output):
    import torch
    from fixed8 import group_advantages
    from smoke_fixed8 import Completion,completion_logps
    started=monotonic();output=Path(output);output.mkdir()
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    candidates=config['training']+config['validation']
    longest=max(candidates,key=lambda r:len(tokenizer(formatted(r['problem']))['input_ids']))
    rows=[stress,longest];groups=[];lengths=[]
    for row in rows:
        prompt=tokenizer(formatted(row['problem']),return_tensors='pt').input_ids[0].to(model.device)
        lengths.append(prompt.numel());answers=[]
        for i in range(8):
            digit=tokenizer.encode(str(i+1),add_special_tokens=False)[-1]
            ids=torch.full((384,),digit,device=model.device,dtype=torch.long)
            with torch.no_grad():old=completion_logps(model,prompt,ids).detach()
            answers.append(Completion(ids,old,'synthetic memory fixture',True))
        groups.append((prompt,answers,group_advantages([0,1]*4)))
    optimizer=backend.optimizer(model,config['warmup']);metrics=init_metrics();metrics.update(mixed_groups=2,generated_tokens=6144)
    backend.update(model,groups,metrics,optimizer)
    if metrics['optimized_tokens']!=6144 or metrics['parameter_abs_change']<=0:
        raise ValueError('Memory verification did not complete a real update')
    with torch.no_grad():
        for n,p in model.named_parameters():
            if p.requires_grad:p.copy_(initial[n])
    optimizer.zero_grad(set_to_none=True)
    if not all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if p.requires_grad):
        raise ValueError('Initialized weights were not exactly restored')
    report=dict(status='passed',model_generated_tokens=0,synthetic_optimized_tokens=6144,
        input_tokens=lengths,maximum_completion_tokens=384,update=metrics,
        peak_allocated_bytes=backend.peak_memory(),initialized_weights_restored=True,
        fresh_main_optimizer_required=True,elapsed_seconds=monotonic()-started,resources=backend.resources())
    save(output/'report.json',report)
    groups.clear();del optimizer,initial,answers,old,ids,prompt
    torch.cuda.empty_cache()
    return report


def run(directory,output):
    plan,p,config=checked(directory);output=warmup.output_path(output);output.mkdir(parents=True,exist_ok=False)
    started=monotonic();error=None
    save(output/'plan.json',plan);save(output/'deadlines.json',dict(verification=started+240,whole=started+3600))
    command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--plan',str(directory),'--output',str(output)]
    with (output/'training.console.log').open('x') as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None and not (output/'memory/report.json').exists():
                if monotonic()>started+240:process.kill();process.wait();raise TimeoutError('Memory verification deadline')
                try:process.wait(timeout=.25)
                except subprocess.TimeoutExpired:pass
            code=process.wait(timeout=max(0,3600-(monotonic()-started)))
            if code:error='Checkpointed worker failed; preserve snapshots'
        except subprocess.TimeoutExpired:process.kill();process.wait();error='Whole-study deadline exhausted'
        except BaseException as exc:error=type(exc).__name__+': '+str(exc)
        finally:
            if process.poll() is None:process.kill();process.wait()
            summary_p=dict(maximum_generated_tokens_including_preflight=196608,scoring_interpretation='Recorded final-answer-v2 rewards only; independent mathematical scoring remains unresolved.')
            result=bounded_fixed8.diagnostic.summarize(output,summary_p,monotonic()-started,error)
            result['experiment']='DEV-011';save(output/'summary.json',result)
            with zipfile.ZipFile(output.with_suffix('.results.zip'),'x',zipfile.ZIP_DEFLATED) as z:
                for f in sorted(output.rglob('*')):
                    if f.is_file() and not f.name.endswith(('.snapshot.zip','.snapshot.zip.sha256')):z.write(f,f.relative_to(output))
            print(json.dumps(result,indent=2),flush=True)
    if error:raise RuntimeError(error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['run','worker']);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.command=='run':run(a.plan,a.output)
    else:
        plan,protocol,config=checked(a.plan);backend=MemoryBackend();model,tokenizer=backend.load(83)
        report=verify_memory(model,tokenizer,backend,config,warmup.read(a.plan/'stress-input.json'),a.output/'memory')
        deadlines=warmup.read(a.output/'deadlines.json')
        if monotonic()>deadlines['verification']:raise TimeoutError('Memory verification exceeded deadline')
        runtime=deepcopy(config);runtime['warmup']['worker_wall_seconds']=deadlines['whole']-monotonic()
        save(a.output/'runtime-config.json',runtime)
        warmup.train_loop(runtime,a.output/'training',plan,backend)
