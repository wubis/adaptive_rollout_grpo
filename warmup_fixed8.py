"""DEV-008 twenty-update warm-up, with fail-closed readiness and clean resume."""
from copy import deepcopy
import argparse
import hashlib
import json
from math import comb
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic, time
import uuid

from learning_controls import collected, evaluated_batch, init_metrics, save, sha

ROOT=Path(__file__).resolve().parent
PROTOCOL=ROOT/'research/dev008_readiness.json'
MANIFEST=ROOT/'research/dev008_warmup_manifest.json'
SOURCES=('warmup_fixed8.py','training_checkpoint.py','learning_controls.py','fixed8.py',
         'smoke_fixed8.py','verifier.py','verifier_v2.py','research/dev008_readiness.json',
         'research/dev008_warmup_manifest.json','tests/test_warmup_fixed8.py',
         'requirements-colab.txt','requirements-warmup.txt')


def read(path):
    return json.loads(Path(path).read_text())


def output_path(path):
    path=Path(path).resolve()
    if not path.is_relative_to((ROOT/'artifacts').resolve()):
        raise ValueError('Warm-up outputs must stay under artifacts/')
    return path


def validate_config(config_path):
    config=read(config_path)
    protocol=read(PROTOCOL)
    manifest=read(MANIFEST)
    if (config['experiment']!='DEV-008' or config['version']!='dev008-warmup-design-v1'
            or sha(config_path)!=manifest['config_sha256']
            or config['protocol_sha256']!=sha(PROTOCOL) or config['warmup']!=protocol['warmup']):
        raise ValueError('Frozen warm-up config/protocol mismatch')
    seen=set(config['excluded_ids'])
    texts=set()
    for split,size in [('training',40),('validation',64)]:
        if len(config[split])!=size:
            raise ValueError('Unexpected split size')
        for row,expected in zip(config[split],manifest['splits'][split],strict=True):
            text=' '.join(row['problem'].casefold().split())
            if row['prompt_id'] in seen or text in texts:
                raise ValueError('Assigned or duplicate warm-up question')
            if (row['prompt_id']!=expected['prompt_id'] or
                    hashlib.sha256(row['problem'].encode()).hexdigest()!=expected['problem_sha256'] or
                    hashlib.sha256(row['gold_answer'].encode()).hexdigest()!=expected['gold_sha256']):
                raise ValueError('Question/reference identity mismatch')
            seen.add(row['prompt_id']);texts.add(text)
    if sha(ROOT/'verifier_v2.py')!=protocol['inputs']['scorer_sha256']:
        raise ValueError('Scorer drift')
    return config


def prepare_execution(config_path, audit_output, output, resources=None):
    from research.audit_learning_scores import check_seal
    config=validate_config(config_path)
    output=output_path(output)
    if output.exists():
        raise FileExistsError('Use a new execution-plan directory')
    audit_output=Path(audit_output)
    check_seal(audit_output)
    report_path=audit_output/'diagnostic-report.json'
    report=read(report_path) if report_path.exists() else None
    reasons=[]
    if report is None:
        reasons.append('Independent audit judgments/report are missing')
    elif (report['decision']!='eligible_for_next_protocol_review_only'
          or not report['metrics']['independently_attested']):
        reasons.append('Audit has not passed the independently attested readiness checks')
    source_hashes={p:sha(ROOT/p) for p in SOURCES}
    resource=None
    if resources is None:
        reasons.append('A live CUDA memory/throughput and allowance preflight has not been bound to this plan')
    else:
        resource=read(resources)
        if (resource.get('status')!='passed' or not resource.get('cuda_available')
                or not 0<=time()-resource.get('observed_at_unix',0)<=1800
                or resource.get('profile')!=config['warmup']['profile']
                or resource.get('source_sha256')!=source_hashes
                or resource.get('device_memory_bytes',0)<10*1024**3
                or resource.get('available_compute_units',0)<=0
                or not 0<resource.get('estimated_total_worker_seconds',0)<=3600):
            reasons.append('Live resource evidence is stale, incompatible, incomplete or over budget')
    plan=dict(version='dev008-warmup-execution-v1',run_id=uuid.uuid4().hex,
        config_sha256=sha(config_path),protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),
        source_sha256=source_hashes,audit_report_sha256=sha(report_path) if report else None,
        resource_report_sha256=sha(resources) if resources else None,
        resource_observed_at_unix=resource.get('observed_at_unix') if resource else None,
        ready_for_gpu=not reasons,readiness_reasons=reasons,warmup=config['warmup'],new_model_tokens=0)
    output.mkdir(parents=True)
    with (output/'design-config.json').open('xb') as f:f.write(Path(config_path).read_bytes())
    with (output/'execution-plan.json').open('x') as f:json.dump(plan,f,indent=2)
    return dict(ready_for_gpu=not reasons,reasons=reasons,run_id=plan['run_id'])


def execution_inputs(directory):
    directory=output_path(directory)
    plan=read(directory/'execution-plan.json')
    if plan.get('ready_for_gpu') is not True:
        raise ValueError('GPU execution is not ready: '+'; '.join(plan.get('readiness_reasons',[])))
    config_path=directory/'design-config.json'
    config=validate_config(config_path)
    if (plan['version']!='dev008-warmup-execution-v1' or plan['warmup']!=config['warmup']
            or sha(config_path)!=plan['config_sha256']
            or set(plan['source_sha256'])!=set(SOURCES)
            or any(sha(ROOT/name)!=expected for name,expected in plan['source_sha256'].items())):
        raise ValueError('Execution source/config identity mismatch')
    if not 0<=time()-(plan.get('resource_observed_at_unix') or 0)<=1800:
        raise ValueError('Execution requires a current resource preflight')
    return plan,config


def primary_decision(state,settings):
    if state['step']!=settings['optimizer_updates_target'] or any(str(k) not in state['evaluations'] for k in (0,10,20)):
        return dict(decision='inconclusive',reason='Incomplete trajectory')
    initial=state['evaluations']['0']['rewards']
    final=state['evaluations']['20']['rewards']
    gates=settings['gates']
    if len(initial)!=gates['minimum_complete_evaluation_questions'] or len(final)!=len(initial) or not 0<sum(initial)<len(initial):
        return dict(decision='inconclusive',reason='Evaluation support or degenerate baseline')
    wins=sum(b>a for a,b in zip(initial,final));losses=sum(a>b for a,b in zip(initial,final))
    n=wins+losses
    p=sum(comb(n,k) for k in range(wins,n+1))/2**n if n else 1.
    positive=wins-losses>=gates['minimum_extra_correct_at_step20'] and p<=gates['one_sided_exact_p_limit']
    return dict(decision=gates['positive_status'] if positive else gates['failed_supported_margin'],
                wins=wins,losses=losses,extra_correct=wins-losses,one_sided_exact_p=p,can_promote_allocator=False)


class Backend:
    def resources(self):
        import torch
        from importlib.metadata import version
        return dict(torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    packages={p:version(p) for p in ('torch','transformers','peft','math-verify')})

    def peak_memory(self):
        import torch
        return torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0

    def load(self,seed):
        import torch
        from importlib.metadata import version
        from smoke_fixed8 import load_policy
        for name,expected in (('transformers','4.57.6'),('math-verify','0.9.0'),('peft','0.17.1')):
            if version(name)!=expected:
                raise ValueError('Install the pinned warm-up dependency versions before loading')
        torch.manual_seed(seed)
        return load_policy(lora=True)

    def optimizer(self,model,settings):
        import torch
        return torch.optim.AdamW(model.parameters(),lr=settings['profile']['learning_rate'],weight_decay=0,foreach=False)

    def collect(self,model,tokenizer,row,settings,ledger):
        return collected(model,tokenizer,row['problem'],8,settings['answer_cap'],ledger,phase='training',arm=8)

    def evaluate(self,model,tokenizer,rows,settings,ledger):
        return evaluated_batch(model,tokenizer,rows,settings['answer_cap'],ledger,8)

    def grade(self,row,answers):
        from verifier import parse_answer
        from verifier_v2 import grade_answer
        gold=parse_answer(row['gold_answer'])
        return [grade_answer(a.text,row['problem'],gold,truncated=a.truncated) for a in answers]

    def update(self,model,groups,metrics,optimizer):
        from smoke_fixed8 import update_policy
        update_policy(model,groups,metrics,optimizer=optimizer,require_mixed=False)


def train_loop(config, output, identities, backend=None, *, resume=None, pause_after=None):
    import torch
    from fixed8 import group_advantages
    from training_checkpoint import load_checkpoint,save_checkpoint,require_clean_resume,export_snapshot
    backend=backend or Backend()
    output=Path(output)
    settings=config['warmup']
    if pause_after not in (None,0,10):
        raise ValueError('A planned pause can only follow checkpoint zero or ten')
    started=monotonic();prior_elapsed=0.
    model,tokenizer=backend.load(settings['initialization_seed'])
    optimizer=backend.optimizer(model,settings)
    log_path=output/'rollouts.jsonl'
    if resume is None:
        output.mkdir(parents=True,exist_ok=False)
        ledger=dict(limit=settings['maximum_generated_tokens'],generated_tokens=0,input_tokens=0,pending=None)
        state=dict(status='running',step=0,cursor=0,updates=[],evaluations={},ledger=ledger,elapsed_seconds=0.)
        state['resources']=backend.resources()
    else:
        if not Path(resume).resolve().is_relative_to((output/'checkpoints').resolve()):
            raise ValueError('Resume must use a checkpoint from this run')
        restored,manifest=load_checkpoint(resume,model,optimizer,identities)
        if restored['resources']!=backend.resources():
            raise ValueError('Continuation requires the same PyTorch/CUDA/device profile')
        live=read(output/'state.json');ledger=read(output/'ledger.json')
        prior_elapsed=require_clean_resume(restored,live,ledger,log_path,manifest)
        if restored['step']>=20:
            raise ValueError('A completed run cannot resume')
        state=restored;state['status']='running'
    ledger=dict(ledger,path=str(output/'ledger.json'))
    log=log_path.open('x' if resume is None else 'a',buffering=1)

    def persist():
        state['elapsed_seconds']=prior_elapsed+monotonic()-started
        state['ledger']={k:v for k,v in ledger.items() if k!='path'}
        save(output/'state.json',state)
        save(output/'ledger.json',state['ledger'])

    def records(row,answers,grades,phase,step):
        for i,(answer,g) in enumerate(zip(answers,grades,strict=True)):
            log.write(json.dumps(dict(prompt_id=row['prompt_id'],phase=phase,step=step,completion_index=i,
                completion=answer.text,token_ids=answer.ids.tolist(),generated_tokens=answer.ids.numel(),
                truncated=answer.truncated,reward=g.reward,status=g.status))+'\n')

    def evaluate(step):
        start=monotonic()
        result=dict(rewards=[],tokens=0,unparseable=0,truncated=0)
        batch_size=settings['evaluation_batch_size']
        for offset in range(0,len(config['validation']),batch_size):
            rows=config['validation'][offset:offset+batch_size]
            generated=backend.evaluate(model,tokenizer,rows,settings,ledger)
            for row,(_,answer) in zip(rows,generated,strict=True):
                grades=backend.grade(row,[answer]);records(row,[answer],grades,'evaluation',step)
                result['rewards'].append(grades[0].reward)
                result['tokens']+=answer.ids.numel();result['truncated']+=answer.truncated
                result['unparseable']+=grades[0].status=='unparseable'
            state['pending_evaluation']=dict(step=step,completed=len(result['rewards']))
            persist()
        state.pop('pending_evaluation',None)
        result['seconds']=monotonic()-start
        state['evaluations'][str(step)]=result

    def checkpoint():
        persist();log.flush()
        path=output/'checkpoints'/f'step-{state["step"]:03d}'
        identity=save_checkpoint(path,model,optimizer,deepcopy(state),identities,log_path)
        if settings.get('export_snapshots',False):
            export_snapshot(path,output,output/f'step-{state["step"]:03d}.snapshot.zip')
            state['last_snapshot']=state['step'];persist()
        return identity

    try:
        if resume is None:
            evaluate(0)
            torch.manual_seed(settings['rollout_seed']);random.seed(settings['rollout_seed'])
            checkpoint()
            if pause_after==0:
                state['status']='paused';return state
        for step in range(state['step']+1,settings['optimizer_updates_target']+1):
            step_started=monotonic()
            if prior_elapsed+monotonic()-started>=settings['worker_wall_seconds']:
                raise TimeoutError('Cumulative worker budget exhausted')
            if ledger['generated_tokens']+16*settings['answer_cap']>ledger['limit']:
                state['status']='incomplete_budget';break
            groups=[];metrics=init_metrics()
            metrics.update(truncated=0,unparseable=0)
            for row in config['training'][state['cursor']:state['cursor']+2]:
                prompt,answers,inputs=backend.collect(model,tokenizer,row,settings,ledger)
                grades=backend.grade(row,answers);records(row,answers,grades,'training',step)
                rewards=[g.reward for g in grades]
                groups.append((prompt,answers,group_advantages(rewards)))
                metrics['mixed_groups']+=0<sum(rewards)<8
                metrics['generated_tokens']+=sum(a.ids.numel() for a in answers)
                metrics['input_tokens']+=inputs
                metrics['truncated']+=sum(a.truncated for a in answers)
                metrics['unparseable']+=sum(g.status=='unparseable' for g in grades)
                persist()
            if len(groups)!=2:
                raise ValueError('Fresh training stream cannot supply the next complete update')
            backend.update(model,groups,metrics,optimizer)
            if metrics['generated_tokens']!=metrics['optimized_tokens']:
                raise ValueError('Generated/optimized training token mismatch')
            optimizer.zero_grad(set_to_none=True)
            groups.clear();del prompt,answers
            metrics['step_seconds']=monotonic()-step_started
            metrics['peak_allocated_bytes']=backend.peak_memory()
            state['updates'].append(metrics);state['step']=step;state['cursor']+=2
            persist();print('WARMUP_UPDATE',step,ledger['generated_tokens'],flush=True)
            if step in (10,20):
                evaluate(step)
                if step==20:
                    state['primary']=primary_decision(state,settings);state['status']='completed'
            if step in settings.get('checkpoint_steps',(0,10,20)):
                checkpoint()
            if step==pause_after:
                state['status']='paused';return state
        if state['step']!=20:
            state['primary']=dict(decision='inconclusive',reason='Incomplete trajectory')
        return state
    except BaseException as error:
        state['status']='failed';state['error']=type(error).__name__+': '+str(error)
        raise
    finally:
        persist();log.close()


def execute(plan_directory, output, *, resume=None, pause_after=None):
    plan_directory=output_path(plan_directory)
    plan,_=execution_inputs(plan_directory)
    output=output_path(output)
    if resume is None and output.exists():
        raise FileExistsError('A fresh worker cannot overwrite an existing run')
    spent=0.
    if resume:
        state=read(output/'state.json')
        spent=state['elapsed_seconds']
    remaining=plan['warmup']['worker_wall_seconds']-spent
    if remaining<=0:
        raise ValueError('No cumulative worker allowance remains')
    command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--plan',str(plan_directory),'--output',str(output)]
    if resume:command+=['--resume',str(resume)]
    if pause_after is not None:command+=['--pause-after',str(pause_after)]
    log_dir=output.parent/(output.name+'.attempts');log_dir.mkdir(exist_ok=True,parents=True)
    attempt=log_dir/(uuid.uuid4().hex+'.log')
    start=monotonic()
    with attempt.open('x') as f:
        process=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
        try:code=process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill();process.wait();code=process.returncode
    elapsed=spent+monotonic()-start
    save(attempt.with_suffix('.json'),dict(returncode=code,cumulative_parent_seconds=elapsed))
    if output.exists() and (output/'state.json').exists():
        state=read(output/'state.json');state['elapsed_seconds']=max(state['elapsed_seconds'],elapsed)
        save(output/'state.json',state)
    if code:raise RuntimeError('Bounded warm-up failed; preserve its partial ledger and outputs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','run','worker'])
    p.add_argument('--config',type=Path);p.add_argument('--audit',type=Path);p.add_argument('--plan',type=Path)
    p.add_argument('--resources',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--pause-after',type=int,choices=[0,10])
    a=p.parse_args()
    if a.command=='prepare':print(json.dumps(prepare_execution(a.config,a.audit,a.output,a.resources),indent=2))
    elif a.command=='run':execute(a.plan,a.output,resume=a.resume,pause_after=a.pause_after)
    else:
        plan,config=execution_inputs(a.plan)
        train_loop(config,output_path(a.output),plan,resume=a.resume,pause_after=a.pause_after)
