"""Supervise a separately registered fixed-eight diagnostic with known score limits."""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic
import zipfile

from learning_controls import init_metrics, save, sha
from pilot_fixed8 import training_totals
import warmup_fixed8 as warmup

ROOT=Path(__file__).resolve().parent
PROTOCOL=ROOT/'research/dev009_fixed8_diagnostic.json'
SOURCES=tuple(dict.fromkeys(warmup.SOURCES+('fixed8_diagnostic.py','pilot_fixed8.py',
    'research/dev009_fixed8_diagnostic.json','tests/test_fixed8_diagnostic.py',
    'research/audit_learning_scores.py','research/prepare_learning_signal.py','tests/test_learning_score_audit.py',
    'tests/test_fixed8.py','tests/test_learning_controls.py')))


def prepare(config_path, archive, diagnostic_report, output):
    output=warmup.output_path(output)
    if output.exists():raise FileExistsError('Choose a fresh diagnostic package directory')
    config=warmup.validate_config(config_path);protocol=warmup.read(PROTOCOL)
    for path,key in ((config_path,'base_config_sha256'),(warmup.PROTOCOL,'base_protocol_sha256'),
                     (archive,'preflight_archive_sha256'),(diagnostic_report,'known_diagnostic_sha256')):
        if sha(path)!=protocol[key]:raise ValueError('Registered diagnostic input identity differs')
    with zipfile.ZipFile(archive) as z:old=json.loads(z.read('v2/config.json'))
    inputs=dict(training=old['training'][:2],validation=old['validation'][:4])
    if {r['prompt_id'] for rows in inputs.values() for r in rows}&{r['prompt_id'] for s in ('training','validation') for r in config[s]}:
        raise ValueError('Preflight overlaps new diagnostic questions')
    output.mkdir(parents=True)
    (output/'base-config.json').write_bytes(Path(config_path).read_bytes())
    save(output/'preflight-inputs.json',inputs)
    plan=dict(experiment='DEV-009',protocol_sha256=sha(PROTOCOL),config_sha256=sha(config_path),
        preflight_inputs_sha256=sha(output/'preflight-inputs.json'),
        source_sha256={name:sha(ROOT/name) for name in SOURCES},
        can_promote_allocator=False,can_claim_mathematical_accuracy_improvement=False)
    save(output/'plan.json',plan)
    data={n:(ROOT/n).read_bytes() for n in SOURCES}
    for name in ('plan.json','base-config.json','preflight-inputs.json'):data['plan/'+name]=(output/name).read_bytes()
    manifest={n:hashlib.sha256(b).hexdigest() for n,b in data.items()}
    with zipfile.ZipFile(output/'execution-package.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name,content in data.items():z.writestr(name,content)
        z.writestr('source-manifest.json',json.dumps(manifest,indent=2))
    return dict(files=len(manifest),package_sha256=sha(output/'execution-package.zip'),plan=plan)


def checked_plan(directory):
    directory=Path(directory);plan=warmup.read(directory/'plan.json');protocol=warmup.read(PROTOCOL)
    if (plan['experiment']!='DEV-009' or plan['protocol_sha256']!=sha(PROTOCOL)
            or sha(directory/'base-config.json')!=plan['config_sha256']
            or plan['config_sha256']!=protocol['base_config_sha256']
            or sha(directory/'preflight-inputs.json')!=plan['preflight_inputs_sha256']
            or set(plan['source_sha256'])!=set(SOURCES)
            or any(sha(ROOT/n)!=h for n,h in plan['source_sha256'].items())):
        raise ValueError('Diagnostic source/config seal differs')
    return plan,protocol,warmup.validate_config(directory/'base-config.json')


def preflight(config, inputs, output, protocol, backend=None):
    import torch
    from fixed8 import group_advantages
    backend=backend or warmup.Backend();output=Path(output);output.mkdir(exist_ok=False,parents=True)
    settings=config['warmup'];started=monotonic()
    ledger=dict(path=str(output/'ledger.json'),limit=protocol['maximum_preflight_tokens'],
                generated_tokens=0,input_tokens=0,pending=None)
    save(ledger['path'],{k:v for k,v in ledger.items() if k!='path'})
    model,tokenizer=backend.load(settings['initialization_seed']);optimizer=backend.optimizer(model,settings)
    load_seconds=monotonic()-started
    torch.manual_seed(protocol['preflight_seed']);random.seed(protocol['preflight_seed'])
    groups=[];metrics=init_metrics();metrics['mixed_groups']=2
    before=monotonic()
    with (output/'rollouts.jsonl').open('x') as log:
        for row in inputs['training']:
            prompt,answers,input_tokens=backend.collect(model,tokenizer,row,settings,ledger)
            metrics['generated_tokens']+=sum(a.ids.numel() for a in answers);metrics['input_tokens']+=input_tokens
            groups.append((prompt,answers,group_advantages([0,1]*4)))
            for a in answers:log.write(json.dumps(dict(phase='preflight_training',prompt_id=row['prompt_id'],completion=a.text,token_ids=a.ids.tolist()))+'\n')
        backend.update(model,groups,metrics,optimizer)
        if metrics['optimized_tokens']!=metrics['generated_tokens']:raise ValueError('Preflight optimized-token mismatch')
        train_seconds=monotonic()-before
        optimizer.zero_grad(set_to_none=True);groups.clear()
        before=monotonic()
        results=backend.evaluate(model,tokenizer,inputs['validation'],settings,ledger)
        eval_seconds=monotonic()-before
        for row,(_,a) in zip(inputs['validation'],results,strict=True):
            log.write(json.dumps(dict(phase='preflight_evaluation',prompt_id=row['prompt_id'],completion=a.text,token_ids=a.ids.tolist()))+'\n')
    estimate=(load_seconds+20*train_seconds+48*eval_seconds)*protocol['preflight_forecast_safety_factor']+protocol['checkpoint_time_allowance_seconds']
    report=dict(status='passed',resources=backend.resources(),load_seconds=load_seconds,
        train_update_seconds=train_seconds,evaluation_batch_seconds=eval_seconds,
        estimated_main_seconds=estimate,elapsed_seconds=monotonic()-started,
        generated_tokens=ledger['generated_tokens'],input_tokens=ledger['input_tokens'],
        pending=ledger['pending'],peak_allocated_bytes=backend.peak_memory(),update=metrics,
        synthetic_alternating_rewards=True,can_claim_accuracy=False)
    save(output/'report.json',report)
    return report


def summarize(output, protocol, elapsed, error=None):
    output=Path(output)
    ledgers={phase:warmup.read(output/phase/'ledger.json') for phase in ('preflight','training') if (output/phase/'ledger.json').exists()}
    state=warmup.read(output/'training/state.json') if (output/'training/state.json').exists() else None
    generated=sum(l['generated_tokens'] for l in ledgers.values())
    reserved=sum((l.get('pending') or {}).get('tokens',0) for l in ledgers.values())
    complete=bool(state and state['status']=='completed' and state.get('step')==20 and len(state['updates'])==20
        and all(len(state['evaluations'].get(str(k),{}).get('rewards',[]))==64 for k in (0,10,20)))
    result=dict(experiment='DEV-009',status='completed' if complete and not error else 'inconclusive',
        error=error,generated_tokens=generated,outstanding_reserved_tokens=reserved,
        conservative_generated_upper_bound=generated+reserved,supervised_seconds=elapsed,
        ledgers=ledgers,can_promote_allocator=False,can_claim_mathematical_accuracy_improvement=False,
        scoring_interpretation=protocol['scoring_interpretation'])
    if state:
        totals=training_totals(state['updates'])
        result.update(completed_updates=totals['completed_updates'],training_tokens=totals['generated_tokens'],
            optimized_tokens=totals['optimized_tokens'],mixed_groups=totals['mixed_groups'],
            evaluation_tokens=sum(e['tokens'] for e in state['evaluations'].values()),
            evaluation_correct={k:sum(v['rewards']) for k,v in state['evaluations'].items()},
            recorded_reward_screen=state.get('primary'))
    if generated+reserved>protocol['maximum_generated_tokens_including_preflight']:
        raise ValueError('Combined diagnostic token envelope exceeded')
    save(output/'summary.json',result)
    return result


def run(plan_directory, output):
    plan,protocol,config=checked_plan(plan_directory);output=warmup.output_path(output)
    output.mkdir(parents=True,exist_ok=False);started=monotonic();error=None
    save(output/'plan.json',plan)
    def child(stage,seconds):
        command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--plan',str(plan_directory),'--output',str(output),'--stage',stage]
        with (output/(stage+'.console.log')).open('x') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:code=process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                process.kill();process.wait();raise TimeoutError(stage+' supervised deadline exhausted')
        if code:raise RuntimeError(stage+' failed; preserve partial ledgers, no automatic retry')
    try:
        child('preflight',protocol['maximum_preflight_seconds'])
        report=warmup.read(output/'preflight/report.json')
        remaining=protocol['maximum_supervised_seconds_including_preflight']-(monotonic()-started)
        if report['pending'] is not None or report['estimated_main_seconds']>remaining:
            raise RuntimeError('Measured throughput cannot fit the remaining twenty-update allowance')
        runtime=deepcopy(config)
        runtime['warmup']['maximum_generated_tokens']=protocol['maximum_generated_tokens_including_preflight']-report['generated_tokens']
        runtime['warmup']['worker_wall_seconds']=remaining
        save(output/'runtime-config.json',runtime)
        child('training',max(0,protocol['maximum_supervised_seconds_including_preflight']-(monotonic()-started)))
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
    finally:
        summary=summarize(output,protocol,monotonic()-started,error)
        archive=output.with_suffix('.results.zip')
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(output.rglob('*')):
                if path.is_file():z.write(path,path.relative_to(output))
        print(json.dumps(dict(summary=summary,archive=str(archive),archive_sha256=sha(archive)),indent=2),flush=True)
    if error:raise RuntimeError(error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','worker'])
    for name in ('config','archive','audit','plan','output'):p.add_argument('--'+name,type=Path,required=name=='output')
    p.add_argument('--stage',choices=['preflight','training']);a=p.parse_args()
    if a.command=='prepare':print(json.dumps(prepare(a.config,a.archive,a.audit,a.output),indent=2))
    elif a.command=='run':run(a.plan,a.output)
    else:
        plan,protocol,config=checked_plan(a.plan)
        if a.stage=='preflight':preflight(config,warmup.read(a.plan/'preflight-inputs.json'),a.output/'preflight',protocol)
        else:
            runtime=warmup.read(a.output/'runtime-config.json');report=warmup.read(a.output/'preflight/report.json')
            expected=deepcopy(config);expected['warmup']['maximum_generated_tokens']-=report['generated_tokens']
            expected['warmup']['worker_wall_seconds']=runtime['warmup']['worker_wall_seconds']
            if runtime!=expected or not 0<runtime['warmup']['worker_wall_seconds']<=3600:
                raise ValueError('Runtime config differs beyond consumed budget debits')
            warmup.train_loop(runtime,a.output/'training',plan)
