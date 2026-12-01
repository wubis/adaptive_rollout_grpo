"""Bounded, sealed repetitions of the successful memory-safe fixed-eight learner."""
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

import checkpointed_fixed8 as original
from learning_controls import save, sha
import warmup_fixed8 as warmup

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT/'research/dev012_seed_replication.json'
SOURCES = tuple(dict.fromkeys(original.SOURCES + (
    'replicate_fixed8.py', 'research/dev012_seed_replication.json',
    'tests/test_seed_replication.py')))


def configuration(base, run_id, protocol):
    run = next((r for r in protocol['new_runs'] if r['run_id'] == run_id), None)
    if run is None:
        raise ValueError('Run is not registered')
    c = deepcopy(base)
    c.update(experiment='DEV-012', version=protocol['version'])
    for field in ('initialization_seed', 'rollout_seed'):
        c['warmup'][field] = run[field]
    return c


def prepare(base, stress, output):
    p = warmup.read(PROTOCOL)
    original.validate_config(base)
    if sha(base) != p['base_config_sha256']:
        raise ValueError('Replication base differs')
    out = warmup.output_path(output)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(base, out/'base-config.json')
    shutil.copyfile(stress, out/'stress-input.json')
    configs = {}
    for run in p['new_runs']:
        path = out/(run['run_id']+'.json')
        save(path, configuration(warmup.read(base), run['run_id'], p))
        configs[run['run_id']] = sha(path)
    plan = dict(experiment='DEV-012', protocol_sha256=sha(PROTOCOL),
                base_config_sha256=sha(base), stress_sha256=sha(stress),
                configurations=configs, source_sha256={n:sha(ROOT/n) for n in SOURCES})
    save(out/'plan.json', plan)
    data = {n:(ROOT/n).read_bytes() for n in SOURCES}
    for f in out.iterdir():
        data['plan/'+f.name] = f.read_bytes()
    manifest = {n:hashlib.sha256(b).hexdigest() for n,b in data.items()}
    with zipfile.ZipFile(out/'execution-package.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        for n,b in data.items():
            z.writestr(n,b)
        z.writestr('source-manifest.json',json.dumps(manifest,indent=2))
    return dict(files=len(manifest), package_sha256=sha(out/'execution-package.zip'), plan=plan)


def checked(directory, run_id):
    directory = Path(directory)
    plan, p = warmup.read(directory/'plan.json'), warmup.read(PROTOCOL)
    if (plan['experiment'] != 'DEV-012' or plan['protocol_sha256'] != sha(PROTOCOL)
            or sha(directory/'base-config.json') != p['base_config_sha256']
            or plan['base_config_sha256'] != p['base_config_sha256']
            or sha(original.MANIFEST) != p['base_manifest_sha256']
            or sha(ROOT/'verifier_v2.py') != p['scorer_sha256']
            or sha(directory/'stress-input.json') != plan['stress_sha256']
            or set(plan['source_sha256']) != set(SOURCES)
            or any(sha(ROOT/n) != h for n,h in plan['source_sha256'].items())):
        raise ValueError('Replication source/data/scorer seal differs')
    base = original.validate_config(directory/'base-config.json')
    c = configuration(base, run_id, p)
    if (set(plan['configurations']) != {r['run_id'] for r in p['new_runs']}
            or sha(directory/(run_id+'.json')) != plan['configurations'][run_id]
            or warmup.read(directory/(run_id+'.json')) != c):
        raise ValueError('Replication settings differ from frozen seeds')
    return plan, p, c


def run(directory, run_id, output):
    plan,p,_ = checked(directory,run_id)
    output = warmup.output_path(output)
    output.mkdir(parents=True,exist_ok=False)
    started = monotonic()
    error = None
    save(output/'plan.json',dict(plan,run_id=run_id))
    save(output/'deadlines.json',dict(
        verification=started+p['maximum_memory_verification_seconds_per_run'],
        whole=started+p['maximum_supervised_seconds_per_run']))
    command = [sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker',
               '--plan',str(directory),'--run-id',run_id,'--output',str(output)]
    with (output/'training.console.log').open('x') as log:
        child = subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None and not (output/'memory/report.json').exists():
                if monotonic() > warmup.read(output/'deadlines.json')['verification']:
                    raise TimeoutError('Memory verification deadline')
                try:
                    child.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
            code = child.wait(timeout=max(0,p['maximum_supervised_seconds_per_run']-(monotonic()-started)))
            if code:
                error = 'Replication worker failed; preserve partial consumption'
        except (TimeoutError,subprocess.TimeoutExpired) as exc:
            error = type(exc).__name__+': '+str(exc)
        finally:
            if child.poll() is None:
                child.kill();child.wait()
            limits = dict(maximum_generated_tokens_including_preflight=p['maximum_generated_tokens_per_run'],
                          scoring_interpretation='Recorded final-answer-v2 only; independent mathematical review pending.')
            result = original.bounded_fixed8.diagnostic.summarize(output,limits,monotonic()-started,error)
            result.update(experiment='DEV-012',run_id=run_id)
            save(output/'summary.json',result)
            # Create-only final archive; live consumers wait for this atomic rename.
            archive = output.with_suffix('.results.zip')
            pending = archive.with_suffix('.zip.pending')
            with zipfile.ZipFile(pending,'x',zipfile.ZIP_DEFLATED) as z:
                for f in sorted(output.rglob('*')):
                    if f.is_file() and not f.name.endswith(('.snapshot.zip','.snapshot.zip.sha256')):
                        z.write(f,f.relative_to(output))
            if archive.exists():
                raise FileExistsError('Final archive already exists')
            pending.rename(archive)
            save(output/'archive-receipt.json',dict(bytes=archive.stat().st_size,sha256=sha(archive)))
            print(json.dumps(result,indent=2),flush=True)
    if error:
        raise RuntimeError(error)


def worker(directory,run_id,output):
    plan,_,config = checked(directory,run_id)
    backend = original.MemoryBackend()
    model,tokenizer = backend.load(config['warmup']['initialization_seed'])
    original.verify_memory(model,tokenizer,backend,config,
                           warmup.read(directory/'stress-input.json'),output/'memory')
    deadlines = warmup.read(output/'deadlines.json')
    if monotonic() > deadlines['verification']:
        raise TimeoutError('Memory verification exceeded deadline')
    runtime = deepcopy(config)
    runtime['warmup']['worker_wall_seconds'] = deadlines['whole']-monotonic()
    save(output/'runtime-config.json',runtime)
    warmup.train_loop(runtime,output/'training',dict(plan,run_id=run_id),backend)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','worker'])
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.command == 'run':
        run(args.plan,args.run_id,args.output)
    else:
        worker(args.plan,args.run_id,args.output)
