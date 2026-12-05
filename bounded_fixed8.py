"""One hard-bounded main learning attempt, retaining prior resource-screen costs."""
import os
os.environ['USE_TF']='0'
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

import fixed8_diagnostic as diagnostic
from fixed8_diagnostic_t4 import BatchedBackend
from learning_controls import save,sha
import warmup_fixed8 as warmup

ROOT=Path(__file__).resolve().parent
PROTOCOL=ROOT/'research/dev010_bounded_fixed8.json'
SOURCES=tuple(dict.fromkeys(diagnostic.SOURCES+('fixed8_diagnostic_t4.py','bounded_fixed8.py',
    'research/dev010_bounded_fixed8.json','tests/test_bounded_fixed8.py','tests/test_diagnostic_t4.py',
    'research/dev009_cached_execution.json','research/dev009_t4_execution.json')))


def settings(config,protocol):
    result=deepcopy(config)
    result['warmup'].update(generation_microbatch=8,evaluation_batch_size=4,
        maximum_generated_tokens=protocol['maximum_generated_tokens_including_preflight']-protocol['carry_generated_tokens'],
        worker_wall_seconds=protocol['maximum_supervised_seconds_including_preflight']-protocol['carry_supervised_seconds'])
    if result['warmup']['optimizer_updates_target']!=20 or len(result['training'])!=40 or len(result['validation'])!=64:
        raise ValueError('The main target and question support cannot be reduced')
    return result


def prepare(base,carry,output):
    base=Path(base);protocol=warmup.read(PROTOCOL);warmup.validate_config(base/'base-config.json')
    if sha(carry)!=protocol['carry_archive_sha256']:raise ValueError('Carry identity mismatch')
    with zipfile.ZipFile(carry) as z:
        prior=json.loads(z.read('summary.json'))
        if any(n.startswith('training/') for n in z.namelist()) or prior['generated_tokens']!=protocol['carry_generated_tokens'] or prior['supervised_seconds']!=protocol['carry_supervised_seconds']:
            raise ValueError('Carry includes a prior main attempt or different consumption')
    output=warmup.output_path(output);output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(base/'base-config.json',output/'base-config.json');shutil.copyfile(carry,output/'carry-results.zip')
    plan=dict(experiment='DEV-010',protocol_sha256=sha(PROTOCOL),config_sha256=sha(output/'base-config.json'),
        carry_sha256=sha(carry),source_sha256={n:sha(ROOT/n) for n in SOURCES})
    save(output/'plan.json',plan)
    data={n:(ROOT/n).read_bytes() for n in SOURCES}
    for n in ('base-config.json','carry-results.zip','plan.json'):data['plan/'+n]=(output/n).read_bytes()
    manifest={n:hashlib.sha256(b).hexdigest() for n,b in data.items()}
    with zipfile.ZipFile(output/'execution-package.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n,b in data.items():z.writestr(n,b)
        z.writestr('source-manifest.json',json.dumps(manifest,indent=2))
    return dict(files=len(manifest),package_sha256=sha(output/'execution-package.zip'))


def checked(directory):
    directory=Path(directory);plan=warmup.read(directory/'plan.json');p=warmup.read(PROTOCOL)
    if (plan['experiment']!='DEV-010' or plan['protocol_sha256']!=sha(PROTOCOL)
            or sha(directory/'carry-results.zip')!=plan['carry_sha256'] or plan['carry_sha256']!=p['carry_archive_sha256']
            or sha(directory/'base-config.json')!=p['base_config_sha256'] or plan['config_sha256']!=p['base_config_sha256']
            or set(plan['source_sha256'])!=set(SOURCES) or any(sha(ROOT/n)!=h for n,h in plan['source_sha256'].items())):
        raise ValueError('Bounded learning source/config identity differs')
    return plan,p,warmup.validate_config(directory/'base-config.json')


def run(directory,output):
    plan,p,config=checked(directory);output=warmup.output_path(output);output.mkdir(parents=True,exist_ok=False)
    started=monotonic();error=None
    with zipfile.ZipFile(Path(directory)/'carry-results.zip') as z:
        for n in z.namelist():
            if '..' in Path(n).parts:raise ValueError('Unsafe carry member')
            if not n.startswith(('preflight/','prior-probe/','probe/')):continue
            target=output/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
    save(output/'plan.json',plan);save(output/'runtime-config.json',settings(config,p))
    command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--plan',str(directory),'--output',str(output)]
    with (output/'training.console.log').open('x') as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        try:
            code=process.wait(timeout=max(0,p['main_supervised_allowance']-(monotonic()-started)))
            if code:error='Main worker failed; retain consumption and do not retry'
        except subprocess.TimeoutExpired:
            process.kill();process.wait();error='Combined hard deadline exhausted'
        finally:
            result=diagnostic.summarize(output,p,p['carry_supervised_seconds']+monotonic()-started,error)
            result['experiment']='DEV-010';result['prior_resource_screens_reclassified']=False
            save(output/'summary.json',result)
            archive=output.with_suffix('.results.zip')
            with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
                for f in sorted(output.rglob('*')):
                    if f.is_file():z.write(f,f.relative_to(output))
            print(json.dumps(dict(summary=result,archive=str(archive),archive_sha256=sha(archive)),indent=2),flush=True)
    if error:raise RuntimeError(error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','worker'])
    for n in ('base','carry','plan','output'):p.add_argument('--'+n,type=Path,required=n=='output')
    a=p.parse_args()
    if a.command=='prepare':print(json.dumps(prepare(a.base,a.carry,a.output),indent=2))
    elif a.command=='run':run(a.plan,a.output)
    else:
        plan,protocol,config=checked(a.plan);runtime=settings(config,protocol)
        if warmup.read(a.output/'runtime-config.json')!=runtime:raise ValueError('Runtime settings drift')
        warmup.train_loop(runtime,a.output/'training',plan,BatchedBackend())
