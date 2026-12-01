"""Rebuild the public frozen study and emit single-step Colab control scripts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learning_controls import save,sha
from research.audit_learning_scores import artifact
from research.prepare_memory_study import prepare as prepare_config
from verifier import boxed_answer
import replicate_fixed8


def name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,62}',value):
        raise ValueError('Choose a simple new remote directory name')
    return value


def source_file(path,download=False):
    plan=json.loads((ROOT/'replay_feasibility.json').read_text())
    path=Path(path)
    if not path.exists() and download:
        path=artifact(path);path.parent.mkdir(parents=True,exist_ok=True)
        url=('https://huggingface.co/datasets/'+plan['dataset']+'/resolve/'
             +plan['dataset_revision']+'/'+plan['dataset_file'])
        with urllib.request.urlopen(url,timeout=90) as response:
            raw=response.read(16*1024*1024+1)
        if hashlib.sha256(raw).hexdigest()!=plan['dataset_sha256']:
            raise ValueError('Downloaded dataset does not match the pinned bytes')
        with path.open('xb') as file:file.write(raw)
    if sha(path)!=plan['dataset_sha256']:
        raise ValueError('Dataset identity differs')
    return path


def controls(remote_name,package_sha,runs):
    remote='/content/'+name(remote_name)
    setup=f'''import hashlib,json,pathlib,subprocess,sys,traceback,zipfile
source=pathlib.Path({remote!r})
archive=pathlib.Path('/content/fixed8-replication.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={package_sha!r}
source.mkdir(exist_ok=False)
try:
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('source-manifest.json'))
  assert set(z.namelist())==set(manifest)|{{'source-manifest.json'}}
  for n,h in manifest.items():
   p=pathlib.PurePosixPath(n);assert not p.is_absolute() and '..' not in p.parts
   raw=z.read(n);assert hashlib.sha256(raw).hexdigest()==h
   f=source/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)
 (source/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
 (source/'artifacts').mkdir()
 print('SOURCE_HASHES_VERIFIED',len(manifest),flush=True)
 subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(source/'requirements-warmup.txt')],check=True,timeout=240)
 subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests'],cwd=source,check=True,timeout=90)
 for n,h in manifest.items():assert hashlib.sha256((source/n).read_bytes()).hexdigest()==h
 import torch
 assert torch.cuda.is_available()
 (source/'artifacts/setup.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),cuda_version=torch.version.cuda,package_sha256={package_sha!r},source_files=len(manifest)),indent=2))
 print('SETUP_COMPLETE_NO_LEARNING_STARTED',flush=True)
except BaseException:
 (source/'setup-error.txt').write_text(traceback.format_exc())
 raise
'''
    scripts={'setup.py':setup}
    for run in runs:
        rid=run['run_id']
        scripts['launch-'+rid+'.py']=f'''import hashlib,json,pathlib,subprocess,sys,time
source=pathlib.Path({remote!r})
assert (source/'artifacts/setup.json').exists()
manifest=json.loads((source/'source-manifest.json').read_text())
assert all(hashlib.sha256((source/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
subprocess.run([sys.executable,'-B','-c',{'from replicate_fixed8 import checked; checked("plan",'+repr(rid)+')'!r}],cwd=source,check=True,timeout=30)
output=source/'artifacts'/{rid!r}
assert not output.exists(),'Do not duplicate or overwrite a learning attempt'
marker=source/'artifacts'/{(rid+'.job.json')!r}
lock=source/'artifacts/launch.lock'
with lock.open('x') as f:f.write({rid!r})
try:
 for other in {[r['run_id'] for r in runs]!r}:
  previous=source/'artifacts'/(other+'.job.json')
  if other!={rid!r} and previous.exists():
   receipt_path=source/'artifacts'/other/'archive-receipt.json'
   assert receipt_path.exists(),'Another attempt is active or not preserved; inspect it before launching'
   receipt=json.loads(receipt_path.read_text())
   archive=source/'artifacts'/(other+'.results.zip')
   assert archive.stat().st_size==receipt['bytes'] and hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
 with marker.open('x') as f:
  f.write(json.dumps(dict(status='launching',run_id={rid!r},at_unix=time.time())))
 log=(source/'artifacts'/{(rid+'.outer.log')!r}).open('x')
 child=subprocess.Popen([sys.executable,'-u','-B',str(source/'replicate_fixed8.py'),'run','--plan',str(source/'plan'),'--run-id',{rid!r},'--output',str(output)],cwd=source,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 pending=marker.with_suffix('.tmp')
 pending.write_text(json.dumps(dict(status='launched',pid=child.pid,run_id={rid!r},at_unix=time.time()),indent=2))
 pending.replace(marker)
 print('BOUNDED_RUN_STARTED',{rid!r},child.pid,flush=True)
finally:
 lock.unlink()
'''
    scripts['status.py']=f'''import json,pathlib,time
source=pathlib.Path({remote!r})
print('OBSERVED_AT',time.time())
for rid in {[r['run_id'] for r in runs]!r}:
 p=source/'artifacts'/rid/'training/state.json'
 if p.exists():
  d=json.loads(p.read_text())
  print(rid,json.dumps(dict(status=d['status'],step=d['step'],pending_evaluation=d.get('pending_evaluation'),ledger=d['ledger'],scores={{k:sum(v['rewards']) for k,v in d['evaluations'].items()}})))
 else:print(rid,'no training state; inspect setup/job/console before any retry')
'''
    scripts['verify.py']=f'''import hashlib,json,pathlib,time,zipfile
source=pathlib.Path({remote!r})
manifest=json.loads((source/'source-manifest.json').read_text())
assert all(hashlib.sha256((source/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
archives={{}}
for rid in {[r['run_id'] for r in runs]!r}:
 receipt=json.loads((source/'artifacts'/rid/'archive-receipt.json').read_text())
 archive=source/'artifacts'/(rid+'.results.zip')
 assert archive.stat().st_size==receipt['bytes'] and hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 archives[rid]=receipt
proof=dict(status='hashes_and_archives_verified',source_files=len(manifest),archives=archives,at_unix=time.time(),scientific_adjudication=False)
(source/'artifacts/preservation-proof.json').write_text(json.dumps(proof,indent=2))
print(json.dumps(proof),flush=True)
'''
    return scripts


def build(source,output,remote_name):
    import pyarrow.parquet as parquet
    name(remote_name)
    source=source_file(source)
    output=artifact(output);output.mkdir(parents=True,exist_ok=False)
    base=output/'base-config.json';prepare_config(source,base)
    row=parquet.read_table(source).to_pylist()[960]
    stress=dict(prompt_id='math-algebra-train-960',problem=row['problem'],
                gold_answer=boxed_answer(row['solution']),level=row['level'])
    path=output/'stress-input.json';save(path,stress)
    package=output/'package'
    result=replicate_fixed8.prepare(base,path,package)
    protocol=json.loads(replicate_fixed8.PROTOCOL.read_text())
    scripts=controls(remote_name,result['package_sha256'],protocol['new_runs'])
    control=output/'control';control.mkdir()
    for filename,code in scripts.items():
        with (control/filename).open('x') as file:file.write(code)
    metadata=dict(experiment='DEV-012',remote_source='/content/'+name(remote_name),
        package_sha256=result['package_sha256'],base_config_sha256=sha(base),stress_sha256=sha(path),
        configurations=result['plan']['configurations'],source_files=result['files'],
        control_sha256={n:sha(control/n) for n in scripts},
        purpose='Reproduction of an inspected development study; not a new confirmation or an allocator.')
    save(output/'preparation.json',metadata)
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'artifacts/inputs/algebra-train.parquet')
    p.add_argument('--download-input',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--remote-name',required=True)
    a=p.parse_args();name(a.remote_name)
    print(json.dumps(build(source_file(a.source,a.download_input),a.output,a.remote_name),indent=2))
