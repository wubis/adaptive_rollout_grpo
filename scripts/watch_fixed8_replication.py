"""Retrieve one fixed-eight run without restarting learning or exposing credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.audit_learning_scores import artifact
from scripts.prepare_fixed8_replication import name
from replicate_fixed8 import checked


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_snapshot(path,expected,step,identities=None):
    if digest(path)!=expected:
        raise ValueError('Snapshot SHA256 differs from its receipt')
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('Snapshot CRC failed')
        prefix=f'checkpoints/step-{step:03d}/'
        if prefix+'manifest.json' not in z.namelist():
            raise ValueError('Expected snapshot step is absent')
        manifest=json.loads(z.read(prefix+'manifest.json'))
        if manifest['step']!=step:raise ValueError('Snapshot step differs')
        required={'weights.pt','optimizer.pt','rng.pt','state.json'}
        if set(manifest['files'])!=required:raise ValueError('Incomplete checkpoint member list')
        if identities is not None and manifest['identities']!=identities:
            raise ValueError('Checkpoint belongs to another execution plan')
        for filename,h in manifest['files'].items():
            if hashlib.sha256(z.read(prefix+filename)).hexdigest()!=h:
                raise ValueError('Checkpoint member hash differs')
        if hashlib.sha256(z.read('rollouts.jsonl')).hexdigest()!=manifest['rollout_sha256']:
            raise ValueError('Response prefix hash differs')


def verify_archive(path,receipt,identities=None):
    if Path(path).stat().st_size!=receipt['bytes'] or digest(path)!=receipt['sha256']:
        raise ValueError('Result archive differs from remote SHA256/size receipt')
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('Result archive CRC failed')
        if identities is not None and json.loads(z.read('plan.json'))!=identities:
            raise ValueError('Result archive belongs to another execution plan')


def watch(session,remote_name,run_id,output,*,plan,cli='colab',heartbeat=None,poll=20,deadline=4500):
    name(session);name(remote_name)
    if run_id not in ('seed-97','seed-113'):raise ValueError('Unknown frozen run')
    frozen,_,_=checked(plan,run_id)
    identities=dict(frozen,run_id=run_id)
    output=artifact(output);output.mkdir(parents=True,exist_ok=True)
    binding=dict(session=session,remote_name=remote_name,run_id=run_id,
                 plan_sha256=digest(Path(plan)/'plan.json'))
    binding_path=output/'collection.json'
    if binding_path.exists():
        if json.loads(binding_path.read_text())!=binding:
            raise ValueError('This download directory belongs to another run or execution plan')
    else:
        if any(output.iterdir()):raise ValueError('Choose a fresh collection directory')
        with binding_path.open('x') as file:file.write(json.dumps(binding,indent=2)+'\n')
    remote=f'/content/{remote_name}/artifacts/{run_id}'
    started=time.monotonic();verified=set();counter=0

    def fetch(source,destination,timeout=45):
        pending=destination.with_name(destination.name+'.download')
        try:
            with (output/'transfer.log').open('a') as log:
                r=subprocess.run([cli,'download','-s',session,source,str(pending)],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
            if r.returncode:return False
            pending.replace(destination);return True
        except subprocess.TimeoutExpired:return False

    # An interrupted local watcher may resume; remote learning is never resumed.
    for path in output.glob('step-*.snapshot.zip'):
        step=int(path.name.split('.')[0].split('-')[1])
        verify_snapshot(path,path.with_name(path.name+'.sha256').read_text().strip(),step,identities)
        verified.add(step)
    receipt_path=output/'archive-receipt.json'
    archive=output/'results.zip'
    if archive.exists() and receipt_path.exists():
        verify_archive(archive,json.loads(receipt_path.read_text()),identities)
        return dict(status='already_downloaded_unreviewed',sha256=digest(archive))
    while time.monotonic()-started<deadline:
        counter+=1
        state_path=output/'state.json'
        if fetch(remote+'/training/state.json',state_path):
            state=json.loads(state_path.read_text())
            last=state.get('last_snapshot',-1)
            if type(last) is not int or not -1<=last<=20:
                raise ValueError('Unexpected checkpoint index')
            for step in range(last+1):
                if step in verified:continue
                filename=f'step-{step:03d}.snapshot.zip'
                receipt=output/(filename+'.sha256')
                if not fetch(remote+'/training/'+filename+'.sha256',receipt):continue
                pending=output/(filename+'.pending')
                if not fetch(remote+'/training/'+filename,pending,90):continue
                verify_snapshot(pending,receipt.read_text().strip(),step,identities)
                pending.replace(output/filename);verified.add(step)
            for filename in ('ledger.json','rollouts.jsonl'):
                fetch(remote+'/training/'+filename,output/filename)
            progress=dict(status=state['status'],step=state['step'],
                pending_evaluation=state.get('pending_evaluation'),
                generated_tokens=state['ledger']['generated_tokens'],verified_snapshots=sorted(verified))
            (output/'watch-state.json').write_text(json.dumps(progress,indent=2)+'\n')
            print(json.dumps(progress),flush=True)
        if fetch(remote+'/archive-receipt.json',receipt_path):
            pending=output/'results.zip.pending'
            if fetch(remote+'.results.zip',pending,240):
                verify_archive(pending,json.loads(receipt_path.read_text()),identities)
                pending.replace(archive)
                fetch(remote+'/summary.json',output/'summary.json')
                return dict(status='downloaded_unreviewed',sha256=digest(archive),
                            verified_live_snapshots=sorted(verified))
        if heartbeat and counter%4==0:
            with (output/'heartbeat.log').open('a') as log:
                try:
                    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/colab_control.py'),
                        'exec','--session',session,'--file',str(heartbeat),
                        '--receipt',str(output/f'heartbeat-{time.time_ns()}.json'),'--idle-timeout','15'],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=35)
                except subprocess.TimeoutExpired:pass
        time.sleep(poll)
    raise TimeoutError('Local collection deadline; preserve files and inspect the remote job, do not restart it')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',required=True);p.add_argument('--remote-name',required=True)
    p.add_argument('--run-id',choices=['seed-97','seed-113'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True,help='Locally prepared package directory')
    p.add_argument('--colab',default=shutil.which('colab') or 'colab')
    p.add_argument('--heartbeat-file',type=Path)
    a=p.parse_args()
    print(json.dumps(watch(a.session,a.remote_name,a.run_id,a.output,
                           plan=a.plan,cli=a.colab,heartbeat=a.heartbeat_file),indent=2))
