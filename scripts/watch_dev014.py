"""Back up clean prompt boundaries and the terminal CUDA attempt to the local machine."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

# Runs on the user's named runtime. Only exports study output back to that user.
REMOTE = '''import hashlib, json, pathlib, zipfile, os
root=pathlib.Path('/content/dev014'); run=root/'run'
def read(p): return json.loads(p.read_bytes())
def sha(b): return hashlib.sha256(b).hexdigest()
s=read(run/'summary.json') if (run/'summary.json').exists() else {}
proc=pathlib.Path('/proc')/(root/'worker.pid').read_text().strip()/'stat'
alive=proc.exists() and proc.read_text().split(') ')[-1][0]!='Z'
terminal=s.get('status') in ('complete','failed') or not alive
bound=read(run/'progress.json') if (run/'progress.json').exists() else None
n=len(bound['report']['prompts']) if bound else -1
name='final' if terminal else 'boundary-'+str(n)
output=dict(status=s.get('status'),alive=alive,completed=n,generated=read(run/'ledger.json')['generated_tokens'] if (run/'ledger.json').exists() else 0,terminal=terminal)
if terminal or (bound and n%2==0):
 dest=root/(name+'.zip')
 if not dest.exists():
  tmp=dest.with_suffix('.pending'); files={}
  if terminal:
   for p in run.glob('*'):
    if p.is_file(): files['run/'+p.name]=p.read_bytes()
   files['console.txt']=(root/'console.txt').read_bytes()
  else:
   prefix=b''.join((run/'rollouts.jsonl').read_bytes().splitlines(keepends=True)[:16+36*n]); assert sha(prefix)==bound['rollouts_sha256']
   led=dict(limit=223232,generated_tokens=bound['report']['generated'],input_tokens=bound['report']['input_tokens'],pending=None)
   ledger=(json.dumps(led,indent=2)+'\\n').encode(); assert sha(ledger)==bound['ledger_sha256']
   files={'run/rollouts.jsonl':prefix,'run/ledger.json':ledger,'run/progress.json':json.dumps(bound).encode(),
          'run/summary.json':json.dumps(bound['report']).encode(),'run/deadline.json':(run/'deadline.json').read_bytes()}
  files['source-manifest.json']=(root/'source-manifest.json').read_bytes()
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for k,v in files.items(): z.writestr(k,v)
   if terminal or n==0:
    for folder in ('initial','trained'):
     for p in (run/folder).glob('*'): z.write(p,'run/'+folder+'/'+p.name)
  tmp.replace(dest)
 output.update(archive=dest.name,sha256=sha(dest.read_bytes()))
print('DEV014_STATUS '+json.dumps(output),flush=True)
'''


def watch(session, output, cli):
    output.mkdir(parents=True,exist_ok=True)
    source=output/'preserve.py'
    source.write_text(REMOTE)
    attempt=int(time.time())
    failures=0
    while True:
        receipt=output/f'receipt-{attempt}.json'; attempt+=1
        call=subprocess.run([sys.executable,'scripts/colab_control.py','exec','--session',session,'--file',str(source),
                             '--receipt',str(receipt),'--idle-timeout','60'],capture_output=True,text=True,timeout=115)
        if call.returncode:
            failures+=1
            print(call.stderr[-1200:],file=sys.stderr,flush=True)
            if failures>=4:
                raise RuntimeError('Four consecutive remote inspections failed')
            time.sleep(15*failures)
            continue
        failures=0
        line=next(s for s in call.stdout.splitlines() if s.startswith('DEV014_STATUS '))
        status=json.loads(line.split(' ',1)[1]); print(line,flush=True)
        if 'archive' in status:
            path=output/status['archive']
            if not path.exists():
                pending=path.with_suffix('.download')
                subprocess.run([cli,'download','-s',session,'/content/dev014/'+path.name,str(pending)],check=True,timeout=150)
                if hashlib.sha256(pending.read_bytes()).hexdigest()!=status['sha256']:
                    raise ValueError('Downloaded archive hash differs from runtime')
                with zipfile.ZipFile(pending) as z:
                    if z.testzip() is not None: raise ValueError('Archive member CRC failure')
                pending.replace(path)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=status['sha256']:
                raise ValueError('Retained archive changed')
        if status['terminal']:
            if status['status']!='complete': raise RuntimeError('Incomplete job preserved')
            return
        time.sleep(45)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('session');p.add_argument('output',type=Path);p.add_argument('--cli',default='colab')
    args=p.parse_args();watch(args.session,args.output,args.cli)
