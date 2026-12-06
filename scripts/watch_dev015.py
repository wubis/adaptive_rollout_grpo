"""Download each immutable evaluation-boundary archive from the named Colab job."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import sleep, time
import zipfile

REMOTE = """import json,pathlib
root=pathlib.Path('/content/dev015/artifacts/dev015-series')
read=lambda p:json.loads(p.read_text())
receipts=[read(p) for p in sorted((root/'archives').glob('*.receipt.json'))]
progress={p.parent.name:read(p) for p in root.glob('*/progress.json')}
errors={p.name:read(p) for p in root.glob('*.failure.json')}
series=read(root/'series.json') if (root/'series.json').exists() else None
print('DEV015 '+json.dumps(dict(receipts=receipts,progress=progress,errors=errors,series=series)),flush=True)
"""


def verify_file(path, receipt):
    if path.stat().st_size != receipt['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=receipt['sha256']:
        raise ValueError('Archive identity differs')
    with zipfile.ZipFile(path) as z:
        if z.testzip(): raise ValueError('Archive CRC differs')


def watch(session, output, cli):
    output.mkdir(parents=True,exist_ok=True)
    source=output/'inspect.py';source.write_text(REMOTE)
    while True:
        receipt=output/f'inspection-{time():.6f}.json'
        try:
            call=subprocess.run([sys.executable,'scripts/colab_control.py','exec','--session',session,'--file',
                         str(source),'--receipt',str(receipt),'--idle-timeout','75'],capture_output=True,text=True,
                         timeout=115,check=True)
            line=next(line for line in call.stdout.splitlines() if line.startswith('DEV015 '))
            status=json.loads(line[7:])
            for archive in status['receipts']:
                name=archive['name'];p=output/name
                if Path(name).name!=name or not name.endswith('.zip'):raise ValueError('Bad archive name')
                if not p.exists():
                    tmp=p.with_suffix('.download')
                    subprocess.run([cli,'download','-s',session,'/content/dev015/artifacts/dev015-series/archives/'+name,
                                    str(tmp)],check=True,timeout=150)
                    verify_file(tmp,archive);tmp.replace(p)
                    print('SAVED',name,archive['sha256'],flush=True)
            tmp=output/'latest.tmp';tmp.write_text(json.dumps(status,indent=2));tmp.replace(output/'latest.json')
            if status['series'] is not None:
                for archive in status['receipts']: verify_file(output/archive['name'],archive)
                print('TERMINAL',status['series'],flush=True)
                return
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError,StopIteration) as exc:
            print('Transient Colab inspection/download error',type(exc).__name__,flush=True)
        sleep(55)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('session');p.add_argument('output',type=Path)
    p.add_argument('--cli',default='colab');a=p.parse_args();watch(a.session,a.output,a.cli)
