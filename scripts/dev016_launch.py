"""Launch one frozen stage on an active, supervised DEV-016 T4."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import time

from scripts.dev016_watch import watch

p=argparse.ArgumentParser()
p.add_argument('stage',choices=('algebra','reference','control'))
p.add_argument('directory',type=Path)
p.add_argument('--cli',default='.venv/bin/colab')
args=p.parse_args()
lease=args.directory/'lease'
active=json.loads((lease/'active.json').read_text())
deadline=active['start_unix']+json.loads(Path('research/dev016_protocol.json').read_text())['resource']['max_hours']*3600-120
if time()>=deadline or (lease/'released.json').exists():
    raise RuntimeError('Assignment reservation ended')
if args.stage!='algebra' and not (args.directory/'downloads/algebra.zip').is_file():
    raise RuntimeError('Preserve the Algebra screen before starting another stage')
source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
bootstrap=args.directory/('start-'+args.stage+'.py')
with bootstrap.open('x') as f:
    f.write(f'DEV016_COMMIT = {source!r}\nDEV016_STAGE = {args.stage!r}\nDEV016_DEADLINE = {deadline!r}\n')
    f.write(Path('scripts/dev016_colab_stage.py').read_text())
receipt=args.directory/('launch-'+args.stage+'.json')
call=subprocess.run([sys.executable,'scripts/colab_control.py','exec','--session',active['session'],
                     '--file',str(bootstrap),'--receipt',str(receipt),'--idle-timeout','300'])
if call.returncode and json.loads(receipt.read_text())['status']!='unknown':
    raise RuntimeError('Stage launch failed')
watch(args.stage,args.directory/'downloads',active['session'],args.cli,deadline=deadline)
