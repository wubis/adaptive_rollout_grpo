"""Execute a single pinned DEV-016 stage in the named Colab runtime.

The host prepends DEV016_COMMIT and DEV016_STAGE. The session controller owns
the assignment deadline, downloads, digest comparison and release.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlretrieve

root = Path('/content/dev016')
if not root.exists():
    subprocess.run(['git', 'clone', '--quiet', '--branch', 'research/dev016-learning-baseline',
                    'https://github.com/wubis/adaptive_rollout_grpo.git', str(root)],
                   check=True, timeout=120)
subprocess.run(['git', 'fetch', '--quiet', 'origin', 'research/dev016-learning-baseline'],
               cwd=root, check=True, timeout=90)
subprocess.run(['git', 'checkout', '--quiet', DEV016_COMMIT], cwd=root, check=True)
if subprocess.check_output(['git','rev-parse','HEAD'], cwd=root, text=True).strip() != DEV016_COMMIT:
    raise ValueError('Source mismatch')
output = root/'artifacts/dev016'
output.mkdir(parents=True, exist_ok=True)
if DEV016_STAGE in ('algebra','product'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-study.txt'],
                   cwd=root, check=True, timeout=300)
    from huggingface_hub import snapshot_download
    spec = json.loads((root/'research/dev016_protocol.json').read_text())
    snapshot_download(spec['model'], revision=spec['revision'],
                      allow_patterns=['*.json', 'model.safetensors', 'merges.txt', 'vocab.json'])
if DEV016_STAGE == 'product':
    args = ['research.dev016_control', str(output/'control'), '--product']
elif DEV016_STAGE == 'algebra':
    source = output/'algebra.parquet'
    urlretrieve('https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/'
                '33229490b016455e76e3bdf1a14249ce207bf8b6/algebra/train-00000-of-00001.parquet', source)
    args = ['research.dev016_algebra', str(source), str(output/'algebra')]
elif DEV016_STAGE == 'reference':
    args = ['research.dev016_reference', 'measure', str(output/'adapters.zip'),
            str(output/'algebra.parquet'), str(output/'reference')]
elif DEV016_STAGE == 'control':
    args = ['research.dev016_control', str(output/'control')]
else:
    raise ValueError('Unknown stage')
env = dict(os.environ, DEV016_DEADLINE=str(DEV016_DEADLINE), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0')
with (output/(DEV016_STAGE+'.log')).open('x') as log:
    job = subprocess.Popen(['timeout', '3200', sys.executable, '-B', '-u', '-m', *args],
                           cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                           start_new_session=True)
print('Launched', DEV016_STAGE, job.pid, flush=True)
