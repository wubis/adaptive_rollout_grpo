"""Build a code-only cell/notebook for a runtime that already has the raw cache.

No response metadata, audit judgments, raw answers or credentials are embedded.
This appends to the existing experiment; it never collects missing data.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SOURCES=('replay_feasibility.py','replay_strategies.py','analyze_replay_strategies.py',
    'batch_allocation_replay.py','methods/__init__.py',
    'methods/batch_uncertainty.py','tests/test_batch_allocation.py','calibration_study.json',
    'replay_feasibility.json','pilot_math.json','validation_smoke.jsonl')


def signature(report):
    behavior={k:report[k] for k in ('config','comparisons','summary')}
    behavior['actions']=[dict(fold=f['fold'],seed=t['seed'],
        runs={arm:r['actions'] for arm,r in t['runs'].items()})
        for f in report['folds'] for t in f['trials']]
    return hashlib.sha256(json.dumps(behavior,sort_keys=True).encode()).hexdigest()


def build(report_path,destination,cell_path=None,*,rollouts,runtime_root='/content/adaptive_rollout_grpo'):
    report=json.loads(report_path.read_text())
    digest=report.get('provenance',{}).get('original_raw_cache_sha256') or report.get('input_sha256')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Report must identify the original raw cache SHA-256')
    if destination.exists() or cell_path is not None and cell_path.exists():
        raise FileExistsError('Choose new notebook and cell output paths')
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
        for name in SOURCES:
            info=zipfile.ZipInfo(name,date_time=(2026,11,19,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,(ROOT/name).read_bytes())
    payload=base64.b64encode(buffer.getvalue()).decode()
    code=f'''# CODE ONLY. Reuses a raw cache already present in the existing runtime.
# No model generation, training, cache upload or audit-data upload.
import base64, datetime, hashlib, io, json, pathlib, subprocess, sys, zipfile
BATCH_SOURCE = base64.b64decode({payload!r})
assert hashlib.sha256(BATCH_SOURCE).hexdigest() == {hashlib.sha256(buffer.getvalue()).hexdigest()!r}
BATCH_WORKSPACE = pathlib.Path({str(runtime_root)!r})
BATCH_RAW = pathlib.Path({str(rollouts)!r})
if not BATCH_RAW.is_absolute():
    BATCH_RAW = BATCH_WORKSPACE / BATCH_RAW
assert BATCH_RAW.exists(), 'Original cache is missing. Do not rerun collection automatically.'
assert hashlib.sha256(BATCH_RAW.read_bytes()).hexdigest() == {digest!r}
# Run the source snapshot separately from any existing checkout or notebook.
BATCH_ROOT = BATCH_WORKSPACE / 'artifacts' / ('batch-replay-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
BATCH_ROOT.mkdir(parents=True, exist_ok=False)
zipfile.ZipFile(io.BytesIO(BATCH_SOURCE)).extractall(BATCH_ROOT)
subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_batch_allocation.py', '-v'], cwd=BATCH_ROOT, check=True)
BATCH_OUTPUT = BATCH_ROOT / 'results'
subprocess.run([sys.executable, '-B', 'batch_allocation_replay.py', '--rollouts', str(BATCH_RAW), '--output-dir', str(BATCH_OUTPUT)], cwd=BATCH_ROOT, check=True)
report = json.loads((BATCH_OUTPUT/'report.json').read_text())
behavior = {{k:report[k] for k in ('config','comparisons','summary')}}
behavior['actions'] = [dict(fold=f['fold'],seed=t['seed'],runs={{arm:r['actions'] for arm,r in t['runs'].items()}}) for f in report['folds'] for t in f['trials']]
observed_signature = hashlib.sha256(json.dumps(behavior,sort_keys=True).encode()).hexdigest()
assert observed_signature == {signature(report)!r}, observed_signature
try:
    from IPython.display import display, Markdown
    display(Markdown((BATCH_OUTPUT/'summary.md').read_text()))
except ImportError:
    print((BATCH_OUTPUT/'summary.md').read_text())
print('BATCH_REPRODUCTION_OK:', len(report['comparisons']), 'replay arms; primary action traces match the reference report.')
print('Signature:', observed_signature)
print('Results:', BATCH_OUTPUT)
print('Frozen-policy prediction diagnostics only; no new generation or GRPO training.')
'''
    def cell(kind,text):
        result=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code': result.update(execution_count=None,outputs=[])
        return result
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(
        colab=dict(name='GRPO_batch_uncertainty_existing_runtime.ipynb',provenance=[]),
        kernelspec=dict(name='python3',display_name='Python 3')),
        cells=[cell('markdown','# Batch uncertainty: code-only reproduction\n\nRun this cell in a runtime containing the cache path specified when building the notebook. The bundled source runs in a separate directory and verifies the input hash and reference action traces. No cache data or audit labels are embedded, and missing data are never generated automatically.\n'),cell('code',code)])
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x') as f: json.dump(notebook,f)
    if cell_path:
        cell_path.parent.mkdir(parents=True,exist_ok=True)
        with cell_path.open('x') as f: f.write(code)
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cell-output',type=Path)
    p.add_argument('--rollouts',type=Path,required=True,help='Existing cache path in the target runtime; relative paths use --runtime-root')
    p.add_argument('--runtime-root',type=Path,default=Path('/content/adaptive_rollout_grpo'))
    a=p.parse_args(); build(a.report,a.output,a.cell_output,rollouts=a.rollouts,runtime_root=a.runtime_root)
