"""Package tracked source into a standalone Colab development notebook; no secrets."""
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, text):
    result = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build(destination):
    if destination.exists():
        raise FileExistsError('Choose a new notebook output path')
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    tracked = [name for name in tracked if name and not name.endswith('.ipynb') and (ROOT / name).is_file()]
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip()
    files = {name: (ROOT / name).read_bytes() for name in tracked}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    encoded = base64.b64encode(buf.getvalue()).decode()
    provenance = dict(commit=revision, sources={name: hashlib.sha256(b).hexdigest() for name, b in files.items()},
                      note='Snapshot of current tracked working-tree files, including uncommitted edits; individual hashes identify the executed source. Development only; no reserved held-out collection.')
    setup = f'''import base64, io, json, os, pathlib, subprocess, sys, zipfile
ROOT = pathlib.Path('/content/adaptive_rollout_grpo')
ROOT.mkdir(exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))).extractall(ROOT)
os.chdir(ROOT)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-colab.txt'], check=True)
import torch
assert torch.cuda.is_available(), 'Select a GPU runtime before continuing.'
print('GPU:', torch.cuda.get_device_name(0))
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True)
PROVENANCE = {provenance!r}
print('PREFLIGHT_OK')
'''
    collect = '''import datetime, hashlib, json, pathlib, subprocess, sys, zipfile
RUN = ROOT / 'artifacts' / ('replay.colab-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
RUN.mkdir(parents=True, exist_ok=False)
(RUN / 'source-provenance.json').write_text(json.dumps(PROVENANCE, indent=2))
subprocess.run([sys.executable, '-B', 'collect_replay.py', '--plan', 'calibration_study.json', '--split', 'calibration', '--prepare', '--output-dir', str(RUN)], check=True)
print('Run:', RUN, flush=True)
print('Maximum: 960 completions / 368,640 generated tokens / 4,200 collection seconds.', flush=True)
command = [sys.executable, '-u', '-B', 'collect_replay.py', '--plan', str(RUN / 'config.json'), '--split', 'calibration', '--output-dir', str(RUN)]
try:
    with (RUN / 'console.txt').open('w', buffering=1) as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        import threading
        watchdog = threading.Timer(4200, process.kill)
        watchdog.start()
        try:
            for line in process.stdout:
                log.write(line)
                print(line, end='', flush=True)
            code = process.wait()
            if code:
                raise RuntimeError('Collector exited with status ' + str(code))
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()
    metrics = json.loads((RUN / 'collection.json').read_text())
    assert metrics['status'] == 'passed' and metrics['completions'] == 960, metrics
    print('COLLECTION_OK', metrics['generated_tokens'], 'tokens', flush=True)
finally:
    backup = RUN.with_name(RUN.name + '.zip')
    with zipfile.ZipFile(backup, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in RUN.rglob('*'):
            if path.is_file():
                archive.write(path, str(path.relative_to(RUN.parent)))
    print('Backup:', backup, flush=True)
'''
    evaluate = '''subprocess.run([sys.executable, '-B', 'analyze_replay_strategies.py', '--rollouts', str(RUN / 'rollouts.jsonl'), '--output-dir', str(RUN / 'strategy-analysis')], check=True)
from IPython.display import display, Markdown
print('Exploratory calibration development only; verifier audit and fresh confirmation remain outstanding.')
display(Markdown((RUN / 'strategy-analysis' / 'summary.md').read_text()))
with zipfile.ZipFile(backup, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in RUN.rglob('*'):
        if path.is_file():
            archive.write(path, str(path.relative_to(RUN.parent)))
print('RESULTS_READY:', backup)
'''
    download = '''from google.colab import files
files.download(str(backup))
'''
    notebook = dict(nbformat=4, nbformat_minor=5, metadata={
        'colab': {'name': 'GRPO_calibration_and_strategy_comparison.ipynb', 'provenance': []},
        'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}, cells=[
        cell('markdown', '# GRPO calibration and strategy comparison\n\nDevelopment experiment. Select an A100 GPU if available. Same pinned policy, 60 calibration prompts and 384-token cap as the repository. No reserved held-out data are collected. The existing scorer has known audit failures; raw reward yield is not a learning claim.\n'),
        cell('code', setup), cell('code', collect), cell('code', evaluate), cell('code', download)])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as f:
        json.dump(notebook, f)
    print(destination, destination.stat().st_size, 'bytes')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    build(parser.parse_args().destination)
