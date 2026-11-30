"""Build the bounded DEV-004 notebook from an explicit, hash-checked source list.

New method modules are included even before Git staging. Generated notebooks and
responses belong under ignored artifacts/, never in the shared source tree.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    'suffix_recovery.py', 'fixed8.py', 'smoke_fixed8.py', 'verifier.py',
    'verifier_v2.py', 'pilot_math.json', 'replay_feasibility.json',
    'calibration_study.json', 'validation_smoke.jsonl', 'requirements-colab.txt',
    'research/dev004_suffix_recovery.json', 'research/audit_suffix_scoring.py',
    'research/dev004_suffix_manifest.json',
    'tests/test_suffix_recovery.py', 'tests/test_suffix_scoring_audit.py',
)


def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build(destination):
    if destination.exists():
        raise FileExistsError('Choose a fresh notebook destination')
    files = {name: (ROOT/name).read_bytes() for name in SOURCES}
    protocol = json.loads(files['research/dev004_suffix_recovery.json'])
    if (protocol['experiment'] != 'DEV-004' or protocol['max_generated_tokens'] != 163840
            or protocol['collection_wall_seconds'] != 3600):
        raise ValueError('Unexpected DEV-004 protocol')
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = base64.b64encode(data.getvalue()).decode()
    provenance = dict(source_head=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        sources={name:hashlib.sha256(content).hexdigest() for name, content in files.items()},
        archive_sha256=hashlib.sha256(data.getvalue()).hexdigest(),
        note='Explicit current source snapshot, including unstaged/untracked modules; hashes identify executed bytes independently of HEAD.')
    setup = f'''import base64, hashlib, io, json, os, pathlib, subprocess, sys, zipfile
PROVENANCE = {provenance!r}
payload = base64.b64decode({payload!r})
assert hashlib.sha256(payload).hexdigest() == PROVENANCE['archive_sha256']
SOURCE = pathlib.Path('/content/adaptive_rollout_grpo_dev004')
SOURCE.mkdir(exist_ok=False)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    assert set(archive.namelist()) == set(PROVENANCE['sources'])
    for name in archive.namelist():
        content = archive.read(name)
        assert hashlib.sha256(content).hexdigest() == PROVENANCE['sources'][name], name
        path = SOURCE/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
os.chdir(SOURCE)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-colab.txt', 'pyarrow'], check=True)
import torch
from importlib.metadata import version
assert torch.cuda.is_available(), 'A CUDA runtime is required; no generation has started.'
print('GPU:', torch.cuda.get_device_name(0), 'CUDA:', torch.version.cuda)
print('Packages:', {{name:version(name) for name in ['torch','transformers','math-verify','pyarrow']}})
for pattern in ['test_suffix_recovery.py','test_suffix_scoring_audit.py']:
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern], check=True)
print('DEV004_PREFLIGHT_OK')
'''
    prepare = '''import datetime, urllib.request
RUN = SOURCE/'artifacts'/('suffix-dev004-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
INPUT = SOURCE/'artifacts'/'inputs'/'algebra-train.parquet'
INPUT.parent.mkdir(parents=True, exist_ok=True)
frozen = json.loads((SOURCE/'research/dev004_suffix_recovery.json').read_text())
url = 'https://huggingface.co/datasets/' + frozen['dataset'] + '/resolve/' + frozen['dataset_revision'] + '/' + frozen['dataset_file']
if INPUT.exists():
    assert hashlib.sha256(INPUT.read_bytes()).hexdigest() == frozen['dataset_sha256']
else:
    with urllib.request.urlopen(url, timeout=120) as response:
        raw = response.read()
    assert hashlib.sha256(raw).hexdigest() == frozen['dataset_sha256']
    with INPUT.open('xb') as file:
        file.write(raw)
subprocess.run([sys.executable, '-B', 'suffix_recovery.py', 'prepare', '--source', str(INPUT), '--output-dir', str(RUN)], cwd=SOURCE, check=True)
plan = json.loads((RUN/'config.json').read_text())
manifest = json.loads((SOURCE/'research/dev004_suffix_manifest.json').read_text())
assert hashlib.sha256((SOURCE/'research/dev004_suffix_recovery.json').read_bytes()).hexdigest() == manifest['protocol_sha256']
assert hashlib.sha256((RUN/'config.json').read_bytes()).hexdigest() == manifest['config_sha256'], 'Prepared config differs from the pre-generation manifest'
assert [{'prompt_id':p['prompt_id'], 'level':p['level']} for p in plan['prompts']] == manifest['prompts']
for key in ['version','dataset_revision','dataset_sha256','model_revision','short_cap','long_cap',
            'split_seed','rollout_seed','max_generated_tokens','collection_wall_seconds',
            'additional_token_ceiling','spend_comparability_gap','min_eligible_all_fail_questions',
            'min_spend_comparable_all_fail_questions','min_extra_recovery_groups',
            'min_relative_recovery_yield_gain','max_all_eligible_yield_loss','advancement_requires_scorer_audit']:
    assert plan[key] == frozen[key], key
(RUN/'source-provenance.json').write_text(json.dumps(PROVENANCE, indent=2)+'\\n')
print('RUN:', RUN)
print('FROZEN_CONFIG_SHA256:', hashlib.sha256((RUN/'config.json').read_bytes()).hexdigest())
print('Questions:', len(plan['prompts']), 'Token ceiling:', plan['max_generated_tokens'], 'Wall seconds:', plan['collection_wall_seconds'])
'''
    collect = '''# The collector supervises and kills its child at 3600 seconds, including model loading.
for name, expected in PROVENANCE['sources'].items():
    assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == expected, name
subprocess.run([sys.executable, '-u', '-B', 'suffix_recovery.py', 'collect', '--output-dir', str(RUN)], cwd=SOURCE, check=True)
print('DEV004_COLLECTION_COMPLETE')
'''
    analyze = '''subprocess.run([sys.executable, '-B', 'suffix_recovery.py', 'analyze', '--output-dir', str(RUN)], cwd=SOURCE, check=True)
subprocess.run([sys.executable, '-B', 'research/audit_suffix_scoring.py', '--run-dir', str(RUN),
                '--output-dir', str(RUN/'scorer-audit'), '--seed', '907', '--per-stratum', '2', '--random-pairs', '12'], cwd=SOURCE, check=True)
result = json.loads((RUN/'analysis.json').read_text())
print('RECORDED_LABEL_DECISION:', result['gate']['decision'])
print('Scorer judgments remain pending; no training advancement is authorized by packet export.')
'''
    preserve = '''# This cell also works after a failed collection. Preserve raw records before releasing the runtime.
final_archive = RUN.with_name(RUN.name + '.final.zip')
with zipfile.ZipFile(final_archive, 'x', zipfile.ZIP_DEFLATED) as archive:
    for path in RUN.rglob('*'):
        if path.is_file():
            archive.write(path, str(path.relative_to(RUN.parent)))
print('ARCHIVE_SHA256:', hashlib.sha256(final_archive.read_bytes()).hexdigest())
print('ARCHIVE:', final_archive, 'bytes:', final_archive.stat().st_size)
if not os.environ.get('COLAB_CONTROL_NO_BROWSER_DOWNLOAD'):
    from google.colab import files
    files.download(str(final_archive))
'''
    notebook = dict(nbformat=4, nbformat_minor=5, metadata={
        'colab':{'name':'DEV004_suffix_recovery.ipynb','provenance':[]},
        'accelerator':'GPU','kernelspec':{'name':'python3','display_name':'Python 3'}}, cells=[
        cell('markdown', '# DEV-004: fresh paired suffix recovery\n\n'
             'Run this new notebook only. Check live GPU availability and account credits first. '
             'Twenty fresh development questions, at most 163,840 generated tokens and 3,600 collection seconds. '
             'No training or reserved final evaluation. The scorer has known failures; any positive numeric gate remains pending review. '
             'Download and verify the final archive before disconnecting the runtime.\n'),
        cell('code',setup),cell('code',prepare),cell('code',collect),cell('code',analyze),cell('code',preserve)])
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x') as file:
        json.dump(notebook,file)
    return provenance


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    result=build(args.destination)
    print(args.destination, 'sources:',len(result['sources']), 'archive_sha256:',result['archive_sha256'])
