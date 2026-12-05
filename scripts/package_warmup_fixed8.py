"""Package the explicit DEV-008 source list, including newly added modules."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from warmup_fixed8 import SOURCES as RUNTIME_SOURCES, output_path, read, sha

SOURCES=tuple(dict.fromkeys(RUNTIME_SOURCES+(
    'research/audit_learning_scores.py','research/prepare_learning_signal.py','tests/test_learning_score_audit.py',
    'scripts/package_warmup_fixed8.py','tests/test_warmup_packaging.py',
    'requirements-colab.txt','requirements-warmup.txt')))


def build(destination, plan=None):
    destination=output_path(destination)
    data={name:(ROOT/name).read_bytes() for name in SOURCES}
    if plan is not None:
        plan=Path(plan)
        settings=read(plan/'execution-plan.json')
        if (set(settings['source_sha256'])!=set(RUNTIME_SOURCES)
                or any(sha(ROOT/name)!=expected for name,expected in settings['source_sha256'].items())
                or sha(plan/'design-config.json')!=settings['config_sha256']):
            raise ValueError('Execution plan differs from the packaged source/config')
        # These two private run inputs travel only in the ignored execution bundle.
        for name in ('execution-plan.json','design-config.json'):
            data['plan/'+name]=(plan/name).read_bytes()
    manifest={name:hashlib.sha256(content).hexdigest() for name,content in data.items()}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as archive:
        for name,content in data.items():archive.writestr(name,content)
        archive.writestr('source-manifest.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(destination) as archive:
        if set(archive.namelist())!=set(manifest)|{'source-manifest.json'}:
            raise ValueError('Unexpected execution bundle member')
        if any(hashlib.sha256(archive.read(name)).hexdigest()!=expected for name,expected in manifest.items()):
            raise ValueError('Execution bundle verification failed')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--plan',type=Path)
    a=p.parse_args()
    print(json.dumps(build(a.destination,a.plan),indent=2))
