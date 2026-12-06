"""Package only original study code for use with the public baseline fetched on Colab."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ('methods/gradient_disagreement.py','research/dev014_protocol.json','research/dev014_design.md',
         'research/run_dev014.py','tests/test_gradient_disagreement.py')


def build(destination):
    manifest={}
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            data=(ROOT/name).read_bytes()
            manifest[name]=hashlib.sha256(data).hexdigest();z.writestr(name,data)
        z.writestr('source-manifest.json',json.dumps(manifest,sort_keys=True))
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def write_launcher(path, archive_hash):
    # The artifact contains only the listed study files. Get the already public
    # learner separately at the exact baseline used in the original execution.
    program = """import hashlib, json, os, pathlib, subprocess, sys, zipfile
root=pathlib.Path('/content/dev014')
archive=pathlib.Path('/content/dev014-public-code.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_HASH
root.mkdir(exist_ok=False)
subprocess.run(['git','clone','--quiet','https://github.com/wubis/adaptive_rollout_grpo.git',str(root)],check=True,timeout=120)
subprocess.run(['git','checkout','--quiet','c20a8bc7acce24ddd341d2528f680691cc6d634f'],cwd=root,check=True)
with zipfile.ZipFile(archive) as z:
 manifest=json.loads(z.read('source-manifest.json'))
 assert set(manifest)==set(STUDY_FILES) and set(z.namelist())==set(manifest)|{'source-manifest.json'}
 for name,expected in manifest.items():
  assert hashlib.sha256(z.read(name)).hexdigest()==expected
 z.extractall(root)
subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements-warmup.txt'],cwd=root,check=True,timeout=240)
subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_gradient_disagreement.py','-v'],cwd=root,check=True,timeout=90)
with (root/'console.txt').open('x') as log:
 job=subprocess.Popen([sys.executable,'-u','-B','-m','research.run_dev014','run'],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'USE_TF':'0'})
(root/'worker.pid').write_text(str(job.pid))
print('Sealed worker launched',flush=True)
"""
    with path.open('x') as stream:
        stream.write(program.replace('ARCHIVE_HASH',repr(archive_hash)).replace('STUDY_FILES',repr(FILES)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--launch-file',type=Path)
    args=p.parse_args();sha=build(args.output)
    if args.launch_file:
        write_launcher(args.launch_file,sha)
    print(sha)
