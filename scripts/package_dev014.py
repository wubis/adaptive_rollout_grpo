"""Seal the CUDA screen's source plus the private calibration cache for Colab."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ('calibration_study.json','fixed8.py','smoke_fixed8.py','verifier.py','verifier_v2.py',
         'training_checkpoint.py','memory_checkpointing.py','learning_controls.py','validation_smoke.jsonl',
         'methods/gradient_disagreement.py','research/dev013_inputs.py','research/dev013_protocol.json',
         'research/dev014_protocol.json','research/dev014_design.md','research/run_dev014.py',
         'tests/test_gradient_disagreement.py')


def build(cache, destination):
    spec=json.loads((ROOT/'research/dev014_protocol.json').read_text())
    if hashlib.sha256(cache.read_bytes()).hexdigest()!=spec['cache_sha256']:
        raise ValueError('Calibration cache identity differs')
    if not destination.resolve().is_relative_to((ROOT/'artifacts').resolve()):
        raise ValueError('Package contains private response text and must stay in artifacts')
    manifest={}
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as z:
        for name,path in [(n,ROOT/n) for n in FILES]+[('cache.jsonl',cache)]:
            data=path.read_bytes();manifest[name]=hashlib.sha256(data).hexdigest();z.writestr(name,data)
        z.writestr('source-manifest.json',json.dumps(manifest,sort_keys=True))
    return hashlib.sha256(destination.read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    print(build(args.cache,args.output))
