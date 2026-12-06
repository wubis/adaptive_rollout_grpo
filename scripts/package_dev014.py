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


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();print(build(args.output))
