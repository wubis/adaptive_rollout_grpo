"""Verify downloaded DEV-015 checkpoint archives and persist reusable private reports."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learning_controls import save,sha
from research.run_dev015 import read
from research.verify_dev015 import verify
from research.run_dev013 import TOKENIZER_SHA


def reconcile(downloads, data_file, tokenizer_file, source, output):
    from tokenizers import Tokenizer
    if sha(tokenizer_file)!=TOKENIZER_SHA: raise ValueError('Unexpected tokenizer')
    tokenizer=Tokenizer.from_file(str(tokenizer_file)); data=read(data_file)
    output.mkdir(parents=True,exist_ok=True)
    for archive in sorted(downloads.glob('*.zip')):
        target=archive.stem.split('-')[-1]
        if not target.isdigit():continue
        dest=output/(archive.stem+'.json')
        if dest.exists():
            if read(dest)['archive_sha256']!=sha(archive):raise ValueError('Verified archive changed')
            continue
        summary,_=verify(archive,data,tokenizer,source,int(target))
        save(dest,summary)
        print('Verified',archive.stem,summary['verified_responses'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('downloads','data','tokenizer','output'):p.add_argument(arg,type=Path)
    p.add_argument('--source',required=True)
    a=p.parse_args();reconcile(a.downloads,a.data,a.tokenizer,a.source,a.output)
