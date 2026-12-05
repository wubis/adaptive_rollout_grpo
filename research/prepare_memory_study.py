"""Reproduce the frozen DEV-011 inputs from the public plans and pinned dataset."""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.prepare_learning_signal import prepare as prepare_previous,select
from research.audit_learning_scores import artifact


def prepare(source,output):
    import pyarrow.parquet as parquet
    output=artifact(output)
    if output.exists():raise FileExistsError('Choose a fresh reproduced-config path')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
        previous=Path(directory)/'previous.json'
        prepare_previous(Path(source),previous,Path(directory)/'previous-manifest.json')
        base=json.loads(previous.read_text())
    excluded=set(base['excluded_ids'])|{r['prompt_id'] for s in ('training','validation') for r in base[s]}
    settings=deepcopy(base['warmup'])
    settings.update(split_seed=5789,generation_microbatch=8,evaluation_batch_size=4,
                    checkpoint_steps=list(range(21)),export_snapshots=True)
    train,validation=select(parquet.read_table(source).to_pylist(),excluded,settings)
    config=dict(experiment='DEV-011',version='checkpointed-fresh-fixed8-v1',dataset_sha256=base['dataset_sha256'],
        warmup=settings,training=train,validation=validation,excluded_ids=sorted(excluded))
    raw=(json.dumps(config,indent=2)+'\n').encode()
    expected=json.loads((ROOT/'research/dev011_manifest.json').read_text())['config_sha256']
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Reproduced selection differs from the frozen study')
    with output.open('xb') as file:file.write(raw)
    return dict(config_sha256=expected,training=len(train),validation=len(validation),excluded=len(excluded))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.source,a.output),indent=2))
