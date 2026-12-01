"""Prepare a fresh, non-executable DEV-008 warm-up config and ID/hash manifest."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from verifier import boxed_answer, parse_answer


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(rows, excluded, settings, parse_gold=parse_answer):
    normalized=lambda text:' '.join(text.casefold().split())
    seen={normalized(rows[int(pid.rsplit('-',1)[1])]['problem']) for pid in excluded}
    strata={str(n):[] for n in (3,4,5)}
    for i,row in enumerate(rows):
        pid=f'math-algebra-train-{i}'
        level=row['level'].replace('Level ','')
        text=normalized(row['problem'])
        if pid in excluded or level not in strata or text in seen:
            continue
        gold=boxed_answer(row['solution'])
        if not gold or not parse_gold(gold):
            continue
        seen.add(text)
        strata[level].append(dict(prompt_id=pid,problem=row['problem'],gold_answer=gold,level=row['level']))
    rng=Random(settings['split_seed'])
    train,validation=[],[]
    for level in ('3','4','5'):
        n_val=settings['evaluation_level_counts'][level]
        n_train=settings['training_level_counts'][level]
        sampled=rng.sample(strata[level],n_val+n_train)
        validation.extend(sampled[:n_val]); train.extend(sampled[n_val:])
    rng.shuffle(train); rng.shuffle(validation)
    return train,validation


def prepare(source, output, manifest):
    from research.audit_learning_scores import artifact, write_new
    import pyarrow.parquet as parquet
    output=artifact(output)
    if output.exists() or manifest.exists():
        raise FileExistsError('Choose new config and manifest paths')
    protocol_path=ROOT/'research/dev008_readiness.json'
    protocol=json.loads(protocol_path.read_text())
    previous=json.loads((ROOT/'replay_feasibility.json').read_text())
    if digest(source)!=previous['dataset_sha256']:
        raise ValueError('Dataset bytes differ from the pinned source')
    excluded=set()
    for name in ('pilot_math.json','replay_feasibility.json','calibration_study.json'):
        plan=json.loads((ROOT/name).read_text())
        for field in ('training','validation','calibration','held_out'):
            excluded.update(r['prompt_id'] for r in plan.get(field,[]))
        for field in ('prior_validation_ids','excluded_ids'):
            excluded.update(plan.get(field,[]))
    excluded.update(json.loads(line)['prompt_id'] for line in (ROOT/'validation_smoke.jsonl').read_text().splitlines())
    excluded.update(r['prompt_id'] for r in json.loads((ROOT/'research/dev004_suffix_manifest.json').read_text())['prompts'])
    for name in ('dev007_learning_manifest.json','dev007_learning_manifest_v2.json'):
        for values in json.loads((ROOT/'research'/name).read_text())['splits'].values():
            excluded.update(r['prompt_id'] for r in values)
    train,validation=select(parquet.read_table(source).to_pylist(),excluded,protocol['warmup'])
    if len(train)!=40 or len(validation)!=64:
        raise ValueError('Warm-up split support differs from the protocol')
    config=dict(experiment='DEV-008',version='dev008-warmup-design-v1',execution_ready=False,
        protocol_sha256=digest(protocol_path),dataset_sha256=digest(source),warmup=protocol['warmup'],
        training=train,validation=validation,excluded_ids=sorted(excluded),
        note='Preparation only; no compatible warm-up runner is implemented or authorized by this config.')
    config_bytes=(json.dumps(config,indent=2)+'\n').encode()
    record=dict(experiment='DEV-008',version=config['version'],execution_ready=False,
        protocol_sha256=config['protocol_sha256'],dataset_sha256=config['dataset_sha256'],
        config_sha256=hashlib.sha256(config_bytes).hexdigest(),excluded_questions=len(excluded),
        exclusions_sha256=hashlib.sha256(json.dumps(sorted(excluded)).encode()).hexdigest(),
        splits={name:[dict(prompt_id=r['prompt_id'],level=r['level'],
            problem_sha256=hashlib.sha256(r['problem'].encode()).hexdigest(),
            gold_sha256=hashlib.sha256(r['gold_answer'].encode()).hexdigest()) for r in values]
            for name,values in (('training',train),('validation',validation))})
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as f:f.write(config_bytes)
    write_new(manifest,record)
    return dict(training=len(train),validation=len(validation),excluded=len(excluded),
                config_sha256=record['config_sha256'],execution_ready=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(prepare(a.source,a.output,a.manifest)))
