"""Build DEV-015 splits from the pinned public Algebra training parquet and prior IDs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
import re
import subprocess

from learning_controls import ROOT, sha, save
from verifier import boxed_answer, parse_answer

ANCESTOR = '5d85396fa4ade956d06ef6db44c0bd11837546fd'
DATA_SHA = '73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f'


def prior_ids():
    """Use identifiers only, without loading reserved answers or evaluator outputs."""
    files = subprocess.check_output(['git','ls-tree','-r','--name-only',ANCESTOR],cwd=ROOT,text=True).splitlines()
    files = [p for p in files if Path(p).suffix in {'.json','.jsonl','.md','.py','.ipynb','.sh'}]
    stream = subprocess.check_output(['git','grep','-hE',r'math-algebra-train-[0-9]+',ANCESTOR,'--',*files],cwd=ROOT)
    return {int(i) for i in re.findall(rb'math-algebra-train-(\d+)',stream)} | {0,3,5,7,960}


def prepare(source, train_counts, eval_counts, seed):
    import pyarrow.parquet as pq
    if sha(source) != DATA_SHA:
        raise ValueError("Public Algebra training data identity differs")
    excluded = prior_ids()
    questions = pq.read_table(source, columns=['problem','level'])
    # Hash-only duplicate screen over the public question column. Excluded solutions
    # are never selected, parsed, scored or presented as research inputs.
    hashes = [hashlib.sha256(' '.join(p.casefold().split()).encode()).hexdigest()
              for p in questions['problem'].to_pylist()]
    counts = Counter(hashes)
    allowed = [i for i, h in enumerate(hashes) if i not in excluded and counts[h] == 1]
    rows = pq.read_table(source,columns=['problem','level','solution']).take(allowed).to_pylist()
    strata = defaultdict(list)
    for i,row in zip(allowed,rows,strict=True):
        level = row['level'].removeprefix('Level ')
        if level not in train_counts: continue
        gold = boxed_answer(row['solution'])
        if gold and parse_answer(gold):
            strata[level].append(dict(prompt_id=f'math-algebra-train-{i}',problem=row['problem'],
                                      gold_answer=gold,level=level,normalized_sha256=hashes[i]))
    train, evaluation = [], []
    rng = Random(seed)
    for level in sorted(train_counts):
        n = eval_counts[level]
        sample = rng.sample(strata[level], n + train_counts[level])
        evaluation.extend(sample[:n])
        train.extend(sample[n:])
    rng.shuffle(evaluation); rng.shuffle(train)
    ids = lambda rows: [dict(prompt_id=r['prompt_id'], problem_sha256=r['normalized_sha256'],
                             gold_sha256=hashlib.sha256(r['gold_answer'].encode()).hexdigest(),level=r['level']) for r in rows]
    manifest = dict(ancestor=ANCESTOR, dataset_sha256=DATA_SHA, exclusion_count=len(excluded),
                    exclusion_sha256=hashlib.sha256(json.dumps(sorted(excluded)).encode()).hexdigest(),
                    train=ids(train), evaluation=ids(evaluation))
    return dict(train=train,evaluation=evaluation), manifest


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('protocol',type=Path)
    p.add_argument('output',type=Path);args=p.parse_args()
    spec=json.loads(args.protocol.read_text())
    data,manifest=prepare(args.source,spec['train_levels'],spec['evaluation_levels'],spec['split_seed'])
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'data.json',data);save(args.output/'manifest.json',manifest)
