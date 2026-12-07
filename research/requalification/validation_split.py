"""Freeze an unfiltered GSM8K validation cohort from the original training split."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

from research.final_project.train import split


def build(gsm, archives, frozen):
    train, legacy = split(gsm)
    exclude = {k for k, _, _ in legacy}
    files = [
        archives / name
        for name in (
            "field-low/boundary-4/run/responses.jsonl",
            "field-high/boundary-4/run/responses.jsonl",
            "field-vigor/complete/run/responses.jsonl",
            "field-ca/complete/run/responses.jsonl",
            "q815/evidence/run/responses.jsonl",
            "smoke-prefix.jsonl",
            "smoke2-prefix.jsonl",
        )
    ]
    for path in files:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            exclude.add(r["prompt"])
    for condition in ("base", "instruct"):
        with gzip.open(frozen / f"{condition}.jsonl.gz", "rt") as stream:
            exclude.update(json.loads(s)["key"] for s in stream)
    counts = {
        " ".join(r["question"].split()): r["answer"].count("<<")
        for r in map(json.loads, gsm.read_text().splitlines())
    }
    hard = [r for r in train if counts[r[1]] >= 6]
    random.Random(951).shuffle(hard)
    exclude.update(k for k, _, _ in hard[:8])
    ordered = sorted(
        (k for k, _, _ in train if k not in exclude),
        key=lambda k: hashlib.sha256(("qualification-959/" + k).encode()).digest(),
    )
    return dict(seed=959, excluded=sorted(exclude), validation=ordered[:64])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cohort = build(args.archives / "train.jsonl", args.archives, Path(__file__).parent)
    args.output.write_text(json.dumps(cohort, indent=2) + "\n")
