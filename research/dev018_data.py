"""Deterministic fresh populations after every assigned DEV-017 operand pair."""
import hashlib
import json
from pathlib import Path
from random import Random

from research.dev017_data import populations as previous_populations, question_id


def populations(seed=1801802):
    previous = previous_populations()
    excluded = {tuple(pair) for pair in previous["exclusions"]}
    for role in ("train", "evaluation", "preflight"):
        excluded.update(tuple(sorted(row)) for row in previous[role])
    if len(excluded) != 2130:
        raise ValueError("Historical exclusion population changed")
    pool = [(a, b) for a in range(10, 100) for b in range(a + 1, 100)
            if (a, b) not in excluded]
    rng = Random(seed)
    rng.shuffle(pool)
    data = {}
    for role, count in (("train", 384), ("evaluation", 96), ("preflight", 16)):
        pairs = [pool.pop() for _ in range(count)]
        data[role] = [list(pair if rng.randrange(2) else pair[::-1]) for pair in pairs]
    return dict(version="dev018-product-manifest-v1", selection_seed=seed,
                exclusions=[list(pair) for pair in sorted(excluded)], **data)


def validate(data):
    if data != populations(data["selection_seed"]):
        raise ValueError("Fresh population differs from frozen deterministic selection")
    seen = {tuple(pair) for pair in data["exclusions"]}
    for role in ("train", "evaluation", "preflight"):
        for row in data[role]:
            pair = tuple(sorted(row))
            if pair in seen:
                raise ValueError("Overlapping or previously assigned operand pair")
            seen.add(pair)
    return data


if __name__ == "__main__":
    path = Path("research/dev018_manifest.json")
    data = validate(populations())
    raw = (json.dumps(data, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError("Refusing to replace an existing manifest")
    path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(), "excluded", len(data["exclusions"]))
