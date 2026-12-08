"""Fresh arithmetic populations excluding all previously assigned operand pairs."""
import hashlib
import json
from pathlib import Path
from random import Random

from research.dev016_control import CFG
from research.dev016_products import product_populations
from research.dev016_task import DEMOS, splits


def populations(seed=1701702):
    excluded = set(DEMOS)
    for rows in splits(CFG).values():
        excluded.update(tuple(sorted(row)) for row in rows)
    for tasks in product_populations(CFG).values():
        for rows in tasks.values():
            excluded.update(tuple(sorted(row)) for row in rows)
    pool = [(a, b) for a in range(10, 100) for b in range(a + 1, 100) if (a, b) not in excluded]
    rng = Random(seed)
    rng.shuffle(pool)
    data = {}
    for role, count in (("train", 384), ("evaluation", 96), ("preflight", 16)):
        rows = [pool.pop() for _ in range(count)]
        data[role] = [list(pair if rng.randrange(2) else pair[::-1]) for pair in rows]
    return dict(version="dev017-product-manifest-v1", selection_seed=seed,
                exclusions=[list(p) for p in sorted(excluded)], **data)


def question_id(row):
    return f"product-tens:{row[0]}:{row[1]}"


def validate(data):
    expected = populations(data["selection_seed"])
    if data != expected:
        raise ValueError("Arithmetic population differs from frozen deterministic selection")
    seen = {tuple(p) for p in data["exclusions"]}
    for role, count in (("train", 384), ("evaluation", 96), ("preflight", 16)):
        if len(data[role]) != count:
            raise ValueError("Incomplete arithmetic population")
        for row in data[role]:
            pair = tuple(sorted(row))
            if pair in seen:
                raise ValueError("Previously assigned or overlapping operand pair")
            seen.add(pair)
    return data


if __name__ == "__main__":
    path = Path("research/dev017_manifest.json")
    data = populations()
    validate(data)
    raw = (json.dumps(data, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError("Refusing to replace an existing manifest")
    path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(), "excluded", len(data["exclusions"]))
