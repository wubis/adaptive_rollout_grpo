"""Nominal objective mass and loss sensitivities at unit importance ratios."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from fixed8 import group_advantages


def analyze(path):
    groups = defaultdict(list)
    for s in path.read_text().splitlines():
        r = json.loads(s)
        if r["training"] and r["step"] == 1:
            groups[r["slot"]].append(r)
    n = sum(map(len, groups.values()))
    tokens = sum(len(r["ids"]) for g in groups.values() for r in g)
    result = {}
    for mode in ("equal_prompt", "equal_response", "equal_token"):
        slots = {}
        for i, g in sorted(groups.items()):
            mass = sensitivity = 0.0
            advantages = group_advantages([r["reward"] for r in g], group_size=len(g))
            for r, a in zip(g, advantages, strict=True):
                length = len(r["ids"])
                weight = {
                    "equal_prompt": 1 / (len(groups) * len(g)),
                    "equal_response": 1 / n,
                    "equal_token": length / tokens,
                }[mode]
                mass += weight
                sensitivity += weight * abs(a)
            slots[i] = dict(n=len(g), mass=mass, abs_logp_sensitivity=sensitivity)
        result[mode] = slots
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    dirs = {
        "fixed8": "field-low/boundary-1",
        "vigor": "field-vigor/complete",
        "ca_vigor": "field-ca/complete",
    }
    result = {k: analyze(a.root / d / "run/responses.jsonl") for k, d in dirs.items()}
    a.output.write_text(json.dumps(result, indent=2) + "\n")
