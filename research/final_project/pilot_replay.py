"""Paired two-round ablation on a fixed-eight policy's observed GSM8K responses."""

import argparse
import json
from pathlib import Path
from statistics import mean, pvariance

from methods.cost_aware_vigor import estimated_lengths


def replay(rows):
    out = []
    for step in sorted({r["step"] for r in rows if r["training"]}):
        groups = [
            [r for r in rows if r["training"] and r["step"] == step and r["slot"] == i]
            for i in range(8)
        ]
        if any(
            len(group) != 8 or any(r["round"] != 0 for r in group) for group in groups
        ):
            raise ValueError(
                "Expected complete fixed-eight batches in generation order"
            )
        probes = [g[:2] for g in groups]
        variance = [pvariance(r["reward"] for r in g) for g in probes]
        lengths = [[len(r["ids"]) for r in g] for g in probes]
        costs = estimated_lengths(lengths)
        plans = {}
        for name in ("vigor", "ca_vigor"):
            rank = [
                u / (c if name == "ca_vigor" else 1)
                for u, c in zip(variance, costs, strict=True)
            ]
            kept = sorted(range(8), key=lambda i: (-rank[i], i))[:4]
            extensions = [r for i in kept for r in groups[i][2:6]]
            charged = sum(map(sum, lengths)) + sum(len(r["ids"]) for r in extensions)
            plans[name] = dict(
                kept=kept,
                total_tokens=charged,
                rollouts=32,
                extension_tokens=sum(len(r["ids"]) for r in extensions),
                successes=sum(r["reward"] for r in extensions),
                predicted_mean=mean(costs[i] for i in kept),
                realized_mean=mean(len(r["ids"]) for r in extensions),
                realized_variance=mean(
                    pvariance(r["reward"] for r in groups[i][:6]) for i in kept
                ),
            )
        out.append(
            dict(
                step=step,
                mixed_probes=sum(u > 0 for u in variance),
                plans=plans,
                changed=len(
                    set(plans["vigor"]["kept"]) - set(plans["ca_vigor"]["kept"])
                ),
                token_difference=plans["ca_vigor"]["total_tokens"]
                - plans["vigor"]["total_tokens"],
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    rows = [json.loads(s) for s in p.parse_args().raw.read_text().splitlines()]
    print(json.dumps(replay(rows), indent=2))
