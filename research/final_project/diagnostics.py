"""Allocation ablation on identical observed prefixes; no imputed continuations."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, pvariance


def evaluate(rows):
    observed = []
    for step in sorted({r["step"] for r in rows if r["training"]}):
        train = [r for r in rows if r["training"] and r["step"] == step]
        for t in (0, 1, 2):
            active = sorted({r["slot"] for r in train if r["round"] == t})
            next_block = [r for r in train if r["round"] == t + 1]
            if not next_block:
                continue
            prior = [
                [r for r in train if r["slot"] == i and r["round"] <= t]
                for i in range(8)
            ]
            medians = [median(len(r["ids"]) for r in g) for g in prior]
            center = median(medians)
            cost = {
                i: (len(prior[i]) * medians[i] + 2 * center) / (len(prior[i]) + 2)
                for i in active
            }
            u = {i: pvariance(r["reward"] for r in prior[i]) for i in active}
            n = len(active) // 2
            plain = sorted(active, key=lambda i: (-u[i], i))[:n]
            aware = sorted(active, key=lambda i: (-u[i] / cost[i], i))[:n]
            prediction = [
                dict(
                    slot=i,
                    predicted=cost[i],
                    actual=mean(len(r["ids"]) for r in next_block if r["slot"] == i),
                )
                for i in sorted({r["slot"] for r in next_block})
            ]
            observed.append(
                dict(
                    step=step,
                    round=t,
                    vigor=plain,
                    ca_vigor=aware,
                    changed_slots=len(set(plain) - set(aware)),
                    predictions=prediction,
                    mean_cost_vigor=mean(cost[i] for i in plain),
                    mean_cost_ca=mean(cost[i] for i in aware),
                )
            )
    return observed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    rows = [json.loads(s) for s in p.parse_args().raw.read_text().splitlines()]
    print(json.dumps(evaluate(rows), indent=2))
