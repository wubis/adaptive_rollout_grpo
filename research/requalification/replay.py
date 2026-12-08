"""One row per prompt and behavior snapshot. Hold out draws 3–8 for evaluation."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, pvariance

import numpy as np
from scipy.stats import spearmanr

from methods.cost_aware_vigor import estimated_lengths


def analyze(root):
    records, batches, hashes = [], [], {}
    initial = None
    for rate in ("low", "high"):
        path = root / f"field-{rate}/boundary-4/run/responses.jsonl"
        hashes[rate] = hashlib.sha256(path.read_bytes()).hexdigest()
        raw = [json.loads(s) for s in path.read_text().splitlines()]
        for step in range(1, 5):
            groups = [
                [
                    r
                    for r in raw
                    if r["training"] and r["step"] == step and r["slot"] == i
                ]
                for i in range(8)
            ]
            assert all(len(g) == 8 for g in groups)
            if rate == "high" and step == 1:
                assert groups == initial
                continue
            if rate == "low" and step == 1:
                initial = groups
            lengths = [[len(r["ids"]) for r in g] for g in groups]
            probes = [x[:2] for x in lengths]
            center = mean(map(mean, probes))
            estimators = dict(
                median=estimated_lengths(probes),
                mean=list(map(mean, probes)),
                shrunk_mean=[(sum(p) + 2 * center) / 4 for p in probes],
                common=[center] * 8,
            )
            v = [pvariance(r["reward"] for r in g[:2]) for g in groups]
            kept = {}
            for name, cost in dict(vigor=[1] * 8, **estimators).items():
                kept[name] = sorted(range(8), key=lambda i: (-v[i] / cost[i], i))[:4]
            choices = list(combinations(range(8), 4))
            best = max(sum(v[i] for i in selected) for selected in choices)
            tied = [
                selected for selected in choices if sum(v[i] for i in selected) == best
            ]

            def future_value(selected):
                return mean(
                    pvariance(r["reward"] for r in groups[i][2:]) for i in selected
                )

            def next_block_cost(selected):
                return sum(sum(lengths[i][2:6]) for i in selected)

            batches.append(
                dict(
                    rate=rate,
                    step=step,
                    kept=kept,
                    random_cost=mean(next_block_cost(s) for s in choices),
                    random_future_variance=mean(future_value(s) for s in choices),
                    vigor_future_variance=future_value(kept["vigor"]),
                    uniform_tie_future_variance=mean(future_value(s) for s in tied),
                    uniform_tie_cost=mean(next_block_cost(s) for s in tied),
                    optimal_probe_subsets=len(tied),
                    next_four_tokens={
                        k: sum(sum(lengths[i][2:6]) for i in selected)
                        for k, selected in kept.items()
                    },
                )
            )
            for i, g in enumerate(groups):
                records.append(
                    dict(
                        rate=rate,
                        step=step,
                        slot=i,
                        observed=v[i],
                        future=pvariance(r["reward"] for r in g[2:]),
                        target=mean(lengths[i][2:]),
                        **{k: x[i] for k, x in estimators.items()},
                    )
                )
    summary = {}
    for name in estimators:
        pred = np.array([r[name] for r in records])
        obs = np.array([r["target"] for r in records])
        err = pred - obs
        summary[name] = dict(
            mae=np.abs(err).mean(),
            rmse=np.sqrt((err**2).mean()),
            bias=err.mean(),
            spearman=spearmanr(pred, obs).statistic,
            changed_sets=sum(
                set(b["kept"][name]) != set(b["kept"]["vigor"]) for b in batches
            ),
        )
    return dict(source_sha256=hashes, summary=summary, prompts=records, batches=batches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(analyze(args.root), indent=2, allow_nan=False) + "\n"
    )
