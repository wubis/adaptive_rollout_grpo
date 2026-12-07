"""Pair registered test curves from independently reconciled trajectories."""

import argparse
import json
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from research.final_project.results_analysis import matched_curve


def summarize(values):
    avg = mean(values)
    if len(values) != 3:
        return dict(differences=values, mean=avg)
    half = 4.3026527297 * stdev(values) / sqrt(3)
    prob = (
        sum(
            abs(sum(x * s for x, s in zip(values, signs))) >= abs(sum(values)) - 1e-12
            for signs in product([-1, 1], repeat=3)
        )
        / 8
    )
    return dict(
        differences=values,
        mean=avg,
        interval95=[avg - half, avg + half],
        sign_flip_p=prob,
    )


def compare(paths):
    runs = {}
    roster = None
    for path in paths:
        d = json.loads(path.read_text())
        if roster is not None and d["roster"] != roster:
            raise ValueError("Held-out question roster differs")
        roster = d["roster"]
        key = (d["identities"]["arm"], d["identities"]["seed"])
        if key in runs:
            raise ValueError("Duplicate arm and seed")
        runs[key] = [
            (r["training_tokens"], 100 * r["correct"] / r["total"])
            for r in d["checkpoints"]
        ]
    report = []
    for a, b in (("ca_vigor", "vigor"), ("vigor", "fixed8")):
        for budget in (32768, 65536, 98304):
            differences, areas, seeds = [], [], []
            for seed in (823, 827, 829):
                if any(
                    (arm, seed) not in runs or runs[arm, seed][-1][0] < budget
                    for arm in (a, b)
                ):
                    continue
                x, area_x = matched_curve(runs[a, seed], budget)
                y, area_y = matched_curve(runs[b, seed], budget)
                differences.append(x - y)
                areas.append(area_x - area_y)
                seeds.append(seed)
            report.append(
                dict(
                    contrast=[a, b],
                    budget=budget,
                    seeds=seeds,
                    accuracy_pp=summarize(differences) if seeds else None,
                    normalized_auc_pp=summarize(areas) if seeds else None,
                )
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("test_json", type=Path, nargs="+")
    print(json.dumps(compare(p.parse_args().test_json), indent=2))
