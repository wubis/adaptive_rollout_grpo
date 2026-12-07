"""Recompute pilot curves on each observed resource axis."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(root, output):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.8), layout="constrained")
    evidence = {}
    for name, color, marker in [("low", "#18736d", "o"), ("high", "#ae562d", "x")]:
        path = root / f"field-{name}/boundary-4/run/trajectory.json"
        records = json.loads(path.read_text())
        evidence[name] = [
            {
                k: r[k]
                for k in (
                    "step",
                    "generated",
                    "correct",
                    "total",
                    "seconds",
                    "post_update_sampled_kl",
                    "gradient_norm",
                    "clipping_fraction",
                )
                if k in r
            }
            for r in records
        ]
        scores = [100 * r["correct"] / r["total"] for r in records]
        kwargs = dict(
            color=color,
            marker=marker,
            label="LR 1e−5" if name == "low" else "LR 1e−4",
            alpha=0.85,
        )
        steps = np.arange(len(records))
        times = np.cumsum([r.get("seconds", 0) for r in records]) / 60
        for ax, x, title in zip(
            axes[0],
            [[r["generated"] / 1000 for r in records], steps * 64, times],
            [
                "Training tokens (thousands)",
                "Training rollouts",
                "Training time (minutes)",
            ],
        ):
            ax.plot(x, scores, **kwargs)
            ax.set(xlabel=title, ylim=(55, 82))
        for ax, metric, title in zip(
            axes[1],
            ["post_update_sampled_kl", "gradient_norm", "clipping_fraction"],
            ["Sampled one-step KL", "Gradient norm", "Fraction clipped"],
        ):
            ax.plot(steps[1:], [r[metric] for r in records[1:]], **kwargs)
            ax.set(xlabel="Optimizer update", ylabel=title, xticks=[1, 2, 3, 4])
    axes[0, 0].set_ylabel("Greedy accuracy (%)")
    axes[1, 0].set_yscale("log")
    axes[0, 0].legend(frameon=False)
    fig.savefig(output / "historical_pilot.png", dpi=220)
    (output / "historical_pilot.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    plot(**vars(p.parse_args()))
