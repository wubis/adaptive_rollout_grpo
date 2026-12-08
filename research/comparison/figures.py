"""Plot observed checkpoint coordinates and collection diagnostics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LABELS = {"fixed8": "Fixed-8", "vigor": "VIGOR", "ca_vigor": "CA-VIGOR"}
COLORS = {"fixed8": "#495569", "vigor": "#206da2", "ca_vigor": "#cb7025"}


def plot(root):
    data = json.loads((root / "results.json").read_text())
    runs = data["runs"]
    seeds = sorted({r["seed"] for r in runs})
    fig, panels = plt.subplots(
        len(seeds),
        3,
        figsize=(11.2, 2.25 * len(seeds)),
        layout="constrained",
        sharey=True,
        sharex="col",
        squeeze=False,
    )
    for r in runs:
        arm = r["arm"]
        points = r["points"]
        axes = panels[seeds.index(r["seed"])]
        for ax, key, scale, xlabel in zip(
            axes,
            ("tokens", "rollouts", "seconds"),
            (1000, 1, 3600),
            (
                "Training tokens (thousands)",
                "Training rollouts",
                "Training time (hours)",
            ),
            strict=True,
        ):
            ax.plot(
                [p[key] / scale for p in points],
                [100 * p["pass1"] for p in points],
                marker="o",
                color=COLORS[arm],
                label=LABELS[arm]
                if r["seed"] == min(x["seed"] for x in runs)
                else None,
            )
            if r["seed"] == seeds[-1]:
                ax.set_xlabel(xlabel)
            ax.grid(axis="y", alpha=0.22)
    for seed, row in zip(seeds, panels):
        row[0].set_ylabel(f"Seed {seed}\nSampled pass@1 (%)")
    panels[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(root / "learning.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), layout="constrained")
    pairs = (("vigor", "fixed8"), ("ca_vigor", "vigor"))
    for i, seed in enumerate(seeds):
        for j, (a, b) in enumerate(pairs):
            for k, budget in enumerate((50000, 95000)):
                row = next(
                    c
                    for c in data["contrasts"]
                    if c["seed"] == seed
                    and c["budget"] == budget
                    and c["pair"] == [a, b]
                )
                y = row["pp"]
                lo, hi = row["interval"]
                axes[0].errorbar(
                    i + (j - 0.5) * 0.45 + (k - 0.5) * 0.13,
                    y,
                    yerr=[[y - lo], [hi - y]],
                    fmt=("o", "s")[k],
                    capsize=3,
                    color=COLORS[a],
                    label=None,
                )
    axes[0].axhline(0, color="#999999", lw=0.8)
    axes[0].set_xticks(range(len(seeds)), [str(s) for s in seeds], fontsize=9)
    axes[0].set_xlabel("Training seed")
    axes[0].set_ylabel("Paired difference (pp)")
    axes[0].set_title("Circle 50k / square 95k", fontsize=10)
    for j, arm in enumerate(LABELS):
        records = [c for r in runs if r["arm"] == arm for c in r["collections"]]
        vals = defaultdict(list)
        for c in records:
            for depth, v in c["variance"].items():
                vals[int(depth)].extend([v] * c["sizes"][depth])
        axes[1].scatter(
            [d + (j - 1) * 0.4 for d in vals],
            [np.mean(vals[d]) for d in vals],
            label=LABELS[arm],
            color=COLORS[arm],
        )
        cost = sum(c["generated"] for c in records)
        zero = sum(c["zero_advantage_tokens"] for c in records)
        axes[2].bar(j, (cost - zero) / (128 * len(records)), color=COLORS[arm])
        axes[2].bar(
            j,
            zero / (128 * len(records)),
            bottom=(cost - zero) / (128 * len(records)),
            color=COLORS[arm],
            alpha=0.35,
            hatch="//",
        )
    axes[1].set(
        xlabel="Final responses per prompt",
        ylabel="Mean empirical reward variance",
        xticks=[2, 6, 8, 14, 30],
    )
    axes[2].set(
        ylabel="Mean tokens per rollout",
        xticks=range(3),
        xticklabels=list(LABELS.values()),
    )
    axes[2].set_title("Hatching: zero-advantage groups", fontsize=10)
    fig.savefig(root / "mechanism.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    plot(p.parse_args().root)
