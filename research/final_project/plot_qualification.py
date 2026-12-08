"""Render the observed final group depths and actual generated tokens by prompt."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(raw, output):
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    train = [r for r in rows if r["training"]]
    if len(train) != 64 or {r["step"] for r in train} != {1}:
        raise ValueError("Expected the completed one-update engineering trajectory")
    by_slot = [[r for r in train if r["slot"] == i] for i in range(8)]
    depths = [len(g) for g in by_slot]
    counts = [sum(len(r["ids"]) for r in g) for g in by_slot]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    for ax, values, title, color in [
        (a, depths, "Responses retained", "#147876"),
        (b, counts, "Generated training tokens", "#385a79"),
    ]:
        bars = ax.barh(range(8), values, color=color)
        ax.bar_label(bars, padding=3, fontsize=8, fmt="%.0f")
        ax.set(
            yticks=range(8),
            yticklabels=[str(i + 1) for i in range(8)],
            xlabel=title,
            xlim=(0, max(values) * 1.21),
        )
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    a.set_ylabel("Original prompt in batch")
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    plot(**vars(p.parse_args()))
