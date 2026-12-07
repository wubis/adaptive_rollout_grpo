"""Plot measured per-prompt allocation and conditional length calibration."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, output):
    fixed, vigor, ca = json.loads(source.read_text())
    fig, (depth, length) = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    slots = list(range(1, 9))
    for arm, label, color, offset in [
        (vigor, "VIGOR", "#385a79", -0.18),
        (ca, "CA-VIGOR", "#b05a2d", 0.18),
    ]:
        depth.bar(
            [x + offset for x in slots],
            arm["metrics"]["sizes"],
            width=0.35,
            label=label,
            color=color,
        )
    depth.plot(
        slots, fixed["metrics"]["sizes"], ":", color="#303030", label="Fixed-eight"
    )
    depth.set(
        xlabel="Original prompt slot",
        ylabel="Training responses",
        xticks=slots,
        yticks=[0, 8, 16, 24, 32],
        title="One paired GPU update",
    )
    depth.legend(frameon=False, fontsize=8)
    pts = [q for decision in ca["calibration"] for q in decision["predictions"]]
    lim = max(max(q["predicted"], q["actual"]) for q in pts) * 1.07
    length.plot([0, lim], [0, lim], ":", color="#303030")
    for decision, marker in zip(ca["calibration"], ["o", "s", "^"], strict=True):
        pts = decision["predictions"]
        length.scatter(
            [q["predicted"] for q in pts],
            [q["actual"] for q in pts],
            marker=marker,
            s=48,
            facecolors="none",
            edgecolors="#147876",
            label=f"After round {decision['round'] + 1}",
        )
    length.set(
        xlabel="Forecast tokens per response",
        ylabel="Next block mean tokens",
        xlim=(0, lim),
        ylim=(0, lim),
        title="Surviving CA-VIGOR prompts",
    )
    length.legend(frameon=False, fontsize=8)
    for ax in (depth, length):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    plot(**vars(p.parse_args()))
