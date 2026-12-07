"""Render diagnostics from verified aggregate JSON in this directory."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    cap = json.loads((root / "caps.json").read_text())
    replay = json.loads((root / "replay.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
    for sampled, style, name in [
        (True, "o-", "Sampled (32)"),
        (False, "s--", "Greedy (8)"),
    ]:
        obs = [r for r in cap if r["sampled"] == sampled]
        axes[0].plot(
            [r["cap"] for r in obs],
            [100 * r["truncated"] / r["n"] for r in obs],
            style,
            label=name,
        )
    axes[0].set(
        xlabel="Response cap (tokens)",
        ylabel="Truncated responses (%)",
        xticks=[256, 512, 1024],
        ylim=(-3, 103),
        title="Base-model free-form generation",
    )
    axes[0].legend(frameon=False)
    records = replay["prompts"]
    table = np.zeros((2, 2), int)
    for r in records:
        table[int(r["observed"] > 0), int(r["future"] > 0)] += 1
    axes[1].imshow(table, cmap="Blues", vmin=0, vmax=45, aspect="auto")
    for (i, j), n in np.ndenumerate(table):
        axes[1].text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            color="white" if n > 25 else "black",
            fontsize=15,
        )
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["Uniform", "Mixed"],
        yticks=[0, 1],
        yticklabels=["Uniform", "Mixed"],
        xlabel="Subsequent six draws",
        ylabel="First two draws",
        title="Archived field rewards",
    )
    for r in records:
        axes[2].scatter(
            r["shrunk_mean"], r["target"], s=15, color="#166a75", alpha=0.65
        )
    axes[2].plot([50, 255], [50, 255], "--", color=".45", lw=1)
    axes[2].set(
        xlabel="Predicted tokens per response",
        ylabel="Mean of next six lengths",
        title="Archived field costs",
    )
    fig.savefig(root / "diagnostics.png", dpi=240)


if __name__ == "__main__":
    plot(Path(__file__).parent)
