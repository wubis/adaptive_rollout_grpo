"""Plot actual fixed-eight in-subset training and supported held-out observations."""

import json
from pathlib import Path
import matplotlib.pyplot as plt


def plot(root):
    runs = json.loads((root / "overfit.json").read_text())["records"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), layout="constrained")
    steps = [r["preceding_updates"] for r in runs]
    axes[0].plot(
        steps,
        [100 * r["sampled_correct"] / r["draws"] for r in runs],
        "o-",
        label="All eight",
    )
    axes[0].plot(
        steps,
        [100 * r["unambiguous_correct"] / r["unambiguous_draws"] for r in runs],
        "s--",
        label="Seven unambiguous",
    )
    axes[0].legend(frameon=False)
    axes[0].set(
        ylabel="Sampled pass@1 (%)", title="Repeated training questions", ylim=(55, 101)
    )
    axes[1].plot(
        steps[1:], [r["fixed_reference_kl"] for r in runs[1:]], "o-", color="#017368"
    )
    axes[1].set(
        ylabel="Sampled KL per action",
        title="Movement from initialization",
        yscale="log",
    )
    count = [
        sum(m["clipped_tokens"] for m in r["updates"]) / r["optimized"]
        for r in runs
        if "optimized" in r
    ]
    axes[2].plot(steps[1:], [100 * x for x in count], "o-", color="#a34e32")
    axes[2].set(ylabel="Tokens outside clip range (%)", title="Two-pass PPO updates")
    for ax in axes:
        ax.set(xlabel="Optimizer updates", xticks=[0, 8, 16, 24, 32])
    fig.savefig(root / "subset_learning.png", dpi=225)


if __name__ == "__main__":
    plot(Path(__file__).parent)
