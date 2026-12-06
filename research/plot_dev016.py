"""Draw registered fixed-eight development endpoints at actual training spend."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(report, algebra_report, out):
    runs = report["trajectories"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), layout="constrained")
    colors = ["#3C658D", "#A54E26", "#15735C"]
    panels = [("screen", "expected", "Learning-rate screen")]
    if any(r["role"] == "replication" for r in runs):
        panels.append(("replication", "expected", "Fresh-prompt replication"))
    else:
        panels.append(("screen", "sampled", "Sampled learning curves"))
    scores = []
    for (stage, metric, title), ax in zip(panels, axes[:2], strict=True):
        selected = sorted(
            (r for r in runs if r["role"] == stage),
            key=lambda r: (r["rate"], r["seed"]),
        )
        for i, r in enumerate(selected):
            pts = r["curve"]
            xs = [p["train_tokens"] for p in pts]
            label = f"LR {r['rate']:.0e}" if stage == "screen" else f"Seed {r['seed']}"
            values = [p[metric] for p in pts]
            scores.extend(values)
            ax.plot(
                xs,
                values,
                marker=["o", "s", "^"][i],
                ls=["-", "--", ":"][i],
                color=colors[i],
                lw=1.9,
                ms=5,
                label=label,
            )
        ax.set(
            title=title,
            xlabel="Generated training tokens",
            xlim=(-100, 3172),
            xticks=[0, 768, 1536, 3072],
        )
        ax.set_ylabel(
            "Expected correct answer probability"
            if metric == "expected"
            else "Mean sampled accuracy"
        )
        if selected:
            ax.legend(frameon=False, fontsize=9)
        else:
            ax.text(
                0.5,
                0.5,
                "Gate stopped before this stage",
                ha="center",
                transform=ax.transAxes,
                fontsize=9,
            )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if scores:
        for ax in axes[:2]:
            ax.set_ylim(max(0, min(scores) - 0.04), min(1, max(scores) + 0.04))
    ax = axes[2]
    algebra = algebra_report["algebra"]["cells"]
    for i, (style, label) in enumerate(
        (("historical", "Original"), ("concise", "Concise"))
    ):
        pair = [r for r in algebra if r["style"] == style]
        ax.plot(
            [r["cap"] for r in pair],
            [r["truncated"] / r["n"] for r in pair],
            marker=["o", "s"][i],
            ls=["-", "--"][i],
            color=colors[i],
            lw=1.9,
            label=label,
        )
    ax.set(
        title="Algebra prefix screen",
        xlabel="Maximum response tokens",
        ylabel="Responses reaching cap",
        xticks=[384, 768],
        xlim=(335, 819),
        ylim=(0, 0.22),
        yticks=[0,.05,.10,.15,.20],
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("algebra_results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(
        json.loads(a.results.read_text()),
        json.loads(a.algebra_results.read_text()),
        a.output,
    )
