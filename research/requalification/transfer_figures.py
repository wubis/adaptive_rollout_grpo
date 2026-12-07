"""Held-out trajectories and post hoc two-probe diagnostics on fresh training prompts."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
from statistics import mean, pvariance

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from methods.cost_aware_vigor import estimated_lengths


def plot(root):
    s = json.loads((root / "transfer.json").read_text())
    records = s["records"]
    x = np.array([e["step"] for e in s["series"]])
    sampled = np.array([e["sampled_correct"] for e in s["series"]]) * 100 / 256
    greedy = np.array([e["greedy_correct"] for e in s["series"]]) * 100 / 64
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3.35), layout="constrained", sharey=True
    )
    tokens = np.r_[0, np.cumsum([r["generated"] for r in records])][x // 4]
    hours = np.r_[0, np.cumsum([r["seconds"] for r in records])][x // 4] / 3600
    for ax, coords, label in zip(
        axes,
        [tokens / 1e6, x * 32, hours],
        [
            "Generated training tokens (millions)",
            "Training rollouts",
            "Collection and optimization time (h)",
        ],
    ):
        ax.plot(coords, greedy, "s--", label="Greedy", color="#218477")
        ax.plot(coords, sampled, "o-", label="Sampled pass@1", color="#355d9b")
        ax.axhline(
            sampled[0] + 5,
            linestyle=":",
            color="#8a5c3c",
            label="Sampled target (+5 pp)",
        )
        ax.set(xlabel=label, ylim=(87, 96))
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Held-out correctness (%)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.savefig(root / "heldout_learning.png", dpi=235)
    plt.close(fig)
    batches = defaultdict(lambda: defaultdict(list))
    for line in gzip.open(root / "transfer_training.jsonl.gz", "rt"):
        r = json.loads(line)
        batches[r["collection"]][r["key"]].append(r)
    rows, comparisons = [], []
    for step, batch in sorted(batches.items()):
        groups = [sorted(g, key=lambda r: r["draw"]) for g in batch.values()]
        assert len(groups) == 16 and all(
            [r["draw"] for r in g] == list(range(8)) for g in groups
        )
        lengths = [[len(r["ids"]) for r in g] for g in groups]
        probes = [a[:2] for a in lengths]
        center = mean(map(mean, probes))
        cost = dict(
            shrunken_median=estimated_lengths(probes),
            mean=list(map(mean, probes)),
            shrunken_mean=[(sum(p) + 2 * center) / 4 for p in probes],
            common=[center] * 16,
        )
        observed = [pvariance(r["reward"] for r in g[:2]) for g in groups]
        future = [pvariance(r["reward"] for r in g[2:]) for g in groups]
        tie = list(range(16))
        random.Random(959 + step).shuffle(tie)
        ranked = {
            k: sorted(tie, key=lambda i: -observed[i] / c[i])[:8]
            for k, c in dict(vigor=[1] * 16, **cost).items()
        }
        comparisons.append(
            dict(
                vigor=mean(future[i] for i in ranked["vigor"]),
                random_expectation=mean(future),
                ca_changed=set(ranked["vigor"]) != set(ranked["shrunken_median"]),
            )
        )
        for i, g in enumerate(groups):
            rows.append(
                dict(
                    observed=observed[i],
                    future=future[i],
                    target=mean(lengths[i][2:]),
                    **{k: c[i] for k, c in cost.items()},
                )
            )
    target = np.array([r["target"] for r in rows])
    summary = {}
    for k in cost:
        preds = np.array([r[k] for r in rows])
        err = preds - target
        summary[k] = dict(
            mae=np.abs(err).mean(),
            rmse=np.sqrt(np.mean(err**2)),
            bias=err.mean(),
            spearman=spearmanr(preds, target).statistic,
        )
    counts = [
        [
            sum((r["observed"] > 0) == i and (r["future"] > 0) == j for r in rows)
            for j in (False, True)
        ]
        for i in (False, True)
    ]
    replay = dict(
        counts=counts,
        calibration=summary,
        vigor=mean(c["vigor"] for c in comparisons),
        random_expectation=mean(c["random_expectation"] for c in comparisons),
        changed=sum(c["ca_changed"] for c in comparisons),
        batches=comparisons,
    )
    (root / "transfer_replay.json").write_text(json.dumps(replay, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    axes[0].imshow(counts, cmap="Blues")
    for i, row in enumerate(counts):
        for j, n in enumerate(row):
            axes[0].text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n > max(map(max, counts)) * 0.6 else "black",
            )
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["Uniform", "Mixed"],
        yticks=[0, 1],
        yticklabels=["Uniform", "Mixed"],
        xlabel="Next six rewards",
        ylabel="First two rewards",
    )
    axes[1].scatter(
        [r["shrunken_mean"] for r in rows], target, alpha=0.5, s=10, color="#21766d"
    )
    axes[1].plot([0, 800], [0, 800], ":", color="grey")
    axes[1].set(
        xlabel="Predicted mean length (tokens)", ylabel="Mean length of next six draws"
    )
    fig.savefig(root / "heldout_probe_diagnostics.png", dpi=235)


if __name__ == "__main__":
    plot(Path(__file__).parent)
