"""Plot validation checkpoints at their actual generated-token coordinates."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, output):
    data = json.loads(source.read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for j, run in enumerate(data["runs"]):
        rate = run["identities"]["lr"]
        coords = [s["training_tokens"] / 1000 for s in run["steps"]]
        y = [s["correct"] for s in run["steps"]]
        # Hollow outer markers let coincident scores remain visible.
        a.plot(
            coords,
            y,
            color=["#15756d", "#b05a2d"][j],
            linestyle=["-", "--"][j],
            marker=["o", "x"][j],
            markerfacecolor="none",
            markersize=[9, 5][j],
            label=f"LR {rate:g}",
        )
        b.plot(
            [e["step"] for e in run["replay"]],
            [e["token_difference"] for e in run["replay"]],
            color=["#15756d", "#b05a2d"][j],
            linestyle=["-", "--"][j],
            marker=["o", "x"][j],
            markerfacecolor="none",
            markersize=[9, 5][j],
            label=f"LR {rate:g}",
        )
    a.set(
        xlabel="Generated training tokens (thousands)",
        ylabel="Validation questions correct (of 16)",
        ylim=(-0.5, 16.5),
        yticks=[0, 4, 8, 12, 16],
    )
    b.axhline(0, color="#666666", linewidth=0.7)
    b.set(
        xlabel="Fixed-eight pilot update",
        ylabel="CA-VIGOR minus VIGOR tokens",
        xticks=[1, 2, 3, 4],
    )
    if all(
        point["token_difference"] == 0
        for run in data["runs"]
        for point in run["replay"]
    ):
        b.set(ylim=(-1, 1), yticks=[-1, 0, 1])
    a.set_title("Greedy submitted answers", loc="left")
    b.set_title("Two-round prefix replay", loc="left")
    for ax in (a, b):
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    plot(**vars(p.parse_args()))
