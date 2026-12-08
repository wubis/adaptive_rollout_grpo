"""Rebuild the LR-selection gate and prefix ablation from final raw archives."""

import argparse
import json
from pathlib import Path
from math import isfinite

from research.final_project.results_analysis import analyze, matched_curve
from research.final_project.pilot_replay import replay
from training_checkpoint import digest


def summarize(root):
    runs = []
    for stage in ("field-low", "field-high"):
        boundary = root / stage / "boundary-4"
        run = boundary / "run"
        verified = analyze(run)
        trajectory = json.loads((run / "trajectory.json").read_text())
        labels = [r["correct"] for r in trajectory]
        identities = json.loads((run / "checkpoint-00004/manifest.json").read_text())[
            "identities"
        ]
        updates = trajectory[1:]
        qualifies = (
            labels[-1] >= labels[0] + 2
            and any(r["mixed_groups"] for r in updates)
            and len(updates) == 4
            and all(
                r["optimizer_steps"] == 1
                and r["max_logprob_error"] <= 0.01
                and all(
                    isfinite(r[k])
                    for k in ("loss", "gradient_norm", "post_update_sampled_kl")
                )
                for r in updates
            )
        )
        rows = [
            json.loads(s) for s in (run / "responses.jsonl").read_text().splitlines()
        ]
        runs.append(
            dict(
                identities=identities,
                qualifies=qualifies,
                archive_sha256=digest(boundary / "result.zip"),
                raw_sha256=verified["raw_sha256"],
                steps=verified["steps"],
                replay=replay(rows),
                update_metrics=[
                    {
                        k: r[k]
                        for k in (
                            "step",
                            "seconds",
                            "peak_bytes",
                            "mixed_groups",
                            "loss",
                            "gradient_norm",
                            "post_update_sampled_kl",
                            "max_logprob_error",
                        )
                    }
                    for r in updates
                ],
                checkpoint_sha256=[
                    digest(p / "manifest.json")
                    for p in sorted(run.glob("checkpoint-[0-9]*"))
                ],
            )
        )
    passing = [r for r in runs if r["qualifies"]]
    selected = (
        min(passing, key=lambda r: (-r["steps"][-1]["correct"], r["identities"]["lr"]))[
            "identities"
        ]["lr"]
        if passing
        else None
    )
    common_limit = min(r["steps"][-1]["training_tokens"] for r in runs)
    for result in runs:
        curve = [
            (r["training_tokens"], r["correct"] / r["total"]) for r in result["steps"]
        ]
        result["matched_validation"] = []
        for budget in sorted({32768, common_limit}):
            if budget > common_limit:
                continue
            accuracy, auc = matched_curve(curve, budget)
            result["matched_validation"].append(
                dict(
                    generated_token_budget=budget,
                    checkpoint_tokens=max(x for x, _ in curve if x <= budget),
                    accuracy=accuracy,
                    normalized_area=auc,
                )
            )
    return dict(
        registered_seed=821, validation_size=16, selected_lr=selected, runs=runs
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.root), indent=2) + "\n")
