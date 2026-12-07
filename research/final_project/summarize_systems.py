"""Independently verify three paired one-update runs and collect their costs."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, pvariance

from research.final_project.diagnostics import evaluate
from research.final_project.results_analysis import analyze
from training_checkpoint import digest


def summarize(root):
    paths = [
        root / "field-low/boundary-1",
        root / "field-vigor/complete",
        root / "field-ca/complete",
    ]
    results = []
    base = None
    train_order = None
    for path in paths:
        run = path / "run"
        facts = analyze(run)
        manifest = run / "checkpoint-00001/manifest.json"
        ids = json.loads(manifest.read_text())["identities"]
        rows = [
            json.loads(line)
            for line in (run / "responses.jsonl").read_text().splitlines()
        ]
        current = [(r["prompt"], r["ids"], r["field"]) for r in rows if r["step"] == 0]
        order = [
            next(r["prompt"] for r in rows if r["training"] and r["slot"] == slot)
            for slot in range(8)
        ]
        if base is not None and (base != current or order != train_order):
            raise ValueError("Unpaired initial policy outputs or prompt assignment")
        base, train_order = current, order
        trajectory = json.loads((run / "trajectory.json").read_text())[-1]
        groups = []
        for slot in range(8):
            group = [r for r in rows if r["training"] and r["slot"] == slot]
            lengths = [len(r["ids"]) for r in group]
            rewards = [r["reward"] for r in group]
            groups.append(
                dict(
                    slot=slot,
                    prompt=order[slot],
                    draws=len(group),
                    success_fraction=mean(rewards),
                    reward_variance=pvariance(rewards),
                    tokens=sum(lengths),
                    min_length=min(lengths),
                    median_length=median(lengths),
                    max_length=max(lengths),
                )
            )
        results.append(
            dict(
                arm=ids["arm"],
                identities=ids,
                archive_sha256=digest(path / "result.zip"),
                manifest_sha256=digest(manifest),
                raw_sha256=facts["raw_sha256"],
                final=facts["steps"][-1],
                initial=facts["steps"][0],
                metrics={
                    k: trajectory[k]
                    for k in (
                        "sizes",
                        "mixed_groups",
                        "gradient_norm",
                        "peak_bytes",
                        "seconds",
                        "post_update_sampled_kl",
                        "max_logprob_error",
                    )
                },
                decisions=trajectory["decisions"],
                observed_groups=groups,
                calibration=evaluate(rows),
            )
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.root), indent=2) + "\n")
