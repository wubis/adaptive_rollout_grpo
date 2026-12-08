"""Rebuild incremental token and billing records from downloaded GPU evidence."""

import argparse
import csv
import json
from pathlib import Path

from research.dev014_compute import usage_field
from research.final_project.results_analysis import analyze
from training_checkpoint import digest


def read(path):
    return json.loads(path.read_text())


def records(root, engineering):
    for label in ("invalid-smoke", "invalid-smoke2"):
        row = engineering[label]
        archive_hash = digest(root / f"{label}.zip")
        if archive_hash != row["archive_sha256"]:
            raise ValueError(f"Engineering archive mismatch for {label}")
        yield dict(
            kind="stopped_run",
            name=label,
            train_tokens=row["saved_training_tokens"],
            optimized_tokens=0,
            eval_tokens=row["evaluation_tokens"],
            pending_train_token_ceiling=row["pending_token_upper_bound"],
            train_rollouts=row["saved_training_responses"],
            optimizer_updates=0,
            sha256=archive_hash,
        )

    for name, path, archive in [
        ("engineering-vigor", root / "q815/evidence", root / "q815/complete.zip"),
        *[
            (
                f"{arm}-{i}",
                root / arm / f"boundary-{i}",
                root / arm / f"boundary-{i}/result.zip",
            )
            for arm in ("field-low", "field-high")
            for i in range(1, 5)
        ],
        *[
            (arm, root / arm / "complete", root / arm / "complete/result.zip")
            for arm in ("field-vigor", "field-ca")
        ],
    ]:
        run = path / "run"
        facts = analyze(run)
        step = facts["steps"][-1]
        metric = read(run / "trajectory.json")[-1]
        eval_tokens = step["evaluation_tokens"]
        if step["step"] == 1:
            eval_tokens += facts["steps"][0]["evaluation_tokens"]
        yield dict(
            kind="completed_update",
            name=name,
            train_tokens=step["training_tokens"]
            - facts["steps"][-2]["training_tokens"],
            optimized_tokens=step["optimized_tokens"],
            eval_tokens=eval_tokens,
            pending_train_token_ceiling=0,
            train_rollouts=step["rollouts"],
            optimizer_updates=metric["optimizer_steps"],
            train_seconds=metric["seconds"],
            sha256=digest(archive),
        )

    for path in sorted(root.glob("lease*")):
        if not path.is_dir():
            continue
        start = read(path / "active.json")
        end = read(path / "released.json")
        before = usage_field((path / "before.txt").read_text(), "Current balance")
        after = usage_field((path / "after.txt").read_text(), "Current balance")
        yield dict(
            kind="assignment",
            name=start["session"],
            assignment_seconds=end["seconds"],
            units_per_hour=start["rate"],
            starting_units=before,
            ending_units=after,
            observed_units=round(before - after, 2),
            remaining_assignments=end["remaining_assignments"],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    evidence = read(Path(__file__).with_name("engineering_manifest.json"))
    rows = list(records(args.root, evidence))
    fields = dict.fromkeys(k for row in rows for k in row)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
