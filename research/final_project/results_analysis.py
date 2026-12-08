"""Recompute a recorded trajectory from raw samples, checkpoints and ledger."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median, pvariance

from research.final_project.scorer import reward
from research.final_project.scorer_v3 import reward as qualification_reward
from training_checkpoint import digest


def analyze(root):
    raw = root / "responses.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    checkpoints = sorted(root.glob("checkpoint-[0-9]*"))
    records = json.loads((root / "trajectory.json").read_text())
    if len(checkpoints) != len(records) - 1:
        raise ValueError("Checkpoint count mismatch")
    generated = 0
    steps = []
    prefix = hashlib.sha256()
    lines = raw.read_bytes().splitlines(keepends=True)
    cursor = 0
    baseline = {}
    for rec in records:
        step = rec["step"]
        batch = [r for r in rows if r["step"] == step]
        train = [r for r in batch if r["training"]]
        ev = [r for r in batch if not r["training"]]
        by_prompt = {r["prompt"]: r for r in ev}
        if len(by_prompt) != len(ev):
            raise ValueError("Repeated validation question")
        if step == 0:
            baseline = by_prompt
        if baseline.keys() != by_prompt.keys():
            raise ValueError("Validation roster changed")
        for r in batch:
            if "field" in r:
                # Separate adjudicator for the signed integer readout; also
                # reconcile the token split stored by the generator.
                field = r["field"]
                if not field.endswith("}") or not field[:-1].lstrip("-").isdigit():
                    raise ValueError("Malformed action field")
                label = int(int(field[:-1]) == int(r["gold"].replace(",", "")))
                if len(r["ids"]) != r["reasoning_tokens"] + len(field):
                    raise ValueError("Answer actions missing from token ledger")
            elif "question" in r:
                label = reward(r["text"], r["gold"], r["truncated"], r["question"])
            else:
                label = qualification_reward(r["text"], r["gold"], r["truncated"])
            if label != r["reward"]:
                raise ValueError("Reward mismatch")
        for _ in batch:
            prefix.update(lines[cursor])
            cursor += 1
        lengths = [len(r["ids"]) for r in train]
        generated += sum(lengths)
        if (
            generated,
            sum(len(r["ids"]) for r in ev),
            sum(r["reward"] for r in ev),
            len(ev),
        ) != (rec["generated"], rec["evaluation_tokens"], rec["correct"], rec["total"]):
            raise ValueError("Evaluation or token mismatch")
        if step:
            cp = checkpoints[step - 1]
            meta = json.loads((cp / "manifest.json").read_text())
            if (
                any(digest(cp / k) != v for k, v in meta["files"].items())
                or prefix.hexdigest() != meta["rollout_sha256"]
            ):
                raise ValueError("Checkpoint checksum mismatch")
            groups = [[r for r in train if r["slot"] == i] for i in range(8)]
            if (
                [len(g) for g in groups] != rec["sizes"]
                or len(train) != 64
                or sum(lengths) != rec["optimized_tokens"]
            ):
                raise ValueError("Group accounting mismatch")
            arm = meta["identities"]["arm"]
            expected = list(range(8))
            for t, decision in enumerate(rec["decisions"]):
                prior = [[r for r in group if r["round"] <= t] for group in groups]
                medians = [median(len(r["ids"]) for r in group) for group in prior]

                def score(i):
                    u = pvariance(r["reward"] for r in prior[i])
                    cost = (len(prior[i]) * medians[i] + 2 * median(medians)) / (
                        len(prior[i]) + 2
                    )
                    return u / (cost if arm == "ca_vigor" else 1)

                keep = sorted(expected, key=lambda i: (-score(i), i))[
                    : len(expected) // 2
                ]
                actual = {r["slot"] for r in train if r["round"] == t + 1}
                if (
                    decision["active"] != expected
                    or decision["retained"] != keep
                    or actual != set(keep)
                ):
                    raise ValueError("Selection differs from observed prefix")
                expected = sorted(keep)
        steps.append(
            dict(
                step=step,
                training_tokens=generated,
                evaluation_tokens=rec["evaluation_tokens"],
                correct=rec["correct"],
                total=rec["total"],
                optimized_tokens=sum(lengths),
                mean_length=mean(lengths) if lengths else None,
                rollouts=len(train),
                train_correct=sum(r["reward"] for r in train),
                validation_gains=sum(
                    r["reward"] > baseline[k]["reward"] for k, r in by_prompt.items()
                ),
                validation_losses=sum(
                    r["reward"] < baseline[k]["reward"] for k, r in by_prompt.items()
                ),
                validation_action_sequences_changed=sum(
                    r["ids"] != baseline[k]["ids"] for k, r in by_prompt.items()
                ),
                truncated=sum(r["truncated"] for r in train),
            )
        )
    ledger = json.loads((root / "ledger.json").read_text())
    if ledger["pending"] or ledger["generated"] != generated or cursor != len(rows):
        raise ValueError("Unreconciled final ledger")
    return dict(raw_sha256=digest(raw), steps=steps)


def matched_curve(points, budget):
    """Area under a last-completed-checkpoint curve with observed right support."""
    if not points or points[0][0] != 0 or points[-1][0] < budget or budget <= 0:
        raise ValueError("Coordinate outside observed support")
    area = 0
    last_x, last_y = points[0]
    for x, y in points[1:]:
        if x <= last_x:
            raise ValueError("Non-increasing coordinates")
        area += (min(x, budget) - last_x) * last_y
        if x >= budget:
            return (y if x == budget else last_y), area / budget
        last_x, last_y = x, y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trajectory_directory", type=Path)
    print(json.dumps(analyze(p.parse_args().trajectory_directory), indent=2))
