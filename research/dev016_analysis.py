"""Reconcile sealed DEV-016 artifacts and emit the public aggregate report."""

import argparse
import hashlib
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import zipfile

import numpy as np
from learning_controls import save
from research.dev016_control import CFG, SPEC, GATE, pass_at_k
from research.dev016_task import splits
from research.dev016_products import PRODUCT_SPEC, SUM, product_populations
from research.dev014_compute import usage_field
from scripts.watch_dev015 import verify_file
from scripts.dev016_watch import verify_checkpoints


def verify_algebra(z):
    summary = json.loads(z.read("summary.json"))
    rows = [json.loads(line) for line in z.open("draws.jsonl")]
    if len(rows) != 64 or sum(len(r["ids"]) for r in rows) != summary["generated"]:
        raise ValueError("Incomplete Algebra draws or costs")
    cells = {(r["id"], r["style"], r["draw"], r["cap"]): r for r in summary["cells"]}
    if len(cells) != 128:
        raise ValueError("Incomplete paired prefixes")
    for r in rows:
        for cap in SPEC["algebra"]["caps"]:
            c = cells[r["id"], r["style"], r["draw"], cap]
            if c["n"] != min(cap, len(r["ids"])) or (
                len(r["ids"]) > cap and not c["truncated"]
            ):
                raise ValueError("Prefix length inconsistent with full draw")
    table = []
    for style in SPEC["algebra"]["formats"]:
        for cap in SPEC["algebra"]["caps"]:
            sub = [r for r in cells.values() if r["style"] == style and r["cap"] == cap]
            prev = [cells[r["id"], style, r["draw"], 384] for r in sub]
            table.append(
                dict(
                    style=style,
                    cap=cap,
                    n=len(sub),
                    tokens=sum(r["n"] for r in sub),
                    median=median(r["n"] for r in sub),
                    p90=float(np.percentile([r["n"] for r in sub], 90)),
                    truncated=sum(r["truncated"] for r in sub),
                    correct=sum(r["reward"] for r in sub),
                    unparseable=sum(r["status"] == "unparseable" for r in sub),
                    gained=sum(r["reward"] > p["reward"] for p, r in zip(prev, sub)),
                    lost=sum(r["reward"] < p["reward"] for p, r in zip(prev, sub)),
                )
            )
    return dict(cells=table, **{k: v for k, v in summary.items() if k != "cells"})


def paired_interval(first, last):
    differences = np.asarray(
        [b["expected"] - a["expected"] for a, b in zip(first, last, strict=True)]
    )
    rng = np.random.default_rng(16039)
    samples = rng.choice(differences, (10000, len(differences)), replace=True).mean(
        axis=1
    )
    return np.quantile(samples, [0.025, 0.975]).tolist()


def decimal_gold(row, digits, task):
    value = sum(row) if task == SUM else math.prod(row)
    place = -2 if task == "product-tens-v1" else -1
    return digits[int(str(value)[place])]


def verify_qualification(z):
    r = json.loads(z.read("qualification.json"))
    draws = [json.loads(s) for s in z.open("draws.jsonl")]
    rows = product_populations(CFG)[r["task"]]["preflight"]
    if len(rows) != len(draws) or r["ledger"]["generated"] != len(rows) * (
        CFG["evaluation_draws"] + 1
    ):
        raise ValueError("Incomplete qualification")
    for row, draw, cell in zip(rows, draws, r["point"]["cells"], strict=True):
        gold = decimal_gold(row, r["digit_ids"], r["task"])
        if (
            list(row) != draw["row"]
            or len(draw["tokens"]) != CFG["evaluation_draws"]
            or draw["tokens"].count(gold) / len(draw["tokens"]) != cell["sampled"]
            or (draw["greedy"] == gold) != cell["greedy"]
        ):
            raise ValueError("Qualification data or reward differs")
    expected = mean(c["expected"] for c in r["point"]["cells"])
    lo, hi = GATE["initial_expected_accuracy"]
    if (lo <= expected <= hi) != r["eligible"]:
        raise ValueError("Qualification decision differs")
    return {**r, "point": {k: v for k, v in r["point"].items() if k != "cells"}}


def verify_control(z):
    r = json.loads(z.read("result.json"))
    task = r.get("task_name", SUM)
    sets = splits(CFG) if task == SUM else product_populations(CFG)[task]
    role = r["role"]
    train = sets["preflight" if role == "preflight" else "train"][:]
    random.Random(r["seed"]).shuffle(train)
    expected_rows = sets[role]
    digits = r["digit_ids"]
    if len(set(digits)) != 10:
        raise ValueError("Invalid digit map")
    curve = {p["step"]: p for p in r["curve"]}
    counters = Counter()
    train_total = 0
    step_correct = Counter()
    prefix = hashlib.sha256()
    for line in z.open("draws.jsonl"):
        prefix.update(line)
        raw = json.loads(line)
        if "evaluation" in raw:
            step = raw["evaluation"]
            i = counters[step]
            row = tuple(raw["row"])
            if row != expected_rows[i]:
                raise ValueError("Evaluation order/split differs")
            gold = decimal_gold(row, digits, task)
            n = len(raw["tokens"])
            if n != CFG["evaluation_draws"]:
                raise ValueError("Incomplete evaluation")
            hits = raw["tokens"].count(gold)
            c = curve[step]["cells"][i]
            if (
                hits / n != c["sampled"]
                or (raw["greedy"] == gold) != c["greedy"]
                or pass_at_k(n, hits, 4) != c["pass4"]
                or sum(t in digits for t in raw["tokens"]) / n != c["valid"]
            ):
                raise ValueError("Reward mismatch")
            counters[step] += 1
            if counters[step] == len(expected_rows):
                checkpoint = f"step-{step:03d}/"
                manifest = json.loads(z.read(checkpoint + "manifest.json"))
                saved = json.loads(z.read(checkpoint + "state.json"))
                if (
                    manifest["rollout_sha256"] != prefix.hexdigest()
                    or saved["step"] != step
                    or saved["ledger"]["training"] != train_total
                    or saved["ledger"]["pending"] is not None
                ):
                    raise ValueError("Checkpoint and raw prefix disagree")
        else:
            step = raw["step"]
            n = CFG["prompts_per_step"]
            if [tuple(row) for row in raw["rows"]] != train[(step - 1) * n : step * n]:
                raise ValueError("Training split/order differs")
            for row, ids, rewards in zip(
                raw["rows"], raw["tokens"], raw["rewards"], strict=True
            ):
                gold = decimal_gold(row, digits, task)
                if len(ids) != 8 or rewards != [int(t == gold) for t in ids]:
                    raise ValueError("Training reward mismatch")
                step_correct[step] += sum(rewards)
                train_total += len(ids)
    eval_total = sum(counters.values()) * (CFG["evaluation_draws"] + 1)
    if (
        set(counters) != set(curve)
        or set(counters.values()) != {len(expected_rows)}
        or train_total != r["ledger"]["training"]
        or eval_total != r["ledger"]["evaluation"]
        or train_total + eval_total != r["ledger"]["generated"]
        or r["ledger"]["pending"] is not None
        or any(step_correct[u["step"]] != u["correct"] for u in r["updates"])
    ):
        raise ValueError("Outcomes and ledger differ")
    points = list(curve.values())
    for p in points:
        for key in p["cells"][0]:
            if abs(mean(c[key] for c in p["cells"]) - p[key]) > 1e-10:
                raise ValueError("Metric aggregate mismatch")
    return dict(
        curve=[{k: v for k, v in p.items() if k != "cells"} for p in points],
        paired_gain_interval=paired_interval(points[0]["cells"], points[-1]["cells"]),
        mixed_groups=sum(u["mixed"] for u in r["updates"]),
        max_error=max(u["max_logprob_error"] for u in r["updates"]),
        max_gradient=max(u["gradient"] for u in r["updates"]),
        clipped=sum(u["clipped"] for u in r["updates"]),
        steps=len(r["updates"]),
        **{k: v for k, v in r.items() if k not in ("curve", "updates")},
    )


def analyze(root, *, released=True):
    state = json.loads((root / "downloads/latest.json").read_text())
    report = dict(
        study=SPEC["study"],
        archives={},
        trajectories=[],
        selection=state["selection"],
        decision=state["decision"],
    )
    if state["decision"] is None:
        raise ValueError("Series still pending")
    for receipt in state["receipts"]:
        name = receipt["name"]
        path = root / "downloads" / (name + ".zip")
        verify_file(path, receipt)
        verify_checkpoints(path)
        report["archives"][name] = receipt["sha256"]
        with zipfile.ZipFile(path) as zipf:
            if name == "algebra":
                report[name] = verify_algebra(zipf)
            elif name.startswith("qualification-"):
                report.setdefault("qualifications", {})[name] = verify_qualification(
                    zipf
                )
            elif name == "reference":
                report[name] = json.loads(zipf.read("summary.json"))
            else:
                report["trajectories"].append(verify_control(zipf))
    screens = [r for r in report["trajectories"] if r["role"] == "screen"]
    reps = [r for r in report["trajectories"] if r["role"] == "replication"]

    def gain(r, key):
        return r["curve"][-1][key] - r["curve"][0][key]

    is_product = "qualifications" in report
    if is_product:
        report["study"] = PRODUCT_SPEC["study"]
        selected = None
        for candidate in PRODUCT_SPEC["candidates_in_order"]:
            q = report["qualifications"]["qualification-" + candidate]
            if q["eligible"]:
                selected = candidate
                break
        if any(r["task_name"] != selected for r in report["trajectories"]):
            raise ValueError("Unqualified task entered optimization")
    if report["selection"]:
        best = max(screens, key=lambda r: (gain(r, "expected"), -r["rate"]))
        if (
            sorted(r["rate"] for r in screens) != CFG["rates"]
            or len({r["initial_adapter"] for r in screens}) != 1
            or len({r["curve"][0]["sampled"] for r in screens}) != 1
            or best["rate"] != report["selection"]["rate"]
            or gain(best, "expected") < GATE["screen_min_gain"]
        ):
            raise ValueError("Selection mismatch")
    if report["decision"]["status"] == "complete":
        if sorted(r["seed"] for r in reps) != CFG["replication_seeds"]:
            raise ValueError("Missing replicate")
        for r in reps:
            if r["rate"] != report["selection"]["rate"] or r["steps"] != CFG["steps"]:
                raise ValueError("Replication mismatch")
        lo, hi = GATE["initial_expected_accuracy"]
        passed = all(
            lo <= r["curve"][0]["expected"] <= hi
            and gain(r, "expected") >= GATE["replication_min_gain"]
            and gain(r, "sampled") > 0
            and gain(r, "greedy") >= -GATE["max_greedy_loss"]
            and r["curve"][-1]["kl"] >= GATE["min_kl_nats"]
            and r["seconds"] * 9 <= 3 * 3600
            and r["peak_bytes"] < SPEC["resource"]["max_peak_gib"] * 2**30
            and r["clipped"] == 0
            and r["max_error"] <= GATE["max_logprob_error"]
            for r in reps
        )
        if passed != report["decision"]["learning_gate"]:
            raise ValueError("Readiness gate differs")
    if not released:
        return report
    before, after = [
        (root / "lease" / (n + ".txt")).read_text() for n in ("before", "after")
    ]
    release = json.loads((root / "lease/released.json").read_text())
    costs = dict(
        units=round(
            usage_field(before, "Current balance")
            - usage_field(after, "Current balance"),
            2,
        ),
        assignment_seconds=release["seconds"],
        remaining_assignments=release["remaining_assignments"],
        generated=report.get("algebra", {}).get("generated", 0)
        + sum(
            q["ledger"]["generated"] for q in report.get("qualifications", {}).values()
        )
        + sum(r["ledger"]["generated"] for r in report["trajectories"]),
    )
    cap = (PRODUCT_SPEC if is_product else SPEC)["resource"]
    if (
        costs["generated"] > cap["max_generated"]
        or costs["units"] > cap["max_units"]
        or costs["assignment_seconds"] > cap["max_hours"] * 3600
        or costs["remaining_assignments"]
    ):
        raise ValueError("Resource gate failed")
    report["resources"] = costs
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    save(a.out, analyze(a.run))
