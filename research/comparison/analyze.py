"""Summarize verified evidence archives, preserving each evaluation question as a unit."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, pvariance
import zipfile

import numpy as np


def summarize(archive):
    with zipfile.ZipFile(archive) as z:
        cp = sorted(n for n in z.namelist() if n.endswith("/manifest.json"))[-1]
        manifest = json.loads(z.read(cp))
        ident = manifest["identities"]
        data = z.read("out/responses.jsonl")
        assert hashlib.sha256(data).hexdigest() == manifest["rollout_sha256"]
        directory = cp.rsplit("/", 1)[0]
        for file, sha in manifest["files"].items():
            assert hashlib.sha256(z.read(directory + "/" + file)).hexdigest() == sha
        state = json.loads(z.read(directory + "/state.json"))
    groups = defaultdict(list)
    for line in data.splitlines():
        r = json.loads(line)
        groups[r["step"], r["slot"]].append(r)
    points, diagnostics = [], []
    for e in state["evaluations"]:
        past = state["records"][: e["step"]]
        points.append(
            dict(
                collection=e["step"],
                tokens=past[-1]["generated"] if past else 0,
                seconds=sum(r["seconds"] for r in past),
                rollouts=e["step"] * 8 * ident["batch"],
                updates=sum(len(r["ppo"]["updates"]) for r in past),
                pass1=e["pass1"],
                greedy=e["greedy_accuracy"],
                scores=e["scores"],
                eval_tokens=e["generated"],
            )
        )
    for step, record in enumerate(state["records"]):
        sizes = Counter()
        variances = defaultdict(list)
        probes = final = expanded_uniform = converted = zero_cost = total = 0
        for slot in range(ident["batch"]):
            rows = sorted(groups[step, slot], key=lambda r: r["draw"])
            assert [r["draw"] for r in rows] == list(range(len(rows)))
            rewards = [r["reward"] for r in rows]
            first = len(set(rewards[:2])) == 2
            mixed = len(set(rewards)) == 2
            sizes[len(rows)] += 1
            variances[len(rows)].append(pvariance(rewards))
            costs = sum(r["length"] for r in rows)
            total += costs
            if not mixed:
                zero_cost += costs
            probes += first
            final += mixed
            expanded_uniform += not first and len(rows) > 2
            converted += not first and mixed
        assert sum(k * v for k, v in sizes.items()) == 8 * ident["batch"]
        ppo = record["ppo"]
        assert ppo["optimized"] == ident["epochs"] * total and ppo["generated"] == total
        updates = ppo["updates"]
        key = f"{ident['seed']}/{step}/-1/0"
        rng = random.Random(
            int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        )
        comparisons = []
        for rnd in record["rounds"]:
            order = rnd["active"].copy()
            rng.shuffle(order)
            keep = len(order) // 2
            by_variance = sorted(order, key=lambda i: -rnd["variance"][str(i)])[:keep]
            by_cost = sorted(
                order, key=lambda i: -rnd["variance"][str(i)] / rnd["costs"][i]
            )[:keep]
            expected = {
                "random_progressive": order[:keep],
                "vigor": by_variance,
                "ca_vigor": by_cost,
            }[ident["arm"]]
            assert expected == rnd["retained"]
            comparisons.append(
                dict(
                    round=rnd["round"],
                    active=rnd["active"],
                    retained=expected,
                    changed=len(set(by_variance) - set(by_cost)),
                )
            )
        diagnostics.append(
            dict(
                collection=step + 1,
                sizes=sizes,
                variance={k: mean(v) for k, v in variances.items()},
                probe_mixed=probes,
                final_mixed=final,
                expanded_uniform=expanded_uniform,
                converted=converted,
                zero_advantage_tokens=zero_cost,
                generated=total,
                optimized=ppo["optimized"],
                max_parity_error=ppo["initial_max_error"],
                kl=record["reference_kl"],
                grad_norms=[u["gradient_norm"] for u in updates],
                clipped=sum(u["clipped_tokens"] for u in updates),
                seconds=record["seconds"],
                rounds=comparisons,
            )
        )
    return dict(
        arm=ident["arm"],
        seed=ident["seed"],
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        points=points,
        collections=diagnostics,
    )


def paired(a, b):
    assert a["scores"].keys() == b["scores"].keys()
    d = np.array(
        [mean(a["scores"][k]) - mean(b["scores"][k]) for k in sorted(a["scores"])]
    )
    draws = np.random.default_rng(961).choice(d, (10000, len(d))).mean(axis=1)
    return dict(
        pp=100 * d.mean(), interval=(100 * np.quantile(draws, [0.025, 0.975])).tolist()
    )


def main(root, output):
    runs = {}
    for archive in sorted(root.glob("*/*/evidence.zip")):
        run = summarize(archive)
        key = run["seed"], run["arm"]
        if key in runs:
            raise ValueError(f"Duplicate success for {key}")
        runs[key] = run
    contrasts = []
    for seed in sorted({s for s, a in runs}):
        arms = {a: r for (s, a), r in runs.items() if seed == s}
        ref = arms["fixed8"]["points"][0]
        assert ref["collection"] == 0
        for arm, run in arms.items():
            if run["points"][0]["collection"] != 0:
                run["points"].insert(0, {**ref, "eval_tokens": 0})
        for b in (50000, 95000):
            selected = {
                a: max(
                    (p for p in r["points"] if p["tokens"] <= b),
                    key=lambda p: p["tokens"],
                )
                for a, r in arms.items()
            }
            for a, c in (
                ("vigor", "fixed8"),
                ("vigor", "random_progressive"),
                ("ca_vigor", "vigor"),
            ):
                if a in selected and c in selected:
                    contrasts.append(
                        dict(
                            seed=seed,
                            budget=b,
                            pair=[a, c],
                            actual=[selected[x]["tokens"] for x in (a, c)],
                            **paired(selected[a], selected[c]),
                        )
                    )
    output.write_text(
        json.dumps(dict(runs=list(runs.values()), contrasts=contrasts), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    main(**vars(p.parse_args()))
