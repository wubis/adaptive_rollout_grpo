"""Reconcile archived fixed-eight optimizer state and conditional censoring."""

import argparse
from collections import defaultdict
import io
import json
import math
from pathlib import Path
from statistics import median
import zipfile

import torch
from learning_controls import save, sha
from research.dev015_policy_sensitivity import effective_norm


def length_cell(draws):
    lengths = sorted(len(r["ids"]) for r in draws)
    return dict(
        n=len(draws),
        tokens=sum(lengths),
        median=median(lengths),
        p90=lengths[math.ceil(0.9 * len(lengths)) - 1],
        correct=sum(r["reward"] for r in draws),
        truncated=sum(r["truncated"] for r in draws),
        unparseable=sum(r["status"] == "unparseable" for r in draws),
    )


def analyze(root, receipts):
    results = []
    strata = defaultdict(list)
    for seed in (151, 173, 197):
        name = f"{seed}-fixed8-90000"
        archive = root / (name + ".zip")
        if (
            sha(archive)
            != json.loads((receipts / (name + ".json")).read_text())["archive_sha256"]
        ):
            raise ValueError("Unverified archive")
        with zipfile.ZipFile(archive) as z:
            summary = json.loads(z.read("summary.json"))
            updates = summary["updates"]
            cap = {u["step"]: u["cap"] for u in updates}
            for line in z.open("draws.jsonl"):
                r = json.loads(line)
                role = (
                    "evaluation"
                    if r["phase"] == "evaluation"
                    else ("train_full" if cap[r["step"]] == 384 else "train_reduced")
                )
                strata[role].append(r)
                if role == "evaluation":
                    length = len(r["ids"])
                    strata[f"eval_length_{(length - 1) // 96 + 1}"].append(r)
                    strata["eval_capped" if r["truncated"] else "eval_eos"].append(r)
            checkpoint = json.loads(z.read("progress.json"))["checkpoint"]

            def tensors(name):
                return torch.load(
                    io.BytesIO(z.read(checkpoint + "/" + name + ".pt")),
                    weights_only=True,
                    map_location="cpu",
                )

            opt = tensors("optimizer")
            state = opt["state"].values()
            weights = tensors("weights")
            if any(not torch.isfinite(v).all() for v in weights.values()):
                raise ValueError("Nonfinite factor")
            results.append(
                dict(
                    seed=seed,
                    steps=len(updates),
                    gradients=[u["gradient_norm"] for u in updates],
                    max_logprob_error=max(u["max_logprob_error"] for u in updates),
                    caps=[u["cap"] for u in updates],
                    mixed=sum(u["mixed"] for u in updates),
                    train_tokens=summary["train_tokens"],
                    eval_tokens=summary["eval_tokens"],
                    optimizer_steps=sorted({int(s["step"]) for s in state}),
                    moment_tensors=len(opt["state"]),
                    lr=opt["param_groups"][0]["lr"],
                    moment_l2={
                        k: math.sqrt(
                            sum(s[k].double().square().sum().item() for s in state)
                        )
                        for k in ("exp_avg", "exp_avg_sq")
                    },
                    trainable=sum(t.numel() for t in weights.values()),
                    adapter_norm=effective_norm(weights),
                )
            )
    return dict(
        runs=results,
        draws={key: length_cell(val) for key, val in sorted(strata.items())},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("archives", "receipts", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    save(args.out, analyze(args.archives, args.receipts))
