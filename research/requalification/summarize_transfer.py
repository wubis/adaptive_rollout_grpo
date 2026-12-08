"""Summarize verified held-out checkpoints with paired, whole-question uncertainty."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

from research.requalification.qualification import qualify


def summarize(checkpoint, out):
    with zipfile.ZipFile(checkpoint) as z:
        state = json.loads(z.read("out/trajectory.json"))
        raw = z.read("out/evaluation.jsonl")
        if hashlib.sha256(raw).hexdigest() != state["eval_digest"]:
            raise ValueError("Evaluation prefix digest mismatch")
        rows = [json.loads(line) for line in raw.splitlines()]
        by_step = {e["step"]: e for e in state["evaluations"]}
        series = []
        for step, e in by_step.items():
            batch = [r for r in rows if r["step"] == step]
            assert len(batch) == len({(r["key"], r["draw"]) for r in batch}) == 320
            for row in batch:
                key, draw = row["key"], row["draw"]
                assert row["reward"] == ([e["greedy"][key]] + e["scores"][key])[draw]
            assert e["generated"] == sum(len(r["ids"]) for r in batch)
            series.append(
                dict(
                    step=step,
                    sampled_correct=sum(map(sum, e["scores"].values())),
                    greedy_correct=sum(e["greedy"].values()),
                    generated=e["generated"],
                    mixed=sum(len(set(g)) > 1 for g in e["scores"].values()),
                    truncated=e["truncated"],
                    unparseable=e["unparseable"],
                    greedy_gains=sum(
                        v > by_step[0]["greedy"][k] for k, v in e["greedy"].items()
                    ),
                    greedy_losses=sum(
                        v < by_step[0]["greedy"][k] for k, v in e["greedy"].items()
                    ),
                )
            )
        decision = (
            qualify({s: e["scores"] for s, e in by_step.items()})
            if len(series) == 5
            else None
        )
        result = dict(
            source=z.read("commit.txt").decode().strip(),
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            series=series,
            decision=decision,
            generated=state["ledger"]["generated"],
            optimized=state["optimized"],
            records=state["records"],
            evaluations=state["evaluations"],
        )
        (out / "transfer.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        (out / "transfer_evaluation.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
        (out / "transfer_training.jsonl.gz").write_bytes(
            gzip.compress(z.read("out/responses.jsonl"), mtime=0)
        )
        print(json.dumps(dict(series=series, decision=decision)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    summarize(**vars(p.parse_args()))
