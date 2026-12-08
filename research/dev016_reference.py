"""Zero-generation teacher-forced replay of the three archived fixed-8 adapters."""

import argparse
import io
import json
from pathlib import Path
from time import monotonic
import zipfile

import torch
from checkpointed_fixed8 import formatted
from learning_controls import identity, save, sha
from research.dev015_data import DATA_SHA
from warmup_fixed8 import Backend


def fixed_runs():
    return [
        r
        for r in json.loads(Path("research/dev015_results.json").read_text())["arms"]
        if r["arm"] == "fixed8"
    ]


def package(archives, output):
    with zipfile.ZipFile(output, "x", zipfile.ZIP_STORED) as dst:
        for r in fixed_runs():
            archive = archives / f"{r['seed']}-fixed8-90000.zip"
            if sha(archive) != r["archive_sha256"]:
                raise ValueError("Archive mismatch")
            with zipfile.ZipFile(archive) as z:
                cp = json.loads(z.read("progress.json"))["checkpoint"]
                dst.writestr(str(r["seed"]) + ".pt", z.read(cp + "/weights.pt"))


@torch.no_grad()
def measure(model, tok, rows):
    values = []
    for row in rows:
        prompt = tok.encode(formatted(row["problem"]), return_tensors="pt").to(
            model.device
        )
        continuation = tok.encode(
            " " + row["solution"], add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        ids = torch.cat((prompt, continuation), dim=1)
        n = continuation.shape[1]
        # All gold tokens, plus full distributions at beginning, middle and last gold position.
        logits = model(ids[:, :-1], use_cache=False, logits_to_keep=n).logits[0]
        lp = logits.log_softmax(-1).gather(1, continuation.T).mean().item()
        states = logits[[0, n // 2, n - 1]].double().log_softmax(-1).cpu()
        values.append((lp, states, n))
    return values


def evaluate(archive, source, out):
    import pyarrow.parquet as pq

    if sha(source) != DATA_SHA:
        raise ValueError("Dataset mismatch")
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    entries = json.loads(Path("research/dev015_manifest.json").read_text())[
        "evaluation"
    ][:8]
    rows = (
        pq.read_table(source)
        .take([int(r["prompt_id"].split("-")[-1]) for r in entries])
        .to_pylist()
    )
    model, tok = Backend().load(151)
    baseline = measure(model, tok, rows)
    report = []
    with zipfile.ZipFile(archive) as z:
        for r in fixed_runs():
            weights = torch.load(
                io.BytesIO(z.read(str(r["seed"]) + ".pt")),
                weights_only=True,
                map_location="cpu",
            )
            for name, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(weights[name])
            if identity(model) != r["terminal_adapter"]:
                raise ValueError("Terminal adapter identity differs")
            trained = measure(model, tok, rows)
            kl = [
                float((b.exp() * (b - a)).sum(-1).mean())
                for (_, a, _), (_, b, _) in zip(baseline, trained)
            ]
            report.append(
                dict(
                    seed=r["seed"],
                    kl_nats=sum(kl) / len(kl),
                    mean_solution_logp=sum(v[0] for v in trained) / len(trained),
                )
            )
    save(
        out / "summary.json",
        dict(
            seeds=report,
            initial_mean_solution_logp=sum(v[0] for v in baseline) / len(baseline),
            prompts=[e["prompt_id"] for e in entries],
            solution_tokens=sum(v[2] for v in baseline),
            seconds=monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            generated=0,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pack = sub.add_parser("package")
    pack.add_argument("archives", type=Path)
    pack.add_argument("out", type=Path)
    ev = sub.add_parser("measure")
    for key in ("archive", "source", "out"):
        ev.add_argument(key, type=Path)
    a = p.parse_args()
    if a.cmd == "package":
        package(a.archives, a.out)
    else:
        evaluate(a.archive, a.source, a.out)
