"""Paired capped-prefix generation screen on fresh development Algebra only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import monotonic

import torch
from transformers import GenerationConfig

from checkpointed_fixed8 import formatted
from learning_controls import save, sha
from research.dev015_data import DATA_SHA, prior_ids
from verifier import boxed_answer, parse_answer
from verifier_v2 import grade_answer
from warmup_fixed8 import Backend

SPEC = json.loads(Path("research/dev016_protocol.json").read_text())


def select(source):
    import pyarrow.parquet as pq

    if sha(source) != DATA_SHA:
        raise ValueError("Unexpected Algebra dataset")
    prior = json.loads(Path("research/dev015_manifest.json").read_text())
    excluded = prior_ids() | {
        int(r["prompt_id"].split("-")[-1])
        for role in ("train", "evaluation")
        for r in prior[role]
    }
    problems = pq.read_table(source, columns=["problem"]).column(0).to_pylist()
    normalized = [" ".join(q.casefold().split()) for q in problems]
    counts = Counter(normalized)
    pool = [
        i
        for i, problem in enumerate(normalized)
        if i not in excluded and counts[problem] == 1
    ]
    ids = random.Random(SPEC["algebra"]["split_seed"]).sample(
        pool, SPEC["algebra"]["questions"]
    )
    records = pq.read_table(source).take(ids).to_pylist()
    return [
        dict(id=i, problem=r["problem"], gold=boxed_answer(r["solution"]))
        for i, r in zip(ids, records, strict=True)
    ]


def prompt(row, style):
    if style == "historical":
        return formatted(row["problem"])
    return (
        "Give a concise solution. End with one boxed answer to the original question.\n\n"
        f"Problem: {row['problem']}\nSolution:"
    )


def prefix(ids, cap, eos):
    ids = ids[:cap]
    for i, token in enumerate(ids):
        if token in eos:
            return ids[: i + 1], False
    return ids, True


@torch.inference_mode()
def run(rows, out):
    spec = SPEC["algebra"]
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    model, tok = Backend().load(211)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    config = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        max_new_tokens=max(spec["caps"]),
        num_return_sequences=spec["draws"],
        eos_token_id=eos,
        pad_token_id=eos[0],
    )
    generated = inputs = 0
    cells = []
    with (out / "draws.jsonl").open("x") as log:
        for i, row in enumerate(rows):
            gold = parse_answer(row["gold"])
            if gold is None:
                raise ValueError("Unusable registered reference")
            for style in spec["formats"]:
                encoded = tok(prompt(row, style), return_tensors="pt").to(model.device)
                size = encoded.input_ids.shape[1]
                reserve = config.max_new_tokens * spec["draws"]
                if generated + reserve > len(rows) * len(spec["formats"]) * reserve:
                    raise ValueError("Insufficient generation budget")
                save(
                    out / "ledger.json",
                    dict(generated=generated, inputs=inputs, pending=reserve),
                )
                torch.manual_seed(16020 + i)
                sequences = model.generate(**encoded, generation_config=config)[
                    :, size:
                ].tolist()
                if len(sequences) != spec["draws"]:
                    raise ValueError("Incomplete group")
                for j, sequence in enumerate(sequences):
                    full, _ = prefix(sequence, max(spec["caps"]), eos)
                    generated += len(full)
                    inputs += size
                    print(
                        json.dumps(dict(id=row["id"], style=style, draw=j, ids=full)),
                        file=log,
                    )
                    for cap in spec["caps"]:
                        ids, truncated = prefix(full, cap, eos)
                        grade = grade_answer(
                            tok.decode(ids, skip_special_tokens=True),
                            row["problem"],
                            gold,
                            truncated=truncated,
                        )
                        cells.append(
                            dict(
                                id=row["id"],
                                draw=j,
                                style=style,
                                cap=cap,
                                n=len(ids),
                                truncated=truncated,
                                status=grade.status,
                                reward=grade.reward,
                            )
                        )
                log.flush()
                save(
                    out / "ledger.json",
                    dict(generated=generated, inputs=inputs, pending=None),
                )
                print("Algebra", i + 1, style, generated, flush=True)
    save(
        out / "summary.json",
        dict(
            cells=cells,
            generated=generated,
            inputs=inputs,
            seconds=monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            v2_sha256=sha("verifier_v2.py"),
            verifier_sha256=sha("verifier.py"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(select(args.source), args.out)
