"""Evaluate frozen checkpoints on the registered official GSM8K test subset."""

import argparse
import hashlib
import json
from pathlib import Path
import torch

from research.final_project.scorer import numeric
from research.final_project.answer_field import ANSWER_CAP, field_reward, finish
from research.final_project.train import split
from smoke_fixed8 import generate_greedy_batch, load_policy
from training_checkpoint import digest, load_checkpoint


def questions(train_file, test_file):
    payload = test_file.read_bytes()
    git_blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if git_blob != "e4c2ff4942b9a78bd74f04141224c11e28d12dc9":
        raise ValueError("Official test file revision mismatch")
    train, valid = split(train_file)
    excluded = {r[0] for r in train + valid}
    selected = {}
    for line in test_file.read_text().splitlines():
        row = json.loads(line)
        question = " ".join(row["question"].split())
        key = hashlib.sha256(question.encode()).hexdigest()
        gold = row["answer"].rsplit("####", 1)[1].strip()
        if numeric(gold) is None:
            raise ValueError("Invalid gold")
        if key not in excluded:
            selected[key] = (key, question, gold)
    if len(selected) < 128:
        raise ValueError("Too few unseen questions")
    return [selected[key] for key in sorted(selected)[:128]]


def run(root, train_file, test_file, out):
    roster = questions(train_file, test_file)
    cps = sorted(root.glob("checkpoint-[0-9]*"))
    if not cps:
        raise ValueError("No trained trajectory")
    identities = json.loads((cps[0] / "manifest.json").read_text())["identities"]
    if identities["scorer"] != digest(Path(__file__).with_name("answer_field.py")):
        raise ValueError("Checkpoint uses a different response protocol")
    torch.manual_seed(identities["seed"])
    model, tok = load_policy(lora=True)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=identities["lr"],
        weight_decay=0,
    )
    out.mkdir(exist_ok=False, parents=True)
    results = []
    with (out / "responses.jsonl").open("x") as log:
        for step, cp in enumerate([None] + cps):
            coordinate = 0
            if cp:
                state, _ = load_checkpoint(cp, model, optimizer, identities)
                if state["step"] != step:
                    raise ValueError("Checkpoint gap")
                coordinate = state["ledger"]["generated"]
            correct = tokens = 0
            for offset in range(0, len(roster), 4):
                rows = roster[offset : offset + 4]
                generated = generate_greedy_batch(
                    model, tok, [row[1] for row in rows], identities["cap"] - ANSWER_CAP
                )
                generated = finish(model, tok, generated, False)
                for (key, question, gold), (_, ans) in zip(
                    rows, generated, strict=True
                ):
                    label = field_reward(ans.field, gold)
                    correct += label
                    tokens += ans.ids.numel()
                    log.write(
                        json.dumps(
                            dict(
                                step=step,
                                key=key,
                                gold=gold,
                                question=question,
                                text=ans.text,
                                field=ans.field,
                                reasoning_tokens=len(ans.reasoning_ids),
                                ids=ans.ids.tolist(),
                                reward=label,
                                truncated=ans.truncated,
                            )
                        )
                        + "\n"
                    )
            results.append(
                dict(
                    step=step,
                    training_tokens=coordinate,
                    correct=correct,
                    total=len(roster),
                    evaluation_tokens=tokens,
                )
            )
    metadata = dict(
        test_data_sha256=digest(test_file),
        roster=[r[0] for r in roster],
        identities=identities,
        checkpoints=results,
        raw_sha256=digest(out / "responses.jsonl"),
    )
    (out / "test.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "train_file", "test_file", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
