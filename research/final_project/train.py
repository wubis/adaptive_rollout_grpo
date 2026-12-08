"""One checkpointed GSM8K trajectory. Execute as a module from the repository root."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from memory_checkpointing import enable, update
from methods.allocation_bridge import ObservedBlock
from methods.vigor import collect_update
from research.final_project.scorer import numeric
from research.final_project.answer_field import (
    ANSWER_CAP,
    field_reward,
    finish,
    response_logps,
)
from smoke_fixed8 import generate, generate_greedy_batch, load_policy
from training_checkpoint import digest, load_checkpoint, save_checkpoint


TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"


def split(path):
    if digest(path) != TRAIN_SHA:
        raise ValueError("Dataset identity mismatch")
    unique = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        question = " ".join(row["question"].split())
        key = hashlib.sha256(question.encode()).hexdigest()
        gold = row["answer"].rsplit("####", 1)[1].strip()
        if numeric(gold) is None:
            raise ValueError("Invalid gold")
        if key in unique and unique[key][2] != gold:
            raise ValueError("Conflicting duplicate")
        unique[key] = (key, question, gold)
    ordered = [unique[k] for k in sorted(unique)]
    return ordered[64:], ordered[:64]


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False))
    temp.replace(path)


class Ledger:
    def __init__(self, path, limit):
        self.path = path
        self.state = (
            json.loads(path.read_text())
            if path.exists()
            else dict(limit=limit, generated=0, pending=None)
        )
        if self.state["limit"] != limit:
            raise ValueError("Changed token limit")

    def admit_update(self, count, cap):
        if (
            self.state["pending"] is not None
            or self.state["generated"] + count * cap > self.state["limit"]
        ):
            raise RuntimeError("Token budget or outstanding reservation")

    def reserve(self, slot, phase, count, cap):
        self.admit_update(count, cap)
        self.state["pending"] = [slot, phase, count, cap]
        save(self.path, self.state)

    def settle(self, lengths):
        _, _, count, cap = self.state["pending"]
        if len(lengths) != count or any(not 1 <= n <= cap for n in lengths):
            raise ValueError("Invalid debit")
        self.state["generated"] += sum(lengths)
        self.state["pending"] = None
        save(self.path, self.state)


def run(args):
    train, valid = split(args.data)
    random.Random(args.seed).shuffle(train)
    torch.manual_seed(args.seed)
    model, tok = load_policy(lora=True)
    enable(model)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0
    )
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    raw = root / "responses.jsonl"
    ledger = Ledger(root / "ledger.json", args.budget)
    identity = dict(
        arm=args.arm,
        lr=args.lr,
        seed=args.seed,
        cap=args.cap,
        scorer=digest(Path(__file__).with_name("answer_field.py")),
        data=TRAIN_SHA,
        validation=args.validation,
    )
    paired = getattr(args, "paired_blocks", False)
    if paired:
        identity["paired_blocks"] = True
    step = 0
    records = []
    cps = sorted(root.glob("checkpoint-[0-9]*"))
    if cps:
        cp = cps[-1]
        if (
            digest(raw)
            != json.loads((cp / "manifest.json").read_text())["rollout_sha256"]
        ):
            raise ValueError("Raw evidence advanced past last boundary")
        state, _ = load_checkpoint(cp, model, optimizer, identity)
        if ledger.state != state["ledger"]:
            raise ValueError("Ledger differs from checkpoint")
        step, records = state["step"], state["records"]
    elif raw.exists() or ledger.path.exists():
        raise ValueError("Uncommitted generation in existing directory")

    def sample(row, count, train_mode, log, **metadata):
        key, question, gold = row
        prompt, answers = generate(
            model,
            tok,
            question,
            args.cap - ANSWER_CAP,
            sample=train_mode,
            group_size=count,
        )
        answers = [
            a for _, a in finish(model, tok, [(prompt, a) for a in answers], train_mode)
        ]
        labels = []
        for a in answers:
            r = field_reward(a.field, gold)
            labels.append(r)
            log.write(
                json.dumps(
                    dict(
                        prompt=key,
                        gold=gold,
                        question=question,
                        text=a.text,
                        field=a.field,
                        reasoning_tokens=len(a.reasoning_ids),
                        ids=a.ids.tolist(),
                        reward=r,
                        truncated=a.truncated,
                        training=train_mode,
                        **metadata,
                    )
                )
                + "\n"
            )
        log.flush()
        return ObservedBlock(prompt, answers, labels, [a.ids.numel() for a in answers])

    with raw.open("a") as log:

        def evaluate(index):
            labels, costs = [], []
            for offset in range(0, args.validation, 4):
                batch = valid[offset : min(offset + 4, args.validation)]
                answers = generate_greedy_batch(
                    model, tok, [r[1] for r in batch], args.cap - ANSWER_CAP
                )
                answers = finish(model, tok, answers, False)
                for (key, question, gold), (_, a) in zip(batch, answers, strict=True):
                    label = field_reward(a.field, gold)
                    labels.append(label)
                    costs.append(a.ids.numel())
                    log.write(
                        json.dumps(
                            dict(
                                prompt=key,
                                gold=gold,
                                question=question,
                                text=a.text,
                                field=a.field,
                                reasoning_tokens=len(a.reasoning_ids),
                                ids=a.ids.tolist(),
                                reward=label,
                                truncated=a.truncated,
                                training=False,
                                step=index,
                            )
                        )
                        + "\n"
                    )
            log.flush()
            return dict(
                correct=sum(labels), total=len(labels), evaluation_tokens=sum(costs)
            )

        if not cps:
            records.append(dict(step=0, generated=0, **evaluate(0)))
        while step < args.steps:
            if ledger.state["generated"] + 64 * args.cap > args.budget:
                if ledger.state["pending"] is not None:
                    raise ValueError("Unresolved generation at budget boundary")
                break
            start = time.monotonic()
            batch = train[step * 8 : (step + 1) * 8]
            if len(batch) != 8:
                raise ValueError("Training split exhausted")
            decisions = []

            def collect(slot, t, offset, count):
                if paired:
                    index = (0, 2, 6, 14)[t] + offset
                    key = f"{args.seed}:{step}:{slot}:{index}".encode()
                    torch.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
                else:
                    torch.manual_seed(args.seed + step * 10000 + slot * 100 + t * 20 + offset)
                return sample(
                    batch[slot],
                    count,
                    True,
                    log,
                    slot=slot,
                    round=t,
                    offset=offset,
                    step=step + 1,
                )

            groups = collect_update(
                args.arm, 8, args.cap, ledger, collect, decisions.append,
                paired_blocks=paired,
                selection_seed=args.seed + step if paired or args.arm == "random_progressive" else None,
            )
            metrics = dict(
                max_logprob_error=0.0,
                mixed_groups=sum(any(a) for _, _, a in groups),
                loss=0.0,
                loss_tokens=0,
                clipped_tokens=0,
            )
            update(
                model,
                groups,
                metrics,
                optimizer,
                group_size=None,
                response_logps=response_logps,
            )
            if (
                metrics["optimized_tokens"]
                != ledger.state["generated"] - records[-1]["generated"]
            ):
                raise RuntimeError("Generated and optimized token counts differ")
            with torch.no_grad():
                divergence = 0.0
                for prompt, draws, _ in groups:
                    for draw in draws:
                        delta = response_logps(model, prompt, draw) - draw.old_logps
                        divergence += (torch.expm1(delta) - delta).sum().item()
                metrics["post_update_sampled_kl"] = (
                    divergence / metrics["optimized_tokens"]
                )
            step += 1
            elapsed = time.monotonic() - start
            records.append(
                dict(
                    step=step,
                    generated=ledger.state["generated"],
                    sizes=[len(c) for _, c, _ in groups],
                    decisions=decisions,
                    seconds=elapsed,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    **metrics,
                    **evaluate(step),
                )
            )
            state = dict(step=step, ledger=ledger.state, records=records)
            cp = root / f"checkpoint-{step:05d}"
            save_checkpoint(cp, model, optimizer, state, identity, raw)
            if load_checkpoint(cp, model, optimizer, identity)[0] != json.loads(
                json.dumps(state)
            ):
                raise RuntimeError("Round trip failed")
            save(root / "trajectory.json", records)
            print(
                "CHECKPOINT",
                step,
                records[-1]["generated"],
                records[-1]["correct"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arm", choices=["fixed8", "vigor", "ca_vigor", "random_progressive"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--cap", type=int, default=256)
    p.add_argument("--validation", type=int, default=16, choices=range(1, 65))
    p.add_argument("--paired-blocks", action="store_true")
    run(p.parse_args())
