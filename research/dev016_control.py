"""Fixed-eight on-policy GRPO for a one-token arithmetic positive control."""

import argparse
import json
import math
import os
from pathlib import Path
from importlib.metadata import version
import random
import subprocess
from time import monotonic, time

import torch
from fixed8 import group_advantages
from learning_controls import identity, save, sha
from memory_checkpointing import enable
from research.dev016_task import digit_tokens, splits
from research.dev016_products import (
    PRODUCT_SPEC,
    SUM,
    gold_token,
    product_populations,
    prompt,
)
from training_checkpoint import save_checkpoint, load_checkpoint
from warmup_fixed8 import Backend

PROTOCOL = Path("research/dev016_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())
CFG, GATE = SPEC["control"], SPEC["gate"]


class Ledger:
    def __init__(self, root, limit):
        self.path = root / "ledger.json"
        self.state = dict(
            limit=limit,
            generated=0,
            logical_input=0,
            shared_input=0,
            training=0,
            evaluation=0,
            pending=None,
        )
        save(self.path, self.state)

    def reserve(self, role, counts, lengths):
        n = sum(counts)
        if (
            self.state["pending"] is not None
            or any(c <= 0 for c in counts)
            or self.state["generated"] + n > self.state["limit"]
        ):
            raise RuntimeError("Outstanding or excessive reservation")
        self.state["pending"] = dict(
            role=role,
            n=n,
            logical=sum(c * l for c, l in zip(counts, lengths, strict=True)),
            shared=sum(lengths),
        )
        save(self.path, self.state)

    def finish(self):
        p = self.state["pending"]
        self.state["generated"] += p["n"]
        self.state[p["role"]] += p["n"]
        self.state["logical_input"] += p["logical"]
        self.state["shared_input"] += p["shared"]
        self.state["pending"] = None
        save(self.path, self.state)


def restore_boundary(checkpoint, model, optimizer, identities, draws, ledger):
    """Restore a saved optimizer boundary only while its complete spend and log prefix match."""
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    saved = json.loads((checkpoint / "state.json").read_text())
    current = json.loads(ledger.path.read_text())
    if current.get("pending") is not None or current != saved["ledger"]:
        raise ValueError("Live ledger advanced beyond this checkpoint")
    if sha(draws) != manifest["rollout_sha256"]:
        raise ValueError("Draw prefix differs from this checkpoint")
    state, manifest = load_checkpoint(checkpoint, model, optimizer, identities)
    ledger.state = current
    return state, manifest


def batch_logits(model, tokenizer, rows, task=SUM):
    encoded = tokenizer(
        [prompt(row, task) for row in rows], padding=True, return_tensors="pt"
    ).to(model.device)
    # Physical last column always corresponds to the last nonpadding prompt token.
    mask = encoded.attention_mask
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    logits = model(
        **encoded, position_ids=positions, use_cache=False, logits_to_keep=1
    ).logits[:, 0]
    return logits.log_softmax(dim=-1), mask.sum(dim=1).tolist()


def draw(logps, counts, generator):
    if len(logps) != len(counts) or any(type(c) is not int or c < 1 for c in counts):
        raise ValueError("One positive count required per prompt")
    return [
        torch.multinomial(row.exp(), c, replacement=True, generator=generator)
        for row, c in zip(logps, counts, strict=True)
    ]


def objective(logps, tokens, old, rewards):
    if not len(logps) == len(tokens) == len(old) == len(rewards) or not len(logps):
        raise ValueError("Unmatched groups")
    losses = []
    max_error = clipped = 0
    for row, ids, saved, labels in zip(logps, tokens, old, rewards, strict=True):
        if len(ids) != len(saved) or len(ids) != len(labels):
            raise ValueError("Incomplete response group")
        adv = row.new_tensor(group_advantages(labels, group_size=len(ids)))
        lr = row[ids] - saved
        error = lr.detach().abs().max().item()
        if not math.isfinite(error) or error > GATE["max_logprob_error"]:
            raise ValueError("Nonfinite or inconsistent behavior log probability")
        max_error = max(max_error, error)
        ratio = lr.exp()
        bound = ratio.clamp(0.8, 1.2)
        clipped += int((bound != ratio.detach()).sum())
        losses.append(-torch.minimum(ratio * adv, bound * adv).mean())
    return torch.stack(losses).mean(), max_error, clipped


def train(model, tok, opt, rows, digits, seed, step, ledger, log, task=SUM):
    start = monotonic()
    counts = [CFG["group_size"]] * len(rows)
    with torch.no_grad():
        model.eval()
        behavior, lengths = batch_logits(model, tok, rows, task)
        ledger.reserve("training", counts, lengths)
        ids = draw(
            behavior,
            counts,
            torch.Generator(device=model.device).manual_seed(seed * 10000 + step),
        )
        old = [p[t] for p, t in zip(behavior, ids, strict=True)]
        rewards = [
            (t == gold_token(row, digits, task)).long().tolist()
            for row, t in zip(rows, ids, strict=True)
        ]
        print(
            json.dumps(
                dict(
                    step=step,
                    rows=rows,
                    tokens=[t.tolist() for t in ids],
                    rewards=rewards,
                )
            ),
            file=log,
            flush=True,
        )
        ledger.finish()
    model.train()
    opt.zero_grad(set_to_none=True)
    logps, _ = batch_logits(model, tok, rows, task)
    loss, error, clipped = objective(logps, ids, old, rewards)
    loss.backward()
    gradients = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    norm = torch.stack(gradients).norm().item()
    mixed = sum(len(set(g)) > 1 for g in rewards)
    if not math.isfinite(norm) or (mixed and not norm):
        raise RuntimeError("Invalid mixed-group gradient")
    opt.step()
    if not all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Nonfinite trainable parameter")
    model.eval()
    return dict(
        step=step,
        mixed=mixed,
        gradient=norm,
        max_logprob_error=error,
        clipped=clipped,
        correct=sum(map(sum, rewards)),
        loss=loss.item(),
        seconds=monotonic() - start,
    )


def pass_at_k(n, correct, k):
    return 1 - math.comb(n - correct, k) / math.comb(n, k)


@torch.no_grad()
def evaluate(model, tok, rows, digits, seed, ledger, log, step, base, task=SUM):
    cells = []
    initial = []
    k = CFG["evaluation_draws"]
    for offset in range(0, len(rows), 8):
        batch = rows[offset : offset + 8]
        lp, lengths = batch_logits(model, tok, batch, task)
        ledger.reserve("evaluation", [k + 1] * len(batch), lengths)
        gen = torch.Generator(device=model.device).manual_seed(
            9100000 + seed * 100 + offset
        )
        draws = draw(lp, [k] * len(batch), gen)
        for j, (row, answers) in enumerate(zip(batch, draws, strict=True)):
            current = lp[j].double().log_softmax(dim=-1)
            if base is None:
                initial.append(current.cpu())
            anchor = current if base is None else base[offset + j].to(current.device)
            correct = gold_token(row, digits, task)
            count = int((answers == correct).sum())
            greedy = current.argmax().item()
            digit_mass = current[digits].logsumexp(dim=0)
            cells.append(
                dict(
                    expected=current[correct].exp().item(),
                    sampled=count / k,
                    digit_mass=digit_mass.exp().item(),
                    conditional_digit_accuracy=(current[correct] - digit_mass)
                    .exp()
                    .item(),
                    greedy=int(greedy == correct),
                    pass4=pass_at_k(k, count, 4),
                    valid=sum(t in digits for t in answers.tolist()) / k,
                    kl=(current.exp() * (current - anchor)).sum().item(),
                    reference_logp=current[correct].item(),
                )
            )
            print(
                json.dumps(
                    dict(
                        evaluation=step, row=row, tokens=answers.tolist(), greedy=greedy
                    )
                ),
                file=log,
            )
        log.flush()
        ledger.finish()
    return dict(
        step=step,
        train_tokens=ledger.state["training"],
        **{key: sum(c[key] for c in cells) / len(cells) for key in cells[0]},
        cells=cells,
    ), initial


def trajectory(root, role, seed, rate, sets, *, preflight=False, task=SUM):
    root.mkdir()
    start = monotonic()
    model, tok = Backend().load(seed)
    enable(model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    digits = digit_tokens(tok)
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=rate,
        weight_decay=0,
        foreach=False,
    )
    order = sets["preflight"][:] if preflight else sets["train"][:]
    random.Random(seed).shuffle(order)
    rows = sets[role]
    milestones = [0, 1] if preflight else CFG["evaluate_at"]
    n = CFG["prompts_per_step"]
    limit = milestones[-1] * n * CFG["group_size"] + len(milestones) * len(rows) * (
        CFG["evaluation_draws"] + 1
    )
    ledger = Ledger(root, limit)
    path = root / "draws.jsonl"
    identities = dict(
        spec=sha(PROTOCOL),
        task=sha("research/dev016_task.py"),
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        role=role,
        seed=seed,
        rate=rate,
    )
    if task != SUM:
        identities.update(
            task_name=task,
            product_spec=sha("research/dev016_product_protocol.json"),
            task=sha("research/dev016_products.py"),
        )
    updates, curve = [], []
    base = None
    torch.cuda.reset_peak_memory_stats()
    init = identity(model)
    with path.open("x") as log:
        for step in range(milestones[-1] + 1):
            if step:
                updates.append(
                    train(
                        model,
                        tok,
                        opt,
                        order[(step - 1) * n : step * n],
                        digits,
                        seed,
                        step,
                        ledger,
                        log,
                        task,
                    )
                )
            if step in milestones:
                point, initial = evaluate(
                    model, tok, rows, digits, seed, ledger, log, step, base, task
                )
                if base is None:
                    base = initial
                curve.append(point)
                cp = root / f"step-{step:03d}"
                state = dict(
                    step=step, ledger=dict(ledger.state), updates=updates, curve=curve
                )
                save_checkpoint(cp, model, opt, state, identities, path)
                if preflight and step:
                    before = identity(model)
                    with torch.no_grad():
                        next(p for p in model.parameters() if p.requires_grad).zero_()
                    loaded, manifest = restore_boundary(
                        cp, model, opt, identities, path, ledger
                    )
                    if (
                        before != identity(model)
                        or before == init
                        or loaded != state
                        or manifest["rollout_sha256"] != sha(path)
                    ):
                        raise ValueError("Checkpoint restoration failed")
                print(role, seed, rate, step, flush=True)
    if ledger.state["generated"] != limit:
        raise ValueError("Incomplete ledger")
    result = dict(
        **identities,
        initial_adapter=init,
        final_adapter=identity(model),
        updates=updates,
        curve=curve,
        seconds=monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        ledger=ledger.state,
        digit_ids=digits,
        gpu=torch.cuda.get_device_name(),
        packages={
            k: version(k) for k in ("torch", "transformers", "peft", "math-verify")
        },
    )
    save(root / "result.json", result)
    return result


def gain(run, key):
    return run["curve"][-1][key] - run["curve"][0][key]


def qualify_product(out):
    model, tok = Backend().load(PRODUCT_SPEC["seeds"]["preflight"])
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    digits = digit_tokens(tok)
    populations = product_populations(CFG)
    lo, hi = GATE["initial_expected_accuracy"]
    for task in PRODUCT_SPEC["candidates_in_order"]:
        root = out / ("qualification-" + task)
        root.mkdir()
        start = monotonic()
        rows = populations[task]["preflight"]
        ledger = Ledger(root, len(rows) * (1 + CFG["evaluation_draws"]))
        with (root / "draws.jsonl").open("x") as log:
            point, _ = evaluate(
                model, tok, rows, digits, 199, ledger, log, 0, None, task
            )
        eligible = lo <= point["expected"] <= hi
        save(
            root / "qualification.json",
            dict(
                task=task,
                point=point,
                eligible=eligible,
                digit_ids=digits,
                ledger=ledger.state,
                seconds=monotonic() - start,
            ),
        )
        if eligible:
            return task, populations[task]
    return None, None


def run(out, product=False):
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Registered T4 required")
    out.mkdir(parents=True, exist_ok=False)
    task = SUM
    sets = splits(CFG)
    if product:
        if sha(PROTOCOL) != PRODUCT_SPEC["parent_protocol_sha256"]:
            raise RuntimeError("Registered parent protocol differs")
        task, sets = qualify_product(out)
        if task is None:
            save(
                out / "decision.json",
                dict(
                    status="stopped",
                    reason="Both product endpoints outside registered range",
                ),
            )
            return
    pre = trajectory(
        out / "preflight", "preflight", 199, 1e-4, sets, preflight=True, task=task
    )
    lo, hi = GATE["initial_expected_accuracy"]

    def stop(reason):
        save(out / "decision.json", dict(status="stopped", reason=reason))

    if not lo <= pre["curve"][0]["expected"] <= hi:
        return stop("Preflight endpoint outside registered range")
    if (
        pre["peak_bytes"] >= SPEC["resource"]["max_peak_gib"] * 2**30
        or not pre["updates"][0]["mixed"]
    ):
        return stop("Preflight memory or gradient gate")
    # Charge five full model loads and checkpoint/evaluation allowance in addition
    # to the measured update time. The host enforces the hard assignment limit.
    projected = 5 * (
        pre["seconds"] * 2 + CFG["steps"] * pre["updates"][0]["seconds"] * 1.5
    )
    if time() + projected >= float(os.environ["DEV016_DEADLINE"]):
        return stop("Preflight projection exceeds remaining assignment time")
    runs = [
        trajectory(
            out / f"screen-{rate:g}",
            "screen",
            CFG["screen_seed"],
            rate,
            sets,
            task=task,
        )
        for rate in CFG["rates"]
    ]
    best = max(runs, key=lambda r: (gain(r, "expected"), -r["rate"]))
    if gain(best, "expected") < GATE["screen_min_gain"]:
        return stop("No rate reached the screening gain")
    save(out / "selection.json", dict(rate=best["rate"], steps=CFG["steps"]))
    reps = [
        trajectory(
            out / f"rep-{seed}", "replication", seed, best["rate"], sets, task=task
        )
        for seed in CFG["replication_seeds"]
    ]
    passed = all(
        lo <= r["curve"][0]["expected"] <= hi
        and gain(r, "expected") >= GATE["replication_min_gain"]
        and gain(r, "sampled") > 0
        and gain(r, "greedy") >= -GATE["max_greedy_loss"]
        and r["curve"][-1]["kl"] >= GATE["min_kl_nats"]
        and r["seconds"] * 9 <= 3 * 3600
        and r["peak_bytes"] < SPEC["resource"]["max_peak_gib"] * 2**30
        for r in reps
    )
    save(
        out / "decision.json",
        dict(status="complete", learning_gate=passed, rate=best["rate"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--product", action="store_true")
    args = p.parse_args()
    run(args.out, args.product)
