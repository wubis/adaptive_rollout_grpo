"""Registered progressive allocation with the unchanged DEV-016 one-action learner."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import monotonic, time

import torch

from fixed8 import group_advantages
from learning_controls import identity, save, sha
from memory_checkpointing import enable
from methods.allocation_bridge import ObservedBlock
from methods.vigor_allocation import (
    RoundPlan,
    VigorUpdate,
    collect_selective_third_update,
    collect_vigor_update,
)
from research import dev016_control as shared
from research.dev018_data import question_id
from research.run_dev017 import Accounting, publish
from training_checkpoint import save_checkpoint
from warmup_fixed8 import Backend


TASK = "product-tens-v1"
ARMS = ("fixed8", "vigor", "selective_third")
SEEDS = (401, 419, 443, 461, 487, 503)
GENERATION_SCHEME = "dev018-generation-v1"
UPDATES = 48
PROMPTS = 8
TRAINING_PER_UPDATE = 64
MILESTONES = (0, 12, 24, 48)


def seed_for(seed, step, slot, phase, block):
    """Arm-independent coordinates; every arm shares the initial count-two call."""
    if (any(type(n) is not int or n < 0 for n in (seed, step, slot, block))
            or not isinstance(phase, str) or not phase):
        raise ValueError("Nonnegative integer coordinates and a phase required")
    text = f"{GENERATION_SCHEME}:{seed}:{step}:{slot}:{phase}:{block}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) % (2**63)


def collect_fixed_update(slots, collect, accounting, on_round, *, cap):
    """Retain the common two-draw prefix, then acquire six more at every slot."""
    if slots != PROMPTS or cap != 1:
        raise ValueError("Registered fixed baseline requires eight one-action groups")
    accounting.admit_update(TRAINING_PER_UPDATE, cap)
    active = tuple(range(slots))
    answers, labels = [[] for _ in active], [[] for _ in active]
    prompts = [None] * slots
    plans = []
    spent = 0
    for index, draws in enumerate((2, 6)):
        plan = RoundPlan(index, active, draws, tuple(map(tuple, labels)), None)
        on_round(plan)
        plans.append(plan)
        phase = "initial-probe" if index == 0 else "fixed-extension"
        for slot in active:
            for block, start in enumerate(range(0, draws, 4)):
                count = min(4, draws - start)
                accounting.reserve(slot, phase, count, cap)
                result = collect(slot, phase, block, count)
                if (not isinstance(result, ObservedBlock) or len(result.lengths) != count
                        or any(type(n) is not int or n != 1 for n in result.lengths)):
                    raise ValueError("Invalid sampled lengths; reservation stays open")
                accounting.settle(tuple(result.lengths))
                spent += sum(result.lengths)
                if (len(result.completions) != count or len(result.rewards) != count
                        or any(type(r) is not int or r not in (0, 1) for r in result.rewards)):
                    raise ValueError("Invalid scored block; generated tokens remain charged")
                if index == 0:
                    prompts[slot] = result.prompt
                elif result.prompt != prompts[slot]:
                    raise ValueError("Collector changed prompt identity within a slot")
                answers[slot].extend(result.completions)
                labels[slot].extend(result.rewards)
    groups = tuple((prompt, tuple(responses), group_advantages(rewards, group_size=len(rewards)))
                   for prompt, responses, rewards in zip(prompts, answers, labels, strict=True))
    if any(len(row) != 8 for row in labels) or spent != TRAINING_PER_UPDATE:
        raise AssertionError("Fixed-eight response budget changed")
    return VigorUpdate(groups, tuple(map(tuple, labels)), spent, tuple(plans), ())


def train(model, tokenizer, optimizer, rows, digits, seed, step, arm, ledger, log,
          evaluation_obligation=0):
    """One frozen behavior batch, all acquired groups, one unchanged learner step."""
    if (arm not in ARMS or len(rows) != PROMPTS or type(step) is not int
            or not 1 <= step <= UPDATES):
        raise ValueError("Registered arm, eight prompts and in-horizon update required")
    start = monotonic()
    before = ledger.state["generated"]
    with torch.no_grad():
        model.eval()
        behavior, lengths = shared.batch_logits(model, tokenizer, rows, TASK)
        accounting = Accounting(ledger, lengths, evaluation_obligation)
        # Admission occurs in the collector before any random draw. The physical
        # forward has already happened and is charged even if admission fails.
        ledger.state["shared_input"] += sum(lengths)
        save(ledger.path, ledger.state)

        def collect(slot, phase, block, count):
            if phase == "vigor-round-1":
                if block != 0 or count != 2:
                    raise ValueError("Initial progressive round changed")
                phase = "initial-probe"
            if phase == "initial-probe" and (block != 0 or count != 2):
                raise ValueError("Common initial probe must be exactly two responses")
            gen_seed = seed_for(seed, step, slot, phase, block)
            ids = shared.draw(behavior[slot:slot + 1], [count],
                              torch.Generator(device=model.device).manual_seed(gen_seed))[0]
            old = behavior[slot, ids]
            rewards = (ids == shared.gold_token(rows[slot], digits, TASK)).long().tolist()
            print(json.dumps(dict(role="training", step=step, slot=slot, row=rows[slot],
                  phase=phase, block=block, seed=gen_seed, tokens=ids.tolist(), rewards=rewards)),
                  file=log, flush=True)
            completions = tuple((int(token), saved) for token, saved in zip(ids.tolist(), old))
            return ObservedBlock(tuple(rows[slot]), completions, tuple(rewards), (1,) * count)

        def on_round(plan):
            print(json.dumps(dict(role="round", step=step, arm=arm, **plan.as_dict())),
                  file=log, flush=True)

        if arm == "fixed8":
            acquired = collect_fixed_update(len(rows), collect, accounting, on_round, cap=1)
        elif arm == "vigor":
            acquired = collect_vigor_update(len(rows), collect, accounting, on_round,
                                            cap=1, seed=seed, step=step)
        else:
            acquired = collect_selective_third_update(len(rows), collect, accounting, on_round,
                                                      cap=1, seed=seed, step=step)
        if (accounting.remaining or acquired.generated_tokens != TRAINING_PER_UPDATE
                or len(acquired.groups) != PROMPTS):
            raise ValueError("Incomplete registered one-action update")
        ids = [torch.tensor([c[0] for c in group], device=model.device)
               for _, group, _ in acquired.groups]
        old = [torch.stack([c[1] for c in group]) for _, group, _ in acquired.groups]
        rewards = [list(r) for r in acquired.rewards]
        for slot, ((prompt, group, _), tokens) in enumerate(zip(acquired.groups, ids, strict=True)):
            if prompt != tuple(rows[slot]) or len(group) != len(tokens):
                raise ValueError("Sampler changed slot identity")
            if rewards[slot] != (tokens == shared.gold_token(rows[slot], digits, TASK)).long().tolist():
                raise ValueError("Finalized reward/response mismatch")
        decision = dict(final_counts=list(acquired.final_counts),
                        rounds=[plan.as_dict() for plan in acquired.rounds],
                        selections=[selection.as_dict() for selection in acquired.selections],
                        third_probe_slots=list(acquired.third_probe_slots))
        print(json.dumps(dict(role="decision", step=step, arm=arm, **decision)), file=log, flush=True)
    generation_seconds = monotonic() - start
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logps, _ = shared.batch_logits(model, tokenizer, rows, TASK)
    loss, error, clipped = shared.objective(logps, ids, old, rewards)
    loss.backward()
    gradients = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    norm = torch.stack(gradients).norm().item()
    mixed = sum(len(set(r)) > 1 for r in rewards)
    if not math.isfinite(norm) or (mixed and not norm):
        raise RuntimeError("Invalid mixed-group gradient")
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Nonfinite trainable parameter")
    model.eval()
    generated = ledger.state["generated"] - before
    if generated != acquired.generated_tokens:
        raise ValueError("Generated token ledger differs from acquired responses")
    return dict(step=step, **decision, rewards=rewards, generated=generated, optimized=generated,
                mixed=mixed, gradient=norm, loss=loss.item(), max_logprob_error=error,
                clipped=clipped, generation_seconds=generation_seconds,
                update_seconds=monotonic() - start - generation_seconds,
                prompt_ids=[question_id(r) for r in rows])


def check_deadline():
    deadline = float(os.environ.get("DEV018_DEADLINE", "0"))
    if not deadline or time() >= deadline:
        raise TimeoutError("Registered execution deadline ended")


def check_peak(spec):
    """Enforce the registered allocation ceiling at every optimizer boundary."""
    maximum = spec["resource_envelope"]["max_peak_gib"]
    if (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum) or not 0 < maximum <= 13.5):
        raise ValueError("Missing or excessive registered peak-memory ceiling")
    peak = torch.cuda.max_memory_allocated()
    if peak >= maximum * 2**30:
        raise RuntimeError("Registered peak-memory ceiling reached")
    return peak


def validate_settings(spec):
    seeds = spec.get("seeds", spec.get("proposed_seeds"))
    if (tuple(spec["arms"]) != ARMS or tuple(seeds or ()) != SEEDS
            or spec["updates"] != UPDATES or spec["prompts_per_update"] != PROMPTS
            or spec["total_responses_per_update"] != TRAINING_PER_UPDATE
            or tuple(spec["evaluation_training_token_checkpoints"]) != (0, 768, 1536, 3072)
            or spec["same_learner"]["answer_cap"] != 1
            or spec["evaluation_draws_per_prompt"] != 8
            or shared.CFG["evaluation_draws"] != 8):
        raise ValueError("Registered DEV-018 horizon or learner dimensions changed")


def trajectory(root, spec, data, proof, seed, arm, *, preflight=False):
    validate_settings(spec)
    if ((preflight and (seed != 389 or arm != "selective_third"))
            or (not preflight and (seed not in SEEDS or arm not in ARMS))):
        raise ValueError("Unregistered trajectory coordinates")
    root.mkdir(parents=True, exist_ok=False)
    check_deadline()
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    backend = Backend()
    model, tokenizer = backend.load(seed)
    enable(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    digits = shared.digit_tokens(tokenizer)
    optimizer = backend.optimizer(model, {"profile": {"learning_rate": spec["same_learner"]["optimizer"]["lr"]}})
    if (optimizer.defaults["betas"] != (.9, .999) or optimizer.defaults["eps"] != 1e-8
            or optimizer.defaults["weight_decay"] or optimizer.defaults["foreach"] is not False):
        raise ValueError("Shared optimizer defaults differ from registration")
    order = list(data["preflight"] if preflight else data["train"])
    random.Random(seed).shuffle(order)
    evaluation = data["preflight"] if preflight else data["evaluation"]
    steps = 1 if preflight else UPDATES
    milestones = [0, 1] if preflight else list(MILESTONES)
    if len(order) != (16 if preflight else 384) or len(evaluation) != (16 if preflight else 96):
        raise ValueError("Registered population size changed")
    limit = steps * TRAINING_PER_UPDATE + len(milestones) * len(evaluation) * 9
    ledger = shared.Ledger(root, limit)
    identities = dict(**proof, seed=seed, arm=arm, preflight=preflight)
    initial = identity(model)
    updates, curve = [], []
    base = None
    log_path = root / "draws.jsonl"
    with log_path.open("x") as log:
        for step in range(steps + 1):
            check_deadline()
            if step:
                obligation = sum(n >= step for n in milestones) * len(evaluation) * 9
                updates.append(train(model, tokenizer, optimizer, order[(step - 1) * 8:step * 8],
                                     digits, seed, step, arm, ledger, log, obligation))
            if step in milestones:
                with torch.no_grad():
                    point, initial_logps = shared.evaluate(model, tokenizer, evaluation, digits, seed,
                                                          ledger, log, step, base, TASK)
                if base is None:
                    base = initial_logps
                curve.append(point)
            check_peak(spec)
            log.flush()
            state = dict(step=step, next_step=step + 1, cursor=step * 8, ledger=dict(ledger.state),
                         updates=updates, curve=curve, draw_prefix_bytes=log_path.stat().st_size,
                         generation_scheme=GENERATION_SCHEME)
            save_checkpoint(root / f"step-{step:03d}", model, optimizer, state, identities, log_path)
            save(root.parent.parent / "progress.json", dict(seed=seed, arm=arm, preflight=preflight,
                 step=step, train_tokens=ledger.state["training"], generated=ledger.state["generated"]))
    if ledger.state["generated"] != limit or ledger.state["pending"] is not None:
        raise ValueError("Terminal ledger is incomplete")
    result = dict(**identities, initial_adapter=initial, final_adapter=identity(model), status="complete",
                  digit_ids=digits, train_order_ids=[question_id(r) for r in order],
                  evaluation_ids=[question_id(r) for r in evaluation], updates=updates, curve=curve,
                  ledger=dict(ledger.state), seconds=monotonic() - start,
                  peak_bytes=torch.cuda.max_memory_allocated(), runtime=backend.resources(),
                  milestones=milestones)
    save(root / "result.json", result)
    del optimizer, model, tokenizer, base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run(output, registration):
    from research.dev018_data import validate

    package = Path.cwd()
    registration = json.loads(registration.read_text())
    for name, digest in registration["files"].items():
        if sha(package / name) != digest:
            raise ValueError("Registered source/data changed: " + name)
    spec = json.loads(Path("research/dev018_protocol.json").read_text())
    if not spec["execution_authorized"] or spec["status"] != "execution_registered":
        raise ValueError("Execution registration is not authorized")
    validate_settings(spec)
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Registered T4 required")
    data = validate(json.loads(Path(spec["data"]["manifest"]).read_text()))
    proof = dict(protocol_sha256=sha("research/dev018_protocol.json"),
                 source_digest=registration["source_digest"], data_sha256=sha(spec["data"]["manifest"]))
    if proof != registration["proof"]:
        raise ValueError("Execution proof mismatch")
    output.mkdir(parents=True, exist_ok=False)
    completed = []
    try:
        preflight_root = output / "preflight" / "389-selective_third"
        preflight = trajectory(preflight_root, spec, data, proof, 389, "selective_third", preflight=True)
        publish(preflight_root, output / "archives", "preflight-389-selective_third", preflight["milestones"])
        if (not preflight["updates"][0]["mixed"]
                or preflight["initial_adapter"] == preflight["final_adapter"]):
            raise RuntimeError("Preflight reward contrast or parameter-change check failed")
        for index, seed in enumerate(SEEDS):
            rotation = index % len(ARMS)
            ordered = ARMS[rotation:] + ARMS[:rotation]
            for arm in ordered:
                check_deadline()
                root = output / "runs" / f"{seed}-{arm}"
                result = trajectory(root, spec, data, proof, seed, arm)
                publish(root, output / "archives", f"{seed}-{arm}", result["milestones"])
                completed.append(dict(seed=seed, arm=arm, seconds=result["seconds"]))
                save(output / "series-progress.json", dict(completed=completed))
                print("DEV018_COMPLETE", seed, arm, result["ledger"]["training"], flush=True)
        save(output / "series.json", dict(status="complete", completed=completed, **proof))
    except BaseException as error:
        save(output / "worker.failure.json", dict(type=type(error).__name__, message=str(error),
                                                completed=completed))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.registration)
