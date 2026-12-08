"""One arm of the direct, long-form comparison, resumed at collection boundaries."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from memory_checkpointing import enable
from methods.allocation_bridge import ObservedBlock
from methods.vigor import collect_update
from research.comparison.task import (
    DATA,
    GSM,
    MODEL,
    MODEL_REV,
    REV,
    grade,
    grade_gsm,
    population,
)
from research.final_project.train import Ledger
from research.requalification.evaluate import chat, evaluate
from research.requalification.optimize import optimize_collection
from research.requalification.overfit import ActionLogps
from smoke_fixed8 import Completion
from training_checkpoint import digest, load_checkpoint, save_checkpoint


def stream_seed(seed, collection, slot, offset):
    key = f"{seed}/{collection}/{slot}/{offset}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def response_logps(model, prompt, draw):
    ids = torch.cat([prompt, draw.ids])[None, :-1]
    logits = model(ids, use_cache=False, logits_to_keep=len(draw.ids)).logits[0].float()
    return logits.gather(1, draw.ids[:, None])[:, 0] - logits.logsumexp(-1)


def run(args):
    rows = population(args.dataset_revision, args.dataset)
    grader = grade_gsm if args.dataset == GSM else grade
    panel = [r[:3] for r in rows[16:80]]
    train = rows[80:]
    random.Random(args.seed).shuffle(train)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "responses.jsonl"
    identity = {
        k: v
        for k, v in vars(args).items()
        if k not in ("output", "stop_after", "eval_initial")
    }
    identity["panel"] = [r[0] for r in panel]
    identity["training"] = [r[0] for r in train]
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(
        args.model, revision=args.model_revision, padding_side="left"
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.model_revision,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).cuda()
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=args.rank,
            lora_alpha=args.alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
        ),
    ).eval()
    enable(model)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0
    )
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    cfg = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        num_return_sequences=2,
        max_new_tokens=args.cap,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    # Allow exactly one bracketing collection beyond the last reporting budget.
    ledger = Ledger(root / "ledger.json", args.budget + 8 * args.batch * args.cap)
    state = dict(step=0, records=[], evaluations=[])
    checkpoints = sorted(root.glob("cp-[0-9][0-9][0-9][0-9]"))
    if checkpoints:
        state, manifest = load_checkpoint(checkpoints[-1], model, opt, identity)
        if ledger.state != state["ledger"] or digest(raw) != manifest["rollout_sha256"]:
            raise ValueError("Resume requires the matching rollout and ledger prefix")
    elif raw.exists() or ledger.path.exists():
        raise ValueError("Uncommitted run prefix")

    def evaluation(step):
        with (root / f"eval-{step:04}.jsonl").open("x") as log:
            result = evaluate(
                model,
                tok,
                panel,
                args.cap,
                args.seed,
                step,
                log,
                grader=grader,
                samples=2,
            )
        state["evaluations"].append(result)

    if not checkpoints and args.eval_initial:
        evaluation(0)
    while ledger.state["generated"] < args.budget and state["step"] < args.stop_after:
        step = state["step"]
        batch = train[step * args.batch : (step + 1) * args.batch]
        if len(batch) != args.batch:
            raise ValueError("Insufficient distinct training prompts")
        prompts = [
            tok.apply_chat_template(
                chat(q), add_generation_prompt=True, return_tensors="pt"
            ).cuda()
            for _, q, _, _ in batch
        ]
        start = time.monotonic()
        rounds = []
        reference_kl = 0.0
        with raw.open("a", buffering=1) as log:

            @torch.no_grad()
            def collect(slot, rnd, offset, count):
                nonlocal reference_kl
                absolute = (0, 2, 6, 14)[rnd] + offset
                prompt = prompts[slot]
                torch.manual_seed(stream_seed(args.seed, step, slot, absolute))
                history = ActionLogps()
                seq = model.generate(
                    prompt,
                    attention_mask=torch.ones_like(prompt),
                    generation_config=cfg,
                    logits_processor=[history],
                )[:, prompt.shape[1] :]
                history.record(seq[:, -1:])
                old = torch.stack(history.actions, dim=1)
                draws, rewards, lengths = [], [], []
                key, _, gold, _ = batch[slot]
                for i, tokens in enumerate(seq.tolist()):
                    end = next(
                        (j + 1 for j, t in enumerate(tokens) if t in stops), None
                    )
                    ids = seq[i, :end]
                    text = tok.decode(ids, skip_special_tokens=True)
                    label, missing = grader(gold, text)
                    draw = Completion(ids, old[i, :end], text, end is None)
                    with model.disable_adapter():
                        delta = response_logps(model, prompt[0], draw) - draw.old_logps
                        reference_kl += (torch.expm1(delta) - delta).sum().item()
                    draws.append(draw)
                    rewards.append(label)
                    lengths.append(len(ids))
                    log.write(
                        json.dumps(
                            dict(
                                step=step,
                                slot=slot,
                                key=key,
                                draw=absolute + i,
                                reward=label,
                                missing=missing,
                                capped=end is None,
                                gold=gold,
                                ids=ids.tolist(),
                                length=len(ids),
                                text=text,
                            )
                        )
                        + "\n"
                    )
                return ObservedBlock(
                    prompt[0], tuple(draws), tuple(rewards), tuple(lengths)
                )

            groups = collect_update(
                args.arm,
                args.batch,
                args.cap,
                ledger,
                collect,
                rounds.append,
                selection_seed=stream_seed(args.seed, step, -1, 0),
                paired_blocks=True,
            )
        model.train()
        ppo = optimize_collection(
            model,
            opt,
            groups,
            prompts_per_minibatch=args.minibatch,
            epochs=args.epochs,
            seed=args.seed + step,
            response_logps=response_logps,
        )
        model.eval()
        if not any(m["parameter_abs_change"] > 0 for m in ppo["updates"]):
            raise RuntimeError("No measured policy movement")
        state["step"] += 1
        state["records"].append(
            dict(
                ppo=ppo,
                rounds=rounds,
                generated=ledger.state["generated"],
                seconds=time.monotonic() - start,
                reference_kl=reference_kl / ppo["generated"],
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
        )
        if state["step"] in args.eval_steps or ledger.state["generated"] >= args.budget:
            evaluation(state["step"])
        state["ledger"] = ledger.state.copy()
        save_checkpoint(
            root / f"cp-{state['step']:04}", model, opt, state, identity, raw
        )
        print(
            "COMPLETE_COLLECTION",
            args.arm,
            state["step"],
            ledger.state["generated"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument(
        "--arm",
        required=True,
        choices=["fixed8", "random_progressive", "vigor", "ca_vigor"],
    )
    p.add_argument("--model", default=MODEL)
    p.add_argument("--model-revision", default=MODEL_REV)
    p.add_argument("--dataset", choices=[DATA, GSM], default=DATA)
    p.add_argument("--dataset-revision", default=REV)
    for name, default in (
        ("seed", 961),
        ("cap", 2048),
        ("batch", 16),
        ("rank", 16),
        ("alpha", 32),
        ("epochs", 2),
        ("minibatch", 8),
        ("stop-after", 10000),
    ):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--budget", required=True, type=int)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--eval-steps", type=int, nargs="*", default=[1, 2])
    p.add_argument("--eval-initial", action="store_true")
    run(p.parse_args())
