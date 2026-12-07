"""Fixed-eight transfer-free sanity check on a qualified boxed-answer task."""

import argparse
import json
from pathlib import Path
import random
import time

import torch
from math_verify import LatexExtractionConfig, parse, verify
from peft import get_peft_model, LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from fixed8 import group_advantages
from research.final_project.train import save, split
from research.requalification.caps import first_box
from research.requalification.optimize import optimize_collection
from smoke_fixed8 import Completion
from training_checkpoint import digest, load_checkpoint, save_checkpoint

MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"
REV = "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"


class ActionLogps:
    """Gather the sampled token when the next decode step reveals its ID."""

    def __init__(self):
        self.last = None
        self.actions = []

    def record(self, token):
        if self.last is not None:
            self.actions.append(
                self.last.gather(1, token)[:, 0] - self.last.logsumexp(-1)
            )

    def __call__(self, input_ids, scores):
        self.record(input_ids[:, -1:])
        self.last = scores.float()
        return scores


def run(data, output, cap, seed=951, hard=False):
    rows, _ = split(data)
    # Training-subset sanity check has no held-out endpoint.
    if hard:
        steps = {}
        for line in data.read_text().splitlines():
            row = json.loads(line)
            steps[" ".join(row["question"].split())] = row["answer"].count("<<")
        rows = [r for r in rows if steps[r[1]] >= 6]
    random.Random(seed).shuffle(rows)
    rows = rows[:8]
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "responses.jsonl"
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.float32, attn_implementation="sdpa"
    ).cuda()
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
        ),
    ).eval()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=0
    )
    identity = dict(
        source=digest(Path(__file__)),
        optimizer_source=digest(Path(__file__).with_name("optimize.py")),
        revision=REV,
        data=digest(data),
        seed=seed,
        cap=cap,
        hard=hard,
        questions=[r[0] for r in rows],
    )
    cfg = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        num_return_sequences=8,
        max_new_tokens=cap,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    eos = cfg.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)

    def logps(policy, prompt, draw):
        ids = torch.cat([prompt, draw.ids])[None, :-1]
        logits = (
            policy(ids, use_cache=False, logits_to_keep=len(draw.ids)).logits[0].float()
        )
        return logits.gather(1, draw.ids[:, None])[:, 0] - logits.logsumexp(-1)

    def expression(box):
        return (
            parse(
                "$" + box + "$",
                extraction_config=[LatexExtractionConfig()],
                fallback_mode="no_fallback",
            )
            if box
            else []
        )

    state = dict(
        step=0, ledger=dict(pending=None, generated=0), optimized=0, records=[]
    )
    checkpoints = sorted(output.glob("collection-[0-9]*"))
    if checkpoints:
        cp = checkpoints[-1]
        if (
            digest(raw)
            != json.loads((cp / "manifest.json").read_text())["rollout_sha256"]
        ):
            raise ValueError("Response prefix differs from checkpoint")
        state, _ = load_checkpoint(cp, model, optimizer, identity)
    elif raw.exists():
        raise ValueError("Uncommitted rollout prefix")
    with raw.open("a") as log:
        # Collection 8 is a post-training evaluation on the same questions.
        for collection in range(state["step"], 9):
            start = time.monotonic()
            groups, rewards = [], []
            tokens = inputs = unparseable = truncated = 0
            reference_kl = 0.0
            with torch.no_grad():
                for slot, (key, q, gold) in enumerate(rows):
                    chat = [
                        dict(
                            role="system",
                            content=r"Please reason step by step, and put your final answer within \boxed{}.",
                        ),
                        dict(role="user", content=q),
                    ]
                    prompt = tok.apply_chat_template(
                        chat, add_generation_prompt=True, return_tensors="pt"
                    ).to(model.device)
                    # Every collection uses fresh draws on the same training questions.
                    torch.manual_seed(seed + 1000 * collection + slot)
                    history = ActionLogps()
                    sequences = model.generate(
                        prompt,
                        attention_mask=torch.ones_like(prompt),
                        generation_config=cfg,
                        logits_processor=[history],
                    )
                    gen = sequences[:, prompt.shape[1] :]
                    history.record(gen[:, -1:])
                    old = torch.stack(history.actions, dim=1)
                    del history
                    draws, labels = [], []
                    target = expression(r"\boxed{" + gold.replace(",", "") + "}")
                    for index, seq in enumerate(gen.tolist()):
                        end = next(
                            (j + 1 for j, t in enumerate(seq) if t in stops), None
                        )
                        ids = gen[index, :end]
                        text = tok.decode(ids, skip_special_tokens=True)
                        prediction = expression(first_box(text))
                        label = int(bool(prediction and verify(target, prediction)))
                        unparseable += not prediction
                        truncated += end is None
                        draw = Completion(ids, old[index, :end], text, end is None)
                        with model.disable_adapter():
                            delta = logps(model, prompt[0], draw) - draw.old_logps
                            reference_kl += (torch.expm1(delta) - delta).sum().item()
                        log.write(
                            json.dumps(
                                dict(
                                    collection=collection,
                                    key=key,
                                    draw=index,
                                    ids=ids.tolist(),
                                    text=text,
                                    gold=gold,
                                    reward=label,
                                    eos=end is not None,
                                )
                            )
                            + "\n"
                        )
                        draws.append(draw)
                        labels.append(label)
                        tokens += ids.numel()
                    log.flush()
                    inputs += 8 * prompt.numel()
                    rewards.append(labels)
                    groups.append((prompt[0], draws, group_advantages(labels)))
            record = dict(
                collection=collection,
                preceding_updates=collection * 4,
                pass1=sum(map(sum, rewards)) / 64,
                question_rewards=rewards,
                logical_prompt_tokens=inputs,
                generated=tokens,
                mixed=sum(0 < sum(g) < 8 for g in rewards),
                fixed_reference_kl=reference_kl / tokens,
                truncated=truncated,
                unparseable=unparseable,
            )
            if collection == 0 and (
                record["mixed"] < 2 or unparseable > 6 or truncated > 6
            ):
                record.update(
                    seconds=time.monotonic() - start,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                )
                save(output / "screen_stop.json", record)
                print("SCREEN_STOP", record, flush=True)
                break
            if collection < 8:
                result = optimize_collection(
                    model,
                    optimizer,
                    groups,
                    prompts_per_minibatch=4,
                    epochs=2,
                    seed=seed + collection,
                    response_logps=logps,
                )
                record["ppo"] = result
                state["optimized"] += result["optimized"]
                state["ledger"]["generated"] += tokens
            record.update(
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            state["records"].append(record)
            state["step"] = collection + 1
            save_checkpoint(
                output / f"collection-{collection + 1:02}",
                model,
                optimizer,
                state,
                identity,
                raw,
            )
            save(output / "trajectory.json", state)
            print("CHECKPOINT", collection + 1, record["pass1"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cap", required=True, type=int, choices=[256, 512, 1024])
    p.add_argument("--hard", action="store_true")
    run(**vars(p.parse_args()))
