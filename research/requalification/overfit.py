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
from research.requalification.evaluate import chat, evaluate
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


def run(
    data,
    output,
    cap,
    seed=951,
    hard=False,
    qualification=False,
    stop_after=None,
    hard_panel=False,
):
    rows, _ = split(data)
    complete = {row[0]: row for row in rows}
    # Training-subset sanity check has no held-out endpoint.
    batch_size = 16 if qualification else 8
    collections = 16 if qualification else 8
    if qualification:
        cohort = json.loads(
            Path(__file__).with_name("validation_split.json").read_text()
        )
        reserved = set(cohort["validation"])
        validation = [row for row in rows if row[0] in reserved]
        if len(validation) != 64 or reserved.intersection(cohort["excluded"]):
            raise ValueError("Invalid held-out cohort")
        excluded = reserved.union(cohort["excluded"])
        rows = [row for row in rows if row[0] not in excluded]
        hard = True
    if hard:
        steps = {}
        for line in data.read_text().splitlines():
            row = json.loads(line)
            steps[" ".join(row["question"].split())] = row["answer"].count("<<")
        rows = [r for r in rows if steps[r[1]] >= 6]
    random.Random(seed).shuffle(rows)
    count = collections * batch_size if qualification else batch_size
    rows = rows[:count]
    if hard_panel:
        panel = json.loads(Path(__file__).with_name("hard_panel.json").read_text())
        if (
            not qualification
            or [r[0] for r in rows] != panel["training"]
            or set(panel["training"]) & set(panel["validation"])
        ):
            raise ValueError("Training identity or evaluation separation changed")
        validation = [complete[k] for k in panel["validation"]]
    if len(rows) != count:
        raise ValueError("Insufficient disjoint training questions")
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "responses.jsonl"
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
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
        qualification=qualification,
        evaluator_source=digest(Path(__file__).with_name("evaluate.py")),
        validation_ids=[r[0] for r in validation] if qualification else [],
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
        step=0,
        ledger=dict(pending=None, generated=0),
        optimized=0,
        records=[],
        evaluations=[],
    )
    checkpoints = sorted(output.glob("collection-[0-9]*"))
    if checkpoints:
        cp = checkpoints[-1]
        if (
            digest(raw)
            != json.loads((cp / "manifest.json").read_text())["rollout_sha256"]
        ):
            raise ValueError("Response prefix differs from checkpoint")
        prior = json.loads((cp / "manifest.json").read_text())["identities"]
        if hard_panel and prior["validation_ids"] != identity["validation_ids"]:
            # Exactly one authorized bridge: grade the untouched initialization,
            # then restore the verified eight-update policy and optimizer.
            if (
                cp.name != "collection-02"
                or digest(Path("/content/resume.zip")) != panel["parent_sha256"]
            ):
                raise ValueError("Unregistered panel migration")
            for key in prior.keys() - {"source", "validation_ids"}:
                if prior[key] != identity[key]:
                    raise ValueError(f"Unexpected migration difference: {key}")
            old_eval = output / "evaluation.jsonl"
            saved = json.loads((cp / "state.json").read_text())
            if digest(old_eval) != saved["eval_digest"]:
                raise ValueError("Original evaluation prefix differs")
            old_eval.rename(output / "unfiltered_evaluation.jsonl")
            with old_eval.open("x") as stream:
                initial = evaluate(
                    model, tok, validation, cap, seed, 0, stream, expression, verify
                )
            state, _ = load_checkpoint(cp, model, optimizer, prior)
            state["unfiltered_evaluations"] = state["evaluations"]
            state["evaluations"] = [initial]
            state["eval_digest"] = digest(old_eval)
            state["parent_archive_sha256"] = panel["parent_sha256"]
            raw_eval = [json.loads(line) for line in old_eval.read_text().splitlines()]
            sampled = [r for r in raw_eval if r["draw"] > 0]
            missing = sum(not expression(first_box(r["text"])) for r in sampled)
            mixed = sum(len(set(g)) > 1 for g in initial["scores"].values())
            state["panel_admitted"] = (
                initial["pass1"] <= 0.90
                and mixed >= 8
                and missing <= 25
                and sum(not r["eos"] for r in sampled) <= 25
            )
            cp.rename(output / "parent-collection-02")
            save_checkpoint(cp, model, optimizer, state, identity, raw)
            save(output / "trajectory.json", state)
            if not state["panel_admitted"]:
                print("PANEL_STOP", initial["pass1"], mixed, flush=True)
                return
        else:
            state, _ = load_checkpoint(cp, model, optimizer, identity)
            if state.get("panel_admitted") is False:
                raise ValueError("Panel did not pass admission")
    elif raw.exists():
        raise ValueError("Uncommitted rollout prefix")
    evalraw = output / "evaluation.jsonl"
    if qualification and (digest(evalraw) if evalraw.exists() else None) != state.get(
        "eval_digest"
    ):
        raise ValueError("Evaluation prefix differs from checkpoint")
    with raw.open("a") as log:
        # Collection 8 is a post-training evaluation on the same questions.
        end = (
            collections + 1 if stop_after is None else min(stop_after, collections + 1)
        )
        for collection in range(state["step"], end):
            if qualification and collection % 4 == 0:
                with evalraw.open("a") as evaluation_log:
                    state["evaluations"].append(
                        evaluate(
                            model,
                            tok,
                            validation,
                            cap,
                            seed,
                            collection * 4,
                            evaluation_log,
                            expression,
                            verify,
                        )
                    )
                state["eval_digest"] = digest(evalraw)
            if qualification and collection == collections:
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
                break
            batch = (
                rows[collection * batch_size : (collection + 1) * batch_size]
                if qualification
                else rows
            )
            start = time.monotonic()
            groups, rewards = [], []
            tokens = inputs = unparseable = truncated = 0
            reference_kl = 0.0
            with torch.no_grad():
                for slot, (key, q, gold) in enumerate(batch):
                    prompt = tok.apply_chat_template(
                        chat(q), add_generation_prompt=True, return_tensors="pt"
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
                pass1=sum(map(sum, rewards)) / (8 * batch_size),
                question_rewards=rewards,
                logical_prompt_tokens=inputs,
                generated=tokens,
                mixed=sum(0 < sum(g) < 8 for g in rewards),
                fixed_reference_kl=reference_kl / tokens,
                truncated=truncated,
                unparseable=unparseable,
            )
            if (
                not qualification
                and collection == 0
                and (record["mixed"] < 2 or unparseable > 6 or truncated > 6)
            ):
                record.update(
                    seconds=time.monotonic() - start,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                )
                save(output / "screen_stop.json", record)
                print("SCREEN_STOP", record, flush=True)
                break
            if collection < collections:
                result = optimize_collection(
                    model,
                    optimizer,
                    groups,
                    prompts_per_minibatch=batch_size // 2,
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
    p.add_argument("--qualification", action="store_true")
    p.add_argument("--hard-panel", action="store_true")
    p.add_argument("--stop-after", type=int)
    args = p.parse_args()
    run(**vars(args), seed=959 if args.qualification else 951)
