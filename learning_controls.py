"""Bounded group-size learning controls using the existing GRPO learner."""
import argparse
from collections import Counter
import gc
import hashlib
from importlib.metadata import version
import json
from math import comb
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def init_metrics():
    return dict(max_logprob_error=0., mixed_groups=0, loss=0., loss_tokens=0,
                clipped_tokens=0, generated_tokens=0, input_tokens=0)


def collected(model, tokenizer, problem, count, cap, ledger, *, phase, arm=None, microbatch=4):
    from smoke_fixed8 import generate
    if type(microbatch) is not int or not 1<=microbatch<=count:
        raise ValueError('Invalid generation microbatch')
    reserved = count * cap
    if ledger["generated_tokens"] + reserved > ledger["limit"]:
        raise RuntimeError("Whole-run token reservation cannot fit")
    ledger["pending"] = dict(phase=phase, arm=arm, tokens=reserved)
    save(ledger["path"], {k: v for k, v in ledger.items() if k != "path"})
    answers, input_tokens = [], 0
    for start in range(0, count, microbatch):
        prompt, chunk = generate(model, tokenizer, problem, cap, sample=phase != "evaluation",
                                 group_size=min(microbatch, count-start))
        answers.extend(chunk)
        # Count logical input tokens for each generated response, excluding padding.
        input_tokens += prompt.numel()*len(chunk)
        ledger["generated_tokens"] += sum(c.ids.numel() for c in chunk)
        ledger["input_tokens"] += prompt.numel()*len(chunk)
        ledger["pending"]["tokens"] -= len(chunk)*cap
        save(ledger["path"], {k: v for k, v in ledger.items() if k != "path"})
        if len(chunk) != min(microbatch, count-start) or any(not 1 <= c.ids.numel() <= cap for c in chunk):
            raise RuntimeError("Sampler returned an unexpected response count or length")
    ledger["pending"] = None
    save(ledger["path"], {k: v for k, v in ledger.items() if k != "path"})
    return prompt, answers, input_tokens


def identity(model):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            h.update(name.encode())
            h.update(parameter.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def evaluated_batch(model, tokenizer, rows, cap, ledger, arm):
    from smoke_fixed8 import generate_greedy_batch
    reservation = len(rows)*cap
    if ledger["generated_tokens"]+reservation > ledger["limit"]:
        raise RuntimeError("Evaluation batch reservation cannot fit")
    ledger["pending"] = dict(phase="evaluation", arm=arm, tokens=reservation)
    save(ledger["path"], {k:v for k,v in ledger.items() if k != "path"})
    answers = generate_greedy_batch(model, tokenizer, [r["problem"] for r in rows], cap)
    ledger["generated_tokens"] += sum(a.ids.numel() for _,a in answers)
    ledger["input_tokens"] += sum(p.numel() for p,_ in answers)
    ledger["pending"] = None
    save(ledger["path"], {k:v for k,v in ledger.items() if k != "path"})
    if len(answers) != len(rows) or any(not 1 <= a.ids.numel() <= cap for _,a in answers):
        raise RuntimeError("Evaluation response count or cap mismatch")
    return answers


def preflight(output):
    import torch
    from fixed8 import group_advantages
    from smoke_fixed8 import load_policy, update_policy
    output.mkdir(parents=True, exist_ok=False)
    memory = torch.cuda.get_device_properties(0).total_memory
    lora = memory < 34 * 1024**3
    report = dict(status="failed", gpu=torch.cuda.get_device_name(0), memory_bytes=memory,
                  profile="lora_fp32" if lora else "full_fp32", learning_rate=1e-4 if lora else 1e-6,
                  packages={p: version(p) for p in ("torch", "transformers", "peft", "math-verify")},
                  tests=[], generated_tokens=0)
    ledger = dict(path=str(output/"ledger.json"), limit=4096, generated_tokens=0, input_tokens=0, pending=None)
    start = monotonic()
    try:
        torch.manual_seed(83)
        model, tokenizer = load_policy(lora=lora)
        report["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(model.parameters(), lr=report["learning_rate"], weight_decay=0, foreach=False)
        for count, cap in ((4, 384), (8, 64), (16, 64)):
            torch.cuda.reset_peak_memory_stats()
            prompt, answers, _ = collected(model, tokenizer, "Compute 271 + 396.", count, cap, ledger, phase="preflight")
            rewards = [i % 2 for i in range(count)]
            metrics = init_metrics()
            metrics["mixed_groups"] = 1
            update_policy(model, [(prompt, answers, group_advantages(rewards, group_size=count))], metrics,
                          optimizer=optimizer, group_size=count)
            report["tests"].append(dict(group_size=count, cap=cap, actual_answers=len(answers),
                generated_tokens=sum(c.ids.numel() for c in answers), peak_bytes=torch.cuda.max_memory_allocated(),
                gradient_norm=metrics["gradient_norm"], max_logprob_error=metrics["max_logprob_error"],
                parameter_abs_change=metrics["parameter_abs_change"]))
            print("PREFLIGHT", json.dumps(report["tests"][-1]), flush=True)
            optimizer.zero_grad(set_to_none=True)
            del prompt, answers
        report["status"] = "passed"
    except BaseException as error:
        report["error"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        report.update(generated_tokens=ledger["generated_tokens"], elapsed_seconds=monotonic()-start)
        save(output/"preflight.json", report)


def batch_preflight(output):
    import torch
    from smoke_fixed8 import generate, generate_greedy_batch, load_policy
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(83)
    start = monotonic()
    model, tokenizer = load_policy(lora=True)
    prompts = ["Compute 271 + 396.", "Compute 17 * 23.", "Compute 91 - 37.", "Compute 65 + 28."]
    before = monotonic()
    serial = [generate(model, tokenizer, p, 128, sample=False)[1][0] for p in prompts]
    serial_seconds = monotonic()-before
    before = monotonic()
    batch = generate_greedy_batch(model, tokenizer, prompts, 128)
    batch_seconds = monotonic()-before
    repeat = generate_greedy_batch(model, tokenizer, prompts, 128)
    if not all(torch.equal(a.ids, b.ids) for (_,a),(_,b) in zip(batch,repeat,strict=True)):
        raise RuntimeError("Greedy batch is not deterministic")
    tokens = sum(a.ids.numel() for a in serial)+sum(a.ids.numel() for _,a in batch+repeat)
    report = dict(status="passed", generated_tokens=tokens, serial_seconds=serial_seconds,
        batch_seconds=batch_seconds, serial_batch_identical=sum(torch.equal(a.ids,b.ids) for a,(_,b) in zip(serial,batch)),
        deterministic_repeat=True, elapsed_seconds=monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    if tokens > 1536:
        raise RuntimeError("Batch preflight token ceiling exceeded")
    save(output/"preflight.json", report)


def compare_results(baseline, arms, protocol):
    reference = next(a for a in arms if a["group_size"] == 8)
    comparisons = []
    for arm in arms:
        if arm["group_size"] == 8:
            continue
        by_id = {r["prompt_id"]: r["reward"] for r in reference["evaluation"]}
        pairs = [(r["reward"], by_id[r["prompt_id"]]) for r in arm["evaluation"]]
        wins = sum(a > b for a, b in pairs)
        losses = sum(a < b for a, b in pairs)
        discordant = wins+losses
        p = sum(comb(discordant, k) for k in range(wins, discordant+1))/2**discordant if discordant else 1.
        relative_spend = arm["generated_tokens"]/reference["generated_tokens"]
        comparable = abs(relative_spend-1) <= protocol["maximum_relative_spend_gap"]
        supported = len(pairs) >= protocol["minimum_evaluation_questions"] and 0 < sum(baseline) < len(baseline)
        positive = (wins-losses >= protocol["minimum_extra_correct_questions"] and p <= protocol["one_sided_exact_p_limit"]
                    and relative_spend <= 1 and arm["training_seconds"] <= protocol["maximum_training_time_ratio"]*reference["training_seconds"])
        decision = ("inconclusive" if not comparable or not supported else
                    "hold_for_independent_scoring_and_replication" if positive else "stop_development_candidate")
        comparisons.append(dict(group_size=arm["group_size"], wins=wins, losses=losses,
            extra_correct=wins-losses, one_sided_exact_p=p, spend_ratio=relative_spend,
            spend_comparable=comparable, supported=supported, decision=decision))
    return comparisons


def check_config(config):
    protocol = config["protocol"]
    if (protocol["version"] != "dev007-fixed-group-learning-v2" or not protocol["development_only"]
            or sorted(protocol["arm_order"]) != [4,8,16] or protocol["answer_cap"] != 384
            or protocol["training_token_limit_per_arm"] != 20480
            or protocol["total_generated_token_limit"] != 153600
            or protocol["comparison_wall_seconds"] != 2700 or protocol["promotion_allowed"]
            or protocol["evaluation_batch_size"] != 4):
        raise ValueError("Unexpected frozen comparison settings")
    if config["profile"] not in ("lora_fp32", "full_fp32"):
        raise ValueError("Unknown training profile")
    if config["learning_rate"] != (1e-4 if config["profile"] == "lora_fp32" else 1e-6):
        raise ValueError("Learning rate differs from the resource profile")
    if len(config["training"]) != 128 or len(config["validation"]) != 64:
        raise ValueError("Unexpected development split size")
    ids, texts = set(config["excluded_ids"]), set()
    for row in config["training"]+config["validation"]:
        normalized = " ".join(row["problem"].casefold().split())
        if row["prompt_id"] in ids or normalized in texts:
            raise ValueError("Previously assigned or duplicate development question")
        ids.add(row["prompt_id"]); texts.add(normalized)
    if sha(ROOT/"verifier_v2.py") != protocol["scorer_sha256"]:
        raise ValueError("Scorer source drift")


def run_comparison(config, output):
    check_config(config)
    import torch
    from fixed8 import group_advantages
    from smoke_fixed8 import generate, load_policy, update_policy
    from verifier import parse_answer
    from verifier_v2 import grade_answer
    protocol = config["protocol"]
    output.mkdir(parents=True, exist_ok=False)
    save(output/"config.json", config)
    ledger = dict(path=str(output/"ledger.json"), limit=protocol["total_generated_token_limit"],
                  generated_tokens=0, input_tokens=0, pending=None)
    report = dict(status="failed", baseline=[], arms=[], promotion_allowed=False)
    log = (output/"rollouts.jsonl").open("x", buffering=1)
    lora = config["profile"] == "lora_fp32"
    started = monotonic()
    gold = {row["prompt_id"]: parse_answer(row["gold_answer"]) for row in config["training"]+config["validation"]}

    def grade(row, answers, phase, group, step):
        grades = [grade_answer(a.text, row["problem"], gold[row["prompt_id"]], truncated=a.truncated) for a in answers]
        for i, (answer, g) in enumerate(zip(answers, grades)):
            log.write(json.dumps(dict(prompt_id=row["prompt_id"], phase=phase, group_size=group, step=step,
                completion_index=i, completion=answer.text, token_ids=answer.ids.tolist(),
                generated_tokens=answer.ids.numel(), reward=g.reward, status=g.status)) + "\n")
        return [g.reward for g in grades]

    def evaluate(model, tokenizer, group):
        results = []
        for offset in range(0, len(config["validation"]), protocol["evaluation_batch_size"]):
            rows = config["validation"][offset:offset+protocol["evaluation_batch_size"]]
            generated = evaluated_batch(model, tokenizer, rows, protocol["answer_cap"], ledger, group)
            for row, (_, answer) in zip(rows, generated, strict=True):
                rewards = grade(row, [answer], "evaluation", group, None)
                results.append(dict(prompt_id=row["prompt_id"], reward=rewards[0], tokens=answer.ids.numel()))
            report["pending_evaluation"] = dict(arm=group, completed=len(results), correct=sum(r["reward"] for r in results))
            save(output/"report.json", report)
        return results

    try:
        torch.manual_seed(protocol["initialization_seed"])
        model, tokenizer = load_policy(lora=lora)
        initial_identity = identity(model)
        report["baseline"] = evaluate(model, tokenizer, None)
        report.pop("pending_evaluation", None)
        del model, tokenizer
        gc.collect(); torch.cuda.empty_cache()
        for count in protocol["arm_order"]:
            torch.manual_seed(protocol["initialization_seed"])
            model, tokenizer = load_policy(lora=lora)
            if identity(model) != initial_identity:
                raise RuntimeError("Arms do not share initial trainable parameters")
            torch.manual_seed(protocol["rollout_seed"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0, foreach=False)
            arm = dict(group_size=count, generated_tokens=0, optimized_tokens=0, updates=[], prompts=0)
            report["arms"].append(arm)
            cursor = 0
            torch.cuda.reset_peak_memory_stats()
            train_started = monotonic()
            while arm["generated_tokens"] + 16*protocol["answer_cap"] <= protocol["training_token_limit_per_arm"]:
                if cursor + 16//count > len(config["training"]):
                    arm["stop_reason"] = "training_stream_exhausted"
                    break
                groups = []
                metrics = init_metrics()
                for _ in range(16//count):
                    row = config["training"][cursor]
                    cursor += 1
                    prompt, answers, input_tokens = collected(model, tokenizer, row["problem"], count,
                        protocol["answer_cap"], ledger, phase="training", arm=count)
                    rewards = grade(row, answers, "training", count, len(arm["updates"])+1)
                    groups.append((prompt, answers, group_advantages(rewards, group_size=count)))
                    metrics["mixed_groups"] += 0 < sum(rewards) < count
                    metrics["generated_tokens"] += sum(a.ids.numel() for a in answers)
                    metrics["input_tokens"] += input_tokens
                    arm["generated_tokens"] += sum(a.ids.numel() for a in answers)
                    save(output/"report.json", report)
                update_policy(model, groups, metrics, optimizer=optimizer, require_mixed=False, group_size=count)
                if metrics["generated_tokens"] != metrics["optimized_tokens"]:
                    raise RuntimeError("Generated/optimized token accounting mismatch")
                arm["optimized_tokens"] += metrics["optimized_tokens"]
                arm["updates"].append(metrics)
                arm["prompts"] = cursor
                print("UPDATE", count, len(arm["updates"]), arm["generated_tokens"], flush=True)
                optimizer.zero_grad(set_to_none=True)
                groups.clear()
                del prompt, answers
                save(output/"report.json", report)
            arm["training_seconds"] = monotonic()-train_started
            arm.setdefault("stop_reason", "next_full_window_reservation_cannot_fit")
            arm["peak_bytes"] = torch.cuda.max_memory_allocated()
            evaluation_started = monotonic()
            arm["evaluation"] = evaluate(model, tokenizer, count)
            arm["evaluation_seconds"] = monotonic()-evaluation_started
            arm["evaluation_tokens"] = sum(r["tokens"] for r in arm["evaluation"])
            report.pop("pending_evaluation", None)
            arm["accuracy"] = sum(r["reward"] for r in arm["evaluation"])/len(arm["evaluation"])
            if lora:
                model.save_pretrained(output/f"adapter-{count}")
            del model, tokenizer, optimizer
            gc.collect(); torch.cuda.empty_cache()
            save(output/"report.json", report)
            print("ARM_COMPLETE", count, arm["accuracy"], flush=True)
        report["comparisons"] = compare_results([r["reward"] for r in report["baseline"]], report["arms"], protocol)
        report["status"] = "completed"
    except BaseException as error:
        report["error"] = type(error).__name__+": "+str(error)
        raise
    finally:
        report.update(elapsed_seconds=monotonic()-started, actual_generated_tokens=ledger["generated_tokens"],
                      actual_input_tokens=ledger["input_tokens"], outstanding_reservation=ledger["pending"])
        save(output/"report.json", report)
        log.close()


def supervised(mode, output, config=None, seconds=600):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), mode+"-worker", "--output", str(output)]
    if config:
        command += ["--config", str(config)]
    with output.with_suffix(".log").open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
            save(output.with_suffix(".execution.json"), dict(status="timeout", wall_ceiling=seconds))
            raise RuntimeError("Worker timed out; preserve partial outputs and reservations")
    save(output.with_suffix(".execution.json"), dict(status="passed" if code == 0 else "failed", returncode=code))
    if code:
        raise RuntimeError("Worker failed; inspect its preserved log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "batch-preflight", "compare", "preflight-worker", "batch-preflight-worker", "compare-worker"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    if args.mode == "preflight-worker":
        preflight(args.output)
    elif args.mode == "batch-preflight-worker":
        batch_preflight(args.output)
    elif args.mode == "compare-worker":
        run_comparison(json.loads(args.config.read_text()), args.output)
    else:
        supervised(args.mode, args.output, args.config, args.seconds)
