"""Verify and analyze complete DEV-017 arithmetic allocation trajectories offline.

This module never generates responses, loads a model, or provisions compute.
The complete registered arm/seed family is required before efficacy summaries.
Raw-draw/checkpoint verification remains an additional host-side responsibility.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import io
from pathlib import Path
from random import Random
import re
from statistics import mean, stdev
import zipfile

from methods.rollout_allocation import AllocationContext, decide, random_bits


PROOF_FIELDS = ("protocol_sha256", "source_digest", "data_sha256")
METRICS = ("expected", "greedy", "sampled", "pass4", "kl")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _probability(value):
    return _finite(value) and 0 <= value <= 1


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _seeds(spec):
    result = spec.get("seeds", spec.get("proposed_seeds"))
    _require(isinstance(result, list) and len(result) >= 2
             and all(type(seed) is int and seed >= 0 for seed in result)
             and len(set(result)) == len(result), "Invalid registered seeds")
    return result


def _question_ids(run, point):
    ids = point.get("question_ids", run.get("evaluation_ids"))
    if ids is None and all("prompt_id" in cell for cell in point["cells"]):
        ids = [cell["prompt_id"] for cell in point["cells"]]
    _require(isinstance(ids, list) and len(ids) == len(point["cells"]),
             "Explicit evaluation IDs are required for paired ordering")
    canonical = [_canonical(item) for item in ids]
    _require(len(set(canonical)) == len(canonical), "Duplicate evaluation IDs")
    return canonical


def validate_run(run, spec, *, expected_proof=None):
    """Recompute allocation decisions and reconcile exact one-token costs.

    This verifies the aggregate trajectory record. It does not substitute for
    checking raw sampled token IDs against the frozen scorer and checkpoints.
    """
    seeds = _seeds(spec)
    _require(run.get("arm") in spec["arms"] and run.get("seed") in seeds,
             "Unexpected arm or seed")
    for name in PROOF_FIELDS:
        _require(_digest(run.get(name)), f"Missing or invalid {name}")
        if expected_proof is not None and name in expected_proof:
            _require(run[name] == expected_proof[name], f"Mismatched {name}")
    _require(isinstance(run.get("initial_adapter"), str) and bool(run["initial_adapter"]),
             "Missing initial adapter identity")
    final_adapter = run.get("final_adapter", run.get("terminal_adapter"))
    _require(isinstance(final_adapter, str) and bool(final_adapter), "Missing final adapter identity")
    _require(run.get("status", "complete") == "complete", "Trajectory is incomplete")
    slots = spec["prompts_per_update"]
    per_update = spec["total_responses_per_update"]
    steps = spec["updates"]
    target = spec["training_generated_token_target"]
    _require(type(slots) is int and slots >= 2 and slots % 2 == 0
             and per_update == 8 * slots and target == steps * per_update
             and spec["probe_count"] == 4 and spec["same_learner"]["answer_cap"] == 1,
             "Unsupported arithmetic count contract")
    updates = run.get("updates")
    _require(isinstance(updates, list) and len(updates) == steps, "Incomplete update sequence")
    history = []
    group_counts = Counter()
    max_error = 0.0
    for step, update in enumerate(updates, 1):
        _require(update.get("step") == step, "Noncontiguous update sequence")
        probes = update.get("probe_rewards")
        _require(isinstance(probes, list) and len(probes) == slots, "Incomplete probe slots")
        coins = random_bits(run["seed"], step, slots // 2)
        context = AllocationContext(probes, coins, history[-3:])
        plan = decide(run["arm"], context)
        counts = update.get("counts")
        extras = update.get("extra_counts")
        _require(isinstance(counts, list) and counts == list(plan.final_counts),
                 "Final counts disagree with observed-prefix allocation")
        _require(isinstance(extras, list) and extras == list(plan.extra_counts),
                 "Extension counts disagree with observed-prefix allocation")
        if "coins" in update:
            _require(update["coins"] == list(coins), "Recipient RNG differs from registration")
        rewards = update.get("rewards")
        _require(isinstance(rewards, list) and len(rewards) == slots, "Incomplete final reward groups")
        for i, (labels, count) in enumerate(zip(rewards, counts, strict=True)):
            _require(isinstance(labels, list) and len(labels) == count
                     and all(type(r) is int and r in (0, 1) for r in labels),
                     "Invalid finalized reward group")
            _require(labels[:4] == probes[i], "Final groups did not retain the observed probes")
        _require(type(update.get("generated")) is int and update["generated"] == per_update
                 and sum(counts) == per_update, "Generated training-token mismatch")
        if "optimized" in update:
            _require(update["optimized"] == per_update, "Optimized training-token mismatch")
        if "max_logprob_error" in update:
            error = update["max_logprob_error"]
            _require(_finite(error) and 0 <= error <= .01, "Invalid behavior log-probability agreement")
            max_error = max(max_error, error)
        history.append(tuple(tuple(row) for row in rewards))
        group_counts.update(counts)

    checkpoints = spec["evaluation_training_token_checkpoints"]
    _require(checkpoints[0] == 0 and checkpoints[-1] == target
             and checkpoints == sorted(set(checkpoints))
             and all(type(value) is int and value % per_update == 0 for value in checkpoints),
             "Invalid evaluation token checkpoints")
    curve = run.get("curve")
    _require(isinstance(curve, list) and len(curve) == len(checkpoints), "Incomplete evaluation curve")
    questions = spec["data"]["held_out_development_questions"]
    _require(type(questions) is int and questions > 0, "Invalid held-out question count")
    ids = None
    for point, tokens in zip(curve, checkpoints, strict=True):
        _require(point.get("train_tokens") == tokens and point.get("step") == tokens // per_update,
                 "Evaluation checkpoint is not at registered actual spend")
        cells = point.get("cells")
        _require(isinstance(cells, list) and len(cells) == questions
                 and all(isinstance(cell, dict) for cell in cells), "Incomplete held-out evaluation")
        current_ids = _question_ids(run, point)
        _require(ids is None or ids == current_ids, "Evaluation question order changed across checkpoints")
        ids = current_ids
        for metric in METRICS:
            _require(_finite(point.get(metric)), f"Invalid aggregate {metric}")
            values = [cell.get(metric) for cell in cells]
            _require(all(_finite(v) for v in values), f"Invalid per-question {metric}")
            if metric != "kl":
                _require(all(_probability(v) for v in values), f"Out-of-range per-question {metric}")
            else:
                # Complete-vocabulary floating point KL may be slightly negative.
                _require(all(v >= -1e-6 for v in values), "Invalid negative KL")
            _require(math.isclose(point[metric], mean(values), rel_tol=1e-8, abs_tol=1e-10),
                     f"Aggregate {metric} does not match question cells")

    evaluation_tokens = len(checkpoints) * questions * (
        spec["evaluation_draws_per_prompt"] + spec["evaluation_greedy_per_prompt"])
    ledger = run.get("ledger", {})
    _require(ledger.get("pending") is None and "pending" in ledger, "Outstanding generation reservation")
    _require(ledger.get("training") == target
             and ledger.get("evaluation", ledger.get("eval")) == evaluation_tokens
             and ledger.get("generated") == target + evaluation_tokens,
             "Trajectory ledger does not reconcile exact role costs")
    area = sum((b["train_tokens"] - a["train_tokens"]) * (a["expected"] + b["expected"]) / 2
               for a, b in zip(curve, curve[1:]))
    return dict(seed=run["seed"], arm=run["arm"], initial_adapter=run["initial_adapter"],
                final_adapter=final_adapter, training_tokens=target,
                evaluation_tokens=evaluation_tokens, generated_tokens=target + evaluation_tokens,
                updates=steps, group_size_counts={str(k): v for k, v in sorted(group_counts.items())},
                max_logprob_error=max_error, normalized_expected_auc=area / target,
                final_expected=curve[-1]["expected"], final_greedy=curve[-1]["greedy"],
                final_sampled=curve[-1]["sampled"], final_pass4=curve[-1]["pass4"],
                final_kl=curve[-1]["kl"], evaluation_ids=ids,
                initial_parameters_changed=(final_adapter != run["initial_adapter"]))


def sign_flip_p(differences):
    """Exact two-sided paired sign-flip p, including all zero/tied outcomes."""
    observed = abs(mean(differences))
    values = [abs(mean(sign * value for sign, value in zip(signs, differences, strict=True)))
              for signs in itertools.product((-1, 1), repeat=len(differences))]
    return sum(v >= observed - 1e-12 for v in values) / len(values)


def holm_adjust(pvalues):
    result, previous = {}, 0.0
    ordered = sorted(pvalues, key=pvalues.get)
    for rank, name in enumerate(ordered):
        previous = min(1.0, max(previous, (len(ordered) - rank) * pvalues[name]))
        result[name] = previous
    return result


def _quantile(ordered, probability):
    position = probability * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _seed_interval(values):
    n = len(values)
    # The registered design has three seeds; permit a two-seed fixture/report.
    critical = {2: 12.7062047364, 3: 4.3026527299}
    _require(n in critical, "Seed t interval supports the registered two/three-seed design")
    sd = stdev(values)
    margin = critical[n] * sd / math.sqrt(n)
    return sd, [mean(values) - margin, mean(values) + margin]


def compare(runs, spec, *, expected_proof=None):
    """Analyze only a complete family, with seeds and held-out questions distinct."""
    seeds = _seeds(spec)
    arms = spec["arms"]
    _require("fixed8" in arms and len(set(arms)) == len(arms), "Invalid registered arm family")
    expected_keys = {(seed, arm) for seed in seeds for arm in arms}
    by = {}
    summaries = {}
    for run in runs:
        key = run.get("seed"), run.get("arm")
        _require(key in expected_keys and key not in by, "Unexpected or duplicate trajectory")
        summaries[key] = validate_run(run, spec, expected_proof=expected_proof)
        by[key] = run
    _require(set(by) == expected_keys, f"Incomplete registered family: missing {sorted(expected_keys - set(by))}")
    proof = {name: by[seeds[0], arms[0]][name] for name in PROOF_FIELDS}
    ids = summaries[seeds[0], arms[0]]["evaluation_ids"]
    for key, run in by.items():
        _require(all(run[name] == proof[name] for name in PROOF_FIELDS), "Source/config/data identities differ across runs")
        _require(summaries[key]["evaluation_ids"] == ids, "Held-out ordering differs across trajectories")
    initialization = {}
    for seed in seeds:
        group = [by[seed, arm] for arm in arms]
        _require(len({r["initial_adapter"] for r in group}) == 1, "Paired arms have different initialization")
        baseline = group[0]["curve"][0]
        _require(all(all(math.isclose(cell["expected"], other["expected"], rel_tol=1e-8, abs_tol=1e-10)
                         for cell, other in zip(baseline["cells"], r["curve"][0]["cells"], strict=True))
                     for r in group), "Initial paired probabilities differ")
        initialization[str(seed)] = group[0]["initial_adapter"]

    comparisons = {}
    question_differences = {}
    for arm in arms:
        if arm == "fixed8":
            continue
        paired_questions = [[100 * (x["expected"] - y["expected"])
                             for x, y in zip(by[seed, arm]["curve"][-1]["cells"],
                                             by[seed, "fixed8"]["curve"][-1]["cells"], strict=True)]
                            for seed in seeds]
        differences = [mean(row) for row in paired_questions]
        sd, interval = _seed_interval(differences)
        question_differences[arm] = [mean(row[q] for row in paired_questions) for q in range(len(ids))]
        auc_differences = [100 * (summaries[seed, arm]["normalized_expected_auc"]
                                - summaries[seed, "fixed8"]["normalized_expected_auc"]) for seed in seeds]
        curves = {str(tokens): [100 * (by[seed, arm]["curve"][i]["expected"]
                                      - by[seed, "fixed8"]["curve"][i]["expected"]) for seed in seeds]
                  for i, tokens in enumerate(spec["evaluation_training_token_checkpoints"])}
        comparisons[arm] = dict(paired_seed_differences_pp=differences, mean_pp=mean(differences),
                                sample_sd_pp=sd, seed_t_interval_pp=interval,
                                sign_flip_p=sign_flip_p(differences),
                                paired_auc_differences_pp=auc_differences,
                                mean_auc_difference_pp=mean(auc_differences),
                                paired_curve_differences_pp=curves,
                                exploratory_favorable=(mean(differences) >= spec["meaningful_effect_pp"]
                                                       and interval[0] > 0))
    # Reuse identical whole-question draws across comparisons, retaining all
    # seed/arm outcomes for a selected question rather than resampling seed rows.
    rng = Random(spec["bootstrap_seed"])
    bootstrap = {arm: [] for arm in comparisons}
    repeats = spec["bootstrap_replicates"]
    _require(type(repeats) is int and repeats >= 100, "Insufficient registered bootstrap repetitions")
    for _ in range(repeats):
        indices = [rng.randrange(len(ids)) for _ in ids]
        for arm, values in question_differences.items():
            bootstrap[arm].append(mean(values[i] for i in indices))
    adjusted = holm_adjust({arm: result["sign_flip_p"] for arm, result in comparisons.items()})
    for arm, result in comparisons.items():
        values = sorted(bootstrap[arm])
        result["conditional_question_interval_pp"] = [_quantile(values, .025), _quantile(values, .975)]
        result["holm_adjusted_sign_flip_p"] = adjusted[arm]
    return dict(status="complete_verified_aggregate", scope=spec["scope"],
                proof=proof, seeds=seeds, arms=arms, initialization=initialization,
                completed_trajectories=len(by), evaluation_questions=len(ids),
                summaries=[{k: v for k, v in summaries[seed, arm].items() if k != "evaluation_ids"}
                           for seed in seeds for arm in arms], comparisons=comparisons,
                total_training_tokens=sum(s["training_tokens"] for s in summaries.values()),
                total_evaluation_tokens=sum(s["evaluation_tokens"] for s in summaries.values()),
                inference=dict(seed_unit="paired training seed", question_unit="whole held-out question",
                               conditional_bootstrap=True, bootstrap_replicates=repeats,
                               minimum_two_sided_sign_flip_p=2 / 2 ** len(seeds),
                               family="all non-fixed arms versus fixed8; Holm correction",
                               interpretation="Exploratory arithmetic positive control; no long-form Algebra efficacy claim"),
                raw_draws_independently_verified=all(run.get("raw_draws_independently_verified") is True
                                                    for run in runs),
                archive_sha256=[run["archive_sha256"] for run in runs if "archive_sha256" in run])


def _question_id(row):
    _require(isinstance(row, list) and len(row) == 2
             and all(type(v) is int and 10 <= v <= 99 for v in row), "Invalid arithmetic operands")
    return f"product-tens:{row[0]}:{row[1]}"


def _generation_seed(seed, step, slot, phase, block):
    coordinate = f"dev017-generation-v1:{seed}:{step}:{slot}:{phase}:{block}"
    return int(hashlib.sha256(coordinate.encode()).hexdigest()[:16], 16) % 2**63


def _weights_identity(raw, layout):
    # Safe tensor-only loading on CPU; no base model or CUDA initialization.
    import torch
    weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    _require(isinstance(weights, dict), "Invalid checkpoint trainable weights")
    expected = [(name, shape, dtype) for name, shape, dtype, trainable in layout if trainable]
    _require(list(weights) == [name for name, _, _ in expected], "Checkpoint trainable layout mismatch")
    digest = hashlib.sha256()
    for name, shape, dtype in expected:
        tensor = weights[name]
        _require(isinstance(tensor, torch.Tensor) and list(tensor.shape) == shape
                 and str(tensor.dtype) == dtype and bool(torch.isfinite(tensor).all()),
                 "Invalid checkpoint tensor metadata or values")
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def verify_archive(path, spec, *, expected_proof=None, manifest_path=None):
    """Reconcile raw draws, independent arithmetic labels, and every checkpoint.

    Operates directly inside the ZIP without extracting paths or loading a model.
    Stored exact success probabilities are checked for aggregation and checkpoint
    identity, but are not recomputed by a fresh language-model forward pass.
    """
    raw_archive = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw_archive)) as archive:
        names = archive.namelist()
        _require(len(names) == len(set(names)) and all(
            not name.startswith("/") and ".." not in Path(name).parts and "\\" not in name
            for name in names), "Unsafe or duplicate archive members")
        run = json.loads(archive.read("result.json"))
        _require(json.loads(archive.read("ledger.json")) == run["ledger"], "Archived terminal ledger differs")
        preflight = run.get("preflight") is True
        scope = json.loads(json.dumps(spec))
        if preflight:
            scope["seeds"] = list(dict.fromkeys([run["seed"], *_seeds(spec)]))
            scope["updates"] = 1
            scope["training_generated_token_target"] = spec["total_responses_per_update"]
            scope["evaluation_training_token_checkpoints"] = [0, spec["total_responses_per_update"]]
            scope["data"]["held_out_development_questions"] = len(run["evaluation_ids"])
        validate_run(run, scope, expected_proof=expected_proof)
        manifest_path = Path(manifest_path or spec["data"]["manifest"])
        manifest_raw = manifest_path.read_bytes()
        _require(hashlib.sha256(manifest_raw).hexdigest() == run["data_sha256"], "Frozen data manifest differs")
        data = json.loads(manifest_raw)
        order = list(data["preflight"] if preflight else data["train"])
        Random(run["seed"]).shuffle(order)
        evaluation = data["preflight"] if preflight else data["evaluation"]
        _require(run.get("train_order_ids") == [_question_id(row) for row in order],
                 "Training prompt permutation differs from frozen manifest")
        _require(run["evaluation_ids"] == [_question_id(row) for row in evaluation],
                 "Held-out rows differ from frozen manifest")
        digits = run.get("digit_ids")
        _require(isinstance(digits, list) and len(digits) == 10 and len(set(digits)) == 10
                 and all(type(v) is int and v >= 0 for v in digits), "Missing canonical digit token IDs")
        raw_draws = archive.read("draws.jsonl")
        lines = raw_draws.splitlines(keepends=True)
        records = [json.loads(line) for line in lines]
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        cursor = 0
        checkpoint_offsets = {}
        slots = scope["prompts_per_update"]
        draws = scope["evaluation_draws_per_prompt"]
        _require(draws >= 4 and scope["evaluation_greedy_per_prompt"] == 1,
                 "Unsupported evaluation draw contract")
        milestones = [n // scope["total_responses_per_update"]
                      for n in scope["evaluation_training_token_checkpoints"]]
        curve = {point["step"]: point for point in run["curve"]}
        training_tokens = evaluation_tokens = 0

        def take():
            nonlocal cursor
            _require(cursor < len(records), "Raw draw prefix is incomplete")
            record = records[cursor]
            cursor += 1
            _require(isinstance(record, dict), "Invalid draw record")
            return record

        def sampled(record, row, count):
            _require(record.get("row") == row, "Raw draw belongs to a different prompt slot")
            tokens = record.get("tokens")
            _require(isinstance(tokens, list) and len(tokens) == count
                     and all(type(token) is int and token >= 0 for token in tokens),
                     "Invalid raw sampled tokens")
            # Independent of the trainer's integer-division reference function.
            gold = digits[int(str(row[0] * row[1])[-2])]
            return [int(token == gold) for token in tokens]

        def training(step, slot, phase, block, count):
            nonlocal training_tokens
            record = take()
            _require(record.get("role") == "training" and record.get("step") == step
                     and record.get("slot") == slot and record.get("phase") == phase
                     and record.get("block") == block
                     and record.get("seed") == _generation_seed(run["seed"], step, slot, phase, block),
                     "Raw training event order or seed differs")
            labels = sampled(record, order[(step - 1) * slots + slot], count)
            _require(record.get("rewards") == labels, "Raw training rewards disagree with independent arithmetic")
            training_tokens += count
            return labels

        for step in range(scope["updates"] + 1):
            if step:
                update = run["updates"][step - 1]
                probes = [training(step, slot, "probe", 0, 4) for slot in range(slots)]
                decision = take()
                _require(decision.get("role") == "decision" and decision.get("step") == step
                         and decision.get("arm") == run["arm"], "Decision event order differs")
                for field in ("probe_rewards", "extra_counts", "counts", "coins"):
                    _require(decision.get(field) == update.get(field), "Raw and aggregate allocation decisions differ")
                _require(probes == update["probe_rewards"], "Recorded probe observations differ from raw rewards")
                final = [list(labels) for labels in probes]
                for slot, extra in enumerate(update["extra_counts"]):
                    for block, start in enumerate(range(0, extra, 4)):
                        final[slot].extend(training(step, slot, "extension", block, min(4, extra - start)))
                _require(final == update["rewards"], "Raw final rewards differ from optimized groups")
                if "prompt_ids" in update:
                    _require(update["prompt_ids"] == [_question_id(row) for row in order[(step - 1) * slots:step * slots]],
                             "Update prompt identities differ")
            if step in milestones:
                for q, row in enumerate(evaluation):
                    record = take()
                    _require(record.get("evaluation") == step and "role" not in record,
                             "Raw evaluation event order differs")
                    labels = sampled(record, row, draws)
                    greedy = record.get("greedy")
                    _require(type(greedy) is int and greedy >= 0, "Invalid greedy token")
                    gold = digits[int(str(row[0] * row[1])[-2])]
                    cell = curve[step]["cells"][q]
                    success = sum(labels)
                    metrics = dict(sampled=success / draws, greedy=int(greedy == gold),
                                   pass4=1 - math.comb(draws - success, 4) / math.comb(draws, 4))
                    if "valid" in cell:
                        metrics["valid"] = sum(token in digits for token in record["tokens"]) / draws
                    _require(all(math.isclose(cell[name], value, rel_tol=1e-12, abs_tol=1e-12)
                                 for name, value in metrics.items()),
                             "Evaluation metrics disagree with raw arithmetic labels")
                    evaluation_tokens += draws + 1
                checkpoint_offsets[step] = offsets[cursor]
        _require(cursor == len(records), "Unexpected unaccounted raw draws")
        _require(training_tokens == run["ledger"]["training"]
                 and evaluation_tokens == run["ledger"].get("evaluation", run["ledger"].get("eval")),
                 "Raw role token totals do not reconcile")

        expected_files = {"result.json", "ledger.json", "draws.jsonl"}
        checkpoint_receipts = []
        identities = {name: run[name] for name in PROOF_FIELDS}
        identities.update(seed=run["seed"], arm=run["arm"], preflight=preflight)
        for step in milestones:
            prefix = f"step-{step:03d}/"
            checkpoint = json.loads(archive.read(prefix + "manifest.json"))
            state = json.loads(archive.read(prefix + "state.json"))
            _require(checkpoint.get("format") == "trainable-checkpoint-v1"
                     and checkpoint.get("step") == step and checkpoint.get("identities") == identities,
                     "Checkpoint identities differ from the trajectory")
            _require(set(checkpoint.get("files", {})) == {"weights.pt", "optimizer.pt", "rng.pt", "state.json"},
                     "Incomplete checkpoint file manifest")
            for filename, digest in checkpoint["files"].items():
                _require(hashlib.sha256(archive.read(prefix + filename)).hexdigest() == digest,
                         "Checkpoint file digest mismatch")
            size = checkpoint_offsets[step]
            _require(state.get("draw_prefix_bytes") == size and raw_draws[:size].endswith(b"\n")
                     and hashlib.sha256(raw_draws[:size]).hexdigest() == checkpoint.get("rollout_sha256"),
                     "Checkpoint raw-prefix identity mismatch")
            expected_curve = [point for point in run["curve"] if point["step"] <= step]
            expected_updates = run["updates"][:step]
            expected_history = [u["rewards"] for u in expected_updates[-3:]]
            _require(state.get("step") == step and state.get("next_step") == step + 1
                     and state.get("cursor") == step * slots
                     and state.get("updates") == expected_updates
                     and state.get("curve") == expected_curve
                     and state.get("history") == expected_history
                     and state.get("generation_scheme") == "dev017-generation-v1",
                     "Checkpoint logical state differs from raw trajectory")
            checkpoint_ledger = state.get("ledger", {})
            checkpoint_evaluation = len(expected_curve) * len(evaluation) * (draws + 1)
            _require(checkpoint_ledger.get("pending") is None
                     and checkpoint_ledger.get("training") == step * scope["total_responses_per_update"]
                     and checkpoint_ledger.get("evaluation", checkpoint_ledger.get("eval")) == checkpoint_evaluation
                     and checkpoint_ledger.get("generated") == checkpoint_evaluation + step * scope["total_responses_per_update"],
                     "Checkpoint ledger does not reconcile")
            adapter = _weights_identity(archive.read(prefix + "weights.pt"), checkpoint["parameter_layout"])
            if step == 0:
                _require(adapter == run["initial_adapter"], "Initial checkpoint adapter differs")
            if step == scope["updates"]:
                _require(adapter == run.get("final_adapter", run.get("terminal_adapter")), "Final checkpoint adapter differs")
            expected_files.update(prefix + filename for filename in (*checkpoint["files"], "manifest.json"))
            checkpoint_receipts.append(dict(step=step, adapter_sha256=adapter, raw_prefix_bytes=size))
        _require(set(names) == expected_files, "Unexpected or missing archive files")
    return dict(run, archive_sha256=hashlib.sha256(raw_archive).hexdigest(),
                raw_draws_independently_verified=True, checkpoint_verification=checkpoint_receipts,
                probability_verification="Aggregate consistency and checkpoint identity; no fresh model forward")


def load_runs(directory):
    paths = sorted(set(directory.glob("*/result.json")) | set(directory.glob("runs/*/result.json")))
    _require(bool(paths), "No trajectory result.json files found")
    return [json.loads(path.read_text()) for path in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("research/dev017_protocol.json"))
    parser.add_argument("--proof", type=Path, help="Optional expected source/data/protocol identities")
    parser.add_argument("--archives", type=Path, help="Verify complete ZIP archives instead of extracted reports")
    parser.add_argument("--manifest", type=Path, help="Frozen arithmetic data manifest for ZIP verification")
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    spec = json.loads(raw)
    expected = json.loads(args.proof.read_text()) if args.proof else {}
    expected["protocol_sha256"] = hashlib.sha256(raw).hexdigest()
    if args.archives:
        runs = [verify_archive(path, spec, expected_proof=expected, manifest_path=args.manifest)
                for path in sorted(args.archives.glob("*.zip"))]
        runs = [run for run in runs if not run.get("preflight")]
    else:
        runs = load_runs(args.directory)
    result = compare(runs, spec, expected_proof=expected)
    output = args.output.resolve()
    root = Path(__file__).resolve().parents[1]
    _require(output.is_relative_to(root / "artifacts"), "Analysis output must stay in ignored artifacts/")
    _require(not output.exists(), "Preserve previous analysis; choose a fresh output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "completed_trajectories": result["completed_trajectories"],
                      "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
