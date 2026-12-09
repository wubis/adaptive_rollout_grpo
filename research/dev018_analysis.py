"""Offline raw-archive verification and prospective DEV-018 paired inference.

No model is loaded. Saved probabilities and behavior agreement are checked for
internal consistency; they are not independently recomputed model forwards.
Efficacy requires every registered arm/seed and verified raw checkpoint archive.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, stdev
import zipfile

from research.dev017_analysis import (
    METRICS, PROOF_FIELDS, _canonical, _digest, _finite, _probability,
    _quantile, _question_id, _question_ids, _require, _seeds, _weights_identity,
    sign_flip_p,
)

ARMS = ("fixed8", "vigor", "selective_third")
COMPARISONS = (("primary", "selective_third", "vigor"),
               ("secondary", "selective_third", "fixed8"),
               ("descriptive", "vigor", "fixed8"))


def generation_seed(seed, step, slot, phase, block):
    text = f"dev018-generation-v1:{seed}:{step}:{slot}:{phase}:{block}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) % 2**63


def _plain(value):
    return json.loads(_canonical(value))


def replay_update(update, arm):
    """Independently reconstruct plans from already acquired reward prefixes.

    The implementation does not call the production selector or collectors.
    Each event is (persisted plan, phase, dispatches), so raw verification can
    enforce that a plan was written before any corresponding response draw.
    """
    final = update.get("rewards")
    _require(isinstance(final, list) and len(final) == 8 and all(
        isinstance(row, list) and len(row) >= 2
        and all(type(r) is int and r in (0, 1) for r in row) for row in final),
        "Invalid retained eight reward groups")
    observed = [[] for _ in range(8)]
    active, selections, events = list(range(8)), [], []
    third = []

    def acquire(plan, phase):
        dispatches = []
        for slot in plan["active"]:
            draws = plan["draws_per_prompt"]
            for block, start in enumerate(range(0, draws, 4)):
                count = min(4, draws - start)
                offset = len(observed[slot])
                labels = final[slot][offset:offset + count]
                _require(len(labels) == count, "Retained prefix is too short for its plan")
                dispatches.append((slot, block, count, labels))
                observed[slot].extend(labels)
        events.append((plan, phase, dispatches))

    for index, scheduled in enumerate((2, 6) if arm == "fixed8" else (2, 4, 8, 16)):
        draws = scheduled - len(third) if arm == "selective_third" and index == 3 else scheduled
        plan = dict(index=index, active=list(active), draws_per_prompt=draws,
                    observed_rewards=_plain(observed),
                    previous_selection=selections[-1] if selections else None)
        phase = ("initial-probe" if index == 0 else "fixed-extension" if arm == "fixed8"
                 else f"vigor-round-{index + 1}")
        acquire(plan, phase)
        if arm == "fixed8":
            continue
        if arm == "selective_third" and index == 0:
            third = [i for i in active if len(set(observed[i])) == 1]
            extra = dict(kind="selective_third_probe", index=0, active=third[:],
                         draws_per_prompt=1, observed_rewards=_plain(observed),
                         final_expansion_draws=16 - len(third))
            acquire(extra, "vigor-third-probe")
        if index < 3:
            variances = {i: Fraction(sum(observed[i]) * (len(observed[i]) - sum(observed[i])),
                                     len(observed[i]) ** 2) for i in active}
            selected = sorted(sorted(active, key=lambda i: (-variances[i], i))[:len(active) // 2])
            selections.append(dict(active=active[:], next_active=selected,
                                   variances=[[variances[i].numerator, variances[i].denominator]
                                              for i in active], rescued=None, displaced=None))
            active = selected
    _require(observed == final, "Final groups contain omitted or unplanned responses")
    counts = list(map(len, final))
    _require(sum(counts) == 64 and update.get("final_counts") == counts,
             "Final retained counts do not total exactly64")
    _require(update.get("rounds") == [event[0] for event in events]
             and update.get("selections") == selections
             and update.get("third_probe_slots") == third,
             "Allocation plans differ from observed-prefix reconstruction")
    if arm == "vigor":
        _require(sorted(counts) == [2, 2, 2, 2, 6, 6, 14, 30], "VIGOR schedule differs")
    return events


def validate_run(run, spec, *, expected_proof=None):
    _require(run.get("arm") in ARMS and run.get("seed") in _seeds(spec), "Unexpected arm or seed")
    _require(tuple(spec["arms"]) == ARMS and spec["prompts_per_update"] == 8
             and spec["total_responses_per_update"] == 64
             and spec["same_learner"]["answer_cap"] == 1,
             "Unsupported registered one-action dimensions")
    for name in PROOF_FIELDS:
        _require(_digest(run.get(name)), f"Missing or invalid {name}")
        if expected_proof and name in expected_proof:
            _require(run[name] == expected_proof[name], f"Mismatched {name}")
    _require(run.get("status") == "complete", "Trajectory is incomplete")
    _require(_digest(run.get("initial_adapter")) and _digest(run.get("final_adapter")),
             "Invalid adapter identities")
    _require(run["initial_adapter"] != run["final_adapter"], "Adapter parameters did not change")
    steps, target = spec["updates"], spec["training_generated_token_target"]
    _require(target == steps * 64, "Training target does not equal update budget")
    updates = run.get("updates")
    _require(isinstance(updates, list) and len(updates) == steps, "Incomplete update sequence")
    counts = Counter()
    training_seconds = 0.
    for step, update in enumerate(updates, 1):
        _require(update.get("step") == step, "Noncontiguous update sequence")
        replay_update(update, run["arm"])
        _require(update.get("generated") == 64 and update.get("optimized") == 64,
                 "Generated/optimized training tokens differ from64")
        _require(_finite(update.get("max_logprob_error"))
                 and 0 <= update["max_logprob_error"] <= .01,
                 "Invalid behavior log-probability agreement")
        _require(all(_finite(update.get(k)) for k in ("gradient", "loss"))
                 and update["gradient"] >= 0, "Nonfinite learner update")
        mixed = sum(len(set(row)) > 1 for row in update["rewards"])
        _require(update.get("mixed") == mixed and (not mixed or update["gradient"] > 0),
                 "Mixed-group gradient audit failed")
        for name in ("generation_seconds", "update_seconds"):
            _require(_finite(update.get(name)) and update[name] >= 0, "Invalid training duration")
            training_seconds += update[name]
        counts.update(update["final_counts"])
    _require(training_seconds > 0, "Training duration must be positive")
    checkpoints = spec["evaluation_training_token_checkpoints"]
    _require(checkpoints[0] == 0 and checkpoints[-1] == target
             and checkpoints == sorted(set(checkpoints))
             and all(type(n) is int and n % 64 == 0 for n in checkpoints),
             "Invalid registered evaluation checkpoints")
    curve, ids = run.get("curve"), None
    questions = spec["data"]["held_out_development_questions"]
    _require(isinstance(curve, list) and len(curve) == len(checkpoints), "Incomplete evaluation curve")
    for point, tokens in zip(curve, checkpoints, strict=True):
        _require(point.get("train_tokens") == tokens and point.get("step") == tokens // 64,
                 "Evaluation is not at registered actual spend")
        cells = point.get("cells")
        _require(isinstance(cells, list) and len(cells) == questions, "Incomplete evaluation cells")
        current = _question_ids(run, point)
        _require(ids is None or ids == current, "Evaluation ordering changed")
        ids = current
        for metric in METRICS:
            values = [cell.get(metric) for cell in cells]
            _require(all(_finite(v) for v in values) and _finite(point.get(metric)),
                     f"Invalid {metric}")
            _require(all(v >= -1e-6 for v in values) if metric == "kl"
                     else all(_probability(v) for v in values), f"Out-of-range {metric}")
            _require(math.isclose(point[metric], mean(values), rel_tol=1e-8, abs_tol=1e-10),
                     f"Aggregate {metric} differs from cells")
        for cell in cells:
            _require(_finite(cell.get("reference_logp")) and cell["reference_logp"] <= 1e-6
                     and math.isclose(math.exp(cell["reference_logp"]), cell["expected"],
                                      rel_tol=1e-7, abs_tol=1e-10), "Saved probability/logp mismatch")
            _require(_probability(cell.get("digit_mass"))
                     and _probability(cell.get("conditional_digit_accuracy"))
                     and math.isclose(cell["digit_mass"] * cell["conditional_digit_accuracy"],
                                      cell["expected"], rel_tol=1e-7, abs_tol=1e-10),
                     "Conditional digit probability mismatch")
    evaluation = len(checkpoints) * questions * (spec["evaluation_draws_per_prompt"]
                                                 + spec["evaluation_greedy_per_prompt"])
    ledger = run.get("ledger", {})
    _require("pending" in ledger and ledger["pending"] is None
             and ledger.get("training") == target and ledger.get("evaluation") == evaluation
             and ledger.get("generated") == target + evaluation
             and ledger.get("limit") == target + evaluation,
             "Terminal role ledger does not reconcile")
    _require(type(run.get("peak_bytes")) is int and 0 < run["peak_bytes"]
             < spec["resource_envelope"]["max_peak_gib"] * 2**30,
             "Registered peak-memory ceiling violated")
    for name in ("logical_input", "shared_input"):
        _require(type(ledger.get(name)) is int and ledger[name] > 0, "Missing input accounting")
    _require(ledger["logical_input"] >= ledger["shared_input"], "Physical/logical input mismatch")
    area = sum((b["train_tokens"] - a["train_tokens"]) * (a["expected"] + b["expected"]) / 2
               for a, b in zip(curve, curve[1:]))
    return dict(seed=run["seed"], arm=run["arm"], training_tokens=target,
                optimized_training_tokens=target, evaluation_tokens=evaluation,
                generated_tokens=target + evaluation, training_seconds=training_seconds,
                logical_input_tokens=ledger["logical_input"], physical_input_tokens=ledger["shared_input"],
                group_size_counts={str(k): v for k, v in sorted(counts.items())},
                final_expected=curve[-1]["expected"], final_greedy=curve[-1]["greedy"],
                final_sampled=curve[-1]["sampled"], final_pass4=curve[-1]["pass4"],
                final_kl=curve[-1]["kl"], normalized_expected_auc=area / target,
                initial_adapter=run["initial_adapter"], final_adapter=run["final_adapter"],
                peak_bytes=run["peak_bytes"],
                initial_parameters_changed=True, evaluation_ids=ids)


def verify_archive(path, spec, *, expected_proof=None, manifest_path=None):
    """Verify raw event ordering, independent decimal labels and checkpoint bytes."""
    raw_archive = Path(path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw_archive)) as archive:
        names = archive.namelist()
        _require(len(names) == len(set(names)) and all(not n.startswith("/")
                 and ".." not in Path(n).parts and "\\" not in n for n in names),
                 "Unsafe or duplicate archive members")
        run = json.loads(archive.read("result.json"))
        _require(json.loads(archive.read("ledger.json")) == run["ledger"], "Archived ledger differs")
        scope = _plain(spec)
        preflight = run.get("preflight") is True
        if preflight:
            _require(run["seed"] == spec["preflight"]["seed"]
                     and run["arm"] == spec["preflight"]["arm"], "Unregistered preflight")
            scope.update(seeds=[run["seed"], *_seeds(spec)], updates=1,
                         training_generated_token_target=64,
                         evaluation_training_token_checkpoints=[0, 64])
            scope["data"]["held_out_development_questions"] = spec["preflight"]["evaluation_questions"]
        validate_run(run, scope, expected_proof=expected_proof)
        data_raw = Path(manifest_path or spec["data"]["manifest"]).read_bytes()
        _require(hashlib.sha256(data_raw).hexdigest() == run["data_sha256"], "Frozen manifest differs")
        data = json.loads(data_raw)
        order = list(data["preflight"] if preflight else data["train"])
        Random(run["seed"]).shuffle(order)
        evaluation = data["preflight"] if preflight else data["evaluation"]
        _require(run.get("train_order_ids") == [_question_id(r) for r in order], "Training order differs")
        _require(run.get("evaluation_ids") == [_question_id(r) for r in evaluation], "Held-out rows differ")
        digits = run.get("digit_ids")
        _require(isinstance(digits, list) and len(digits) == 10 and len(set(digits)) == 10
                 and all(type(v) is int and v >= 0 for v in digits), "Invalid canonical digit IDs")
        raw = archive.read("draws.jsonl")
        lines = raw.splitlines(keepends=True)
        records, offsets = [json.loads(line) for line in lines], [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        cursor = training_tokens = evaluation_tokens = 0
        checkpoint_offsets, initial_tokens = {}, []

        def take():
            nonlocal cursor
            _require(cursor < len(records), "Incomplete raw draw prefix")
            record = records[cursor]
            cursor += 1
            _require(isinstance(record, dict), "Invalid raw record")
            return record

        def labels(record, row, count):
            _require(record.get("row") == row, "Raw prompt row differs")
            tokens = record.get("tokens")
            _require(isinstance(tokens, list) and len(tokens) == count
                     and all(type(t) is int and t >= 0 for t in tokens), "Invalid raw tokens")
            # Decimal text extraction is independent of trainer floor(a*b/10)%10.
            gold = digits[int(str(row[0] * row[1])[-2])]
            return [int(t == gold) for t in tokens]

        milestones = [n // 64 for n in scope["evaluation_training_token_checkpoints"]]
        curve = {point["step"]: point for point in run["curve"]}
        for step in range(scope["updates"] + 1):
            if step:
                update = run["updates"][step - 1]
                for plan, phase, dispatches in replay_update(update, run["arm"]):
                    _require(take() == dict(role="round", step=step, arm=run["arm"], **plan),
                             "Round plan was not persisted before matching draws")
                    for slot, block, count, expected_labels in dispatches:
                        record = take()
                        _require(record.get("role") == "training" and record.get("step") == step
                                 and record.get("slot") == slot and record.get("phase") == phase
                                 and record.get("block") == block
                                 and record.get("seed") == generation_seed(run["seed"], step, slot, phase, block),
                                 "Raw training order or RNG seed differs")
                        actual = labels(record, order[(step - 1) * 8 + slot], count)
                        _require(actual == expected_labels == record.get("rewards"),
                                 "Raw rewards disagree with independent decimal scorer")
                        training_tokens += count
                        if step == 1 and phase == "initial-probe":
                            initial_tokens.append(record["tokens"])
                decision = take()
                expected_decision = dict(role="decision", step=step, arm=run["arm"],
                    **{k: update[k] for k in ("final_counts", "rounds", "selections", "third_probe_slots")})
                _require(decision == expected_decision, "Raw and aggregate final decision differ")
                _require(update.get("prompt_ids") == [_question_id(r) for r in order[(step - 1) * 8:step * 8]],
                         "Update prompt IDs differ")
            if step in milestones:
                for q, row in enumerate(evaluation):
                    record = take()
                    _require(record.get("evaluation") == step and "role" not in record,
                             "Raw evaluation order differs")
                    observed = labels(record, row, scope["evaluation_draws_per_prompt"])
                    greedy = record.get("greedy")
                    _require(type(greedy) is int and greedy >= 0, "Invalid greedy token")
                    count, n = sum(observed), len(observed)
                    gold = digits[int(str(row[0] * row[1])[-2])]
                    expected = dict(sampled=count / n, greedy=int(greedy == gold),
                                    pass4=1 - math.comb(n - count, 4) / math.comb(n, 4),
                                    valid=sum(t in digits for t in record["tokens"]) / n)
                    cell = curve[step]["cells"][q]
                    _require(all(math.isclose(cell[k], v, rel_tol=1e-12, abs_tol=1e-12)
                                 for k, v in expected.items()), "Raw evaluation metrics differ")
                    evaluation_tokens += n + 1
                checkpoint_offsets[step] = offsets[cursor]
        _require(cursor == len(records), "Unexpected unaccounted raw events")
        _require(training_tokens == run["ledger"]["training"]
                 and evaluation_tokens == run["ledger"]["evaluation"], "Raw role totals differ")
        identities = {name: run[name] for name in PROOF_FIELDS}
        identities.update(seed=run["seed"], arm=run["arm"], preflight=preflight)
        expected_files = {"result.json", "ledger.json", "draws.jsonl"}
        receipts = []
        for step in milestones:
            prefix = f"step-{step:03d}/"
            manifest = json.loads(archive.read(prefix + "manifest.json"))
            state = json.loads(archive.read(prefix + "state.json"))
            _require(manifest.get("format") == "trainable-checkpoint-v1"
                     and manifest.get("step") == step and manifest.get("identities") == identities,
                     "Checkpoint identity differs")
            files = manifest.get("files", {})
            _require(set(files) == {"weights.pt", "optimizer.pt", "rng.pt", "state.json"},
                     "Incomplete checkpoint manifest")
            for filename, digest in files.items():
                _require(hashlib.sha256(archive.read(prefix + filename)).hexdigest() == digest,
                         "Checkpoint file digest mismatch")
            size = checkpoint_offsets[step]
            _require(state.get("draw_prefix_bytes") == size and raw[:size].endswith(b"\n")
                     and hashlib.sha256(raw[:size]).hexdigest() == manifest.get("rollout_sha256"),
                     "Checkpoint raw prefix mismatch")
            expected_curve = [p for p in run["curve"] if p["step"] <= step]
            _require(state.get("step") == step and state.get("next_step") == step + 1
                     and state.get("cursor") == step * 8 and state.get("updates") == run["updates"][:step]
                     and state.get("curve") == expected_curve
                     and state.get("generation_scheme") == "dev018-generation-v1",
                     "Checkpoint logical state differs")
            ledger = state.get("ledger", {})
            eval_count = len(expected_curve) * len(evaluation) * 9
            _require("pending" in ledger and ledger["pending"] is None
                     and ledger.get("training") == step * 64
                     and ledger.get("evaluation") == eval_count
                     and ledger.get("generated") == step * 64 + eval_count,
                     "Checkpoint role ledger differs")
            adapter = _weights_identity(archive.read(prefix + "weights.pt"), manifest["parameter_layout"])
            if step in (0, scope["updates"]):
                _require(adapter == run["initial_adapter" if step == 0 else "final_adapter"],
                         "Checkpoint adapter identity differs")
            receipts.append(dict(step=step, adapter_sha256=adapter, raw_prefix_bytes=size))
            expected_files.update(prefix + name for name in (*files, "manifest.json"))
        _require(set(names) == expected_files, "Unexpected or missing archive files")
    return dict(run, archive_sha256=hashlib.sha256(raw_archive).hexdigest(),
                raw_draws_independently_verified=True, checkpoint_verification=receipts,
                initial_probe_tokens=initial_tokens,
                probability_verification="Saved logp/probability consistency and checkpoint identity; no fresh forward")


def _interval(values):
    _require(len(values) == 6 and all(_finite(v) for v in values), "Six paired seeds required")
    sd = stdev(values)
    margin = 2.5705818356 * sd / math.sqrt(6)
    return sd, [mean(values) - margin, mean(values) + margin]


def compare(runs, spec, *, expected_proof=None):
    """Only a complete raw-verified 3x6 family can produce efficacy inference."""
    seeds = _seeds(spec)
    _require(len(seeds) == 6 and tuple(spec["arms"]) == ARMS, "Registered six-seed family required")
    expected = {(seed, arm) for seed in seeds for arm in ARMS}
    by, summaries = {}, {}
    for run in runs:
        key = run.get("seed"), run.get("arm")
        _require(key in expected and key not in by, "Unexpected or duplicate trajectory")
        _require(run.get("raw_draws_independently_verified") is True,
                 "Full raw archive verification required before efficacy")
        summaries[key] = validate_run(run, spec, expected_proof=expected_proof)
        by[key] = run
    _require(set(by) == expected, f"Incomplete registered family: missing {sorted(expected - set(by))}")
    first = by[seeds[0], ARMS[0]]
    ids = summaries[seeds[0], ARMS[0]]["evaluation_ids"]
    proof = {k: first[k] for k in PROOF_FIELDS}
    for key, run in by.items():
        _require(all(run[k] == proof[k] for k in PROOF_FIELDS), "Source/config/data identities differ")
        _require(summaries[key]["evaluation_ids"] == ids, "Held-out ordering differs")
    for seed in seeds:
        group = [by[seed, arm] for arm in ARMS]
        _require(len({r["initial_adapter"] for r in group}) == 1, "Paired initialization differs")
        _require(all(r.get("initial_probe_tokens") == group[0].get("initial_probe_tokens")
                     and len(r.get("initial_probe_tokens", [])) == 8 for r in group),
                 "Step1 common initial token pairs differ")
        initial = group[0]["curve"][0]["cells"]
        _require(all(all(math.isclose(a["expected"], b["expected"], rel_tol=1e-8, abs_tol=1e-10)
                         for a, b in zip(initial, r["curve"][0]["cells"], strict=True)) for r in group),
                 "Initial paired probabilities differ")
    results, question_effects = {}, {}
    for name, treatment, control in COMPARISONS:
        rows = [[100 * (a["expected"] - b["expected"])
                 for a, b in zip(by[s, treatment]["curve"][-1]["cells"],
                                 by[s, control]["curve"][-1]["cells"], strict=True)] for s in seeds]
        values = list(map(mean, rows))
        sd, interval = _interval(values)
        p = sign_flip_p(values)
        ratios = [summaries[s, treatment]["training_seconds"] / summaries[s, control]["training_seconds"]
                  for s in seeds]
        _, time_interval = _interval(ratios)
        gate = mean(values) >= spec["meaningful_effect_pp"] and interval[0] > 0 and p <= .05
        eligible = name == "primary" or (name == "secondary" and results["primary"]["favorable"])
        favorable = bool(eligible and gate)
        results[name] = dict(treatment=treatment, control=control,
            paired_seed_differences_pp=values, mean_pp=mean(values), sample_sd_pp=sd,
            seed_t_interval_pp=interval, sign_flip_p=p, test_eligible=eligible,
            descriptive_gate_pass=gate, favorable=favorable,
            paired_training_time_ratios=ratios, mean_training_time_ratio=mean(ratios),
            training_time_ratio_seed_t_interval=time_interval,
            wall_time_efficiency_gate_pass=bool(favorable and mean(ratios) <= 1.05))
        question_effects[name] = [mean(row[q] for row in rows) for q in range(len(ids))]
    rng = Random(spec["bootstrap_seed"])
    bootstrap = {name: [] for name in results}
    repeats = spec["bootstrap_replicates"]
    _require(type(repeats) is int and repeats >= 100, "Invalid bootstrap repetitions")
    for _ in range(repeats):
        indices = [rng.randrange(len(ids)) for _ in ids]
        for name, values in question_effects.items():
            bootstrap[name].append(mean(values[i] for i in indices))
    for name, values in bootstrap.items():
        ordered = sorted(values)
        results[name]["conditional_question_interval_pp"] = [_quantile(ordered, .025), _quantile(ordered, .975)]
    return dict(status="complete_raw_verified", scope=spec["scope"], proof=proof,
        seeds=seeds, arms=list(ARMS), completed_trajectories=len(by), evaluation_questions=len(ids),
        comparisons=results,
        summaries=[{k: v for k, v in summaries[s, a].items() if k != "evaluation_ids"}
                   for s in seeds for a in ARMS],
        total_training_tokens=sum(v["training_tokens"] for v in summaries.values()),
        total_optimized_training_tokens=sum(v["optimized_training_tokens"] for v in summaries.values()),
        total_evaluation_tokens=sum(v["evaluation_tokens"] for v in summaries.values()),
        total_generated_tokens=sum(v["generated_tokens"] for v in summaries.values()),
        raw_draws_independently_verified=True, archive_sha256=[by[s, a]["archive_sha256"] for s in seeds for a in ARMS],
        inference=dict(seed_unit="paired training seed; n6", question_unit="whole held-out question",
            bootstrap_replicates=repeats, conditional_bootstrap=True,
            minimum_two_sided_sign_flip_p=2 / 2**6,
            multiplicity="Fixed sequence primary, then secondary only after primary passes; descriptive contrast excluded",
            sign_flip_assumption="Paired differences symmetric/exchangeable under null; not distribution-free for a mean-null",
            interpretation="Low-power arithmetic-only diagnostic; no long-form efficacy or population gain>=3pp proof",
            probability_limit="No fresh model forward; checkpoint bytes and saved probability/logp consistency verified",
            input_accounting_limit="Saved physical/logical input ledger values checked; prompts not independently retokenized"))


def analyze(paths, spec, *, expected_proof, manifest_path=None):
    verified = [verify_archive(path, spec, expected_proof=expected_proof, manifest_path=manifest_path)
                for path in paths]
    result = compare([r for r in verified if not r.get("preflight")], spec, expected_proof=expected_proof)
    preflight = [r for r in verified if r.get("preflight")]
    _require(len(preflight) == 1, "Exactly one verified preflight archive required")
    result["verified_preflight_generated_tokens"] = sum(r["ledger"]["generated"] for r in preflight)
    result["total_verified_generated_tokens_including_preflight"] = (
        result["total_generated_tokens"] + result["verified_preflight_generated_tokens"])
    _require(result["verified_preflight_generated_tokens"] == spec["preflight"]["generated_tokens"]
             and result["total_verified_generated_tokens_including_preflight"]
             == spec["resource_envelope"]["expected_generated_tokens"]
             <= spec["resource_envelope"]["max_generated_tokens"],
             "Complete-family resource envelope does not reconcile")
    return result


def markdown(report):
    lines = [f"DEV-018: {report['status']}. All{report['completed_trajectories']} registered trajectories verified.", ""]
    for name, result in report["comparisons"].items():
        low, high = result["seed_t_interval_pp"]
        lines.append(f"- {name}: {result['treatment']} minus {result['control']} {result['mean_pp']:+.3f}pp; "
                     f"paired-seed95%CI[{low:+.3f},{high:+.3f}], sign-flip p={result['sign_flip_p']:.5f}; "
                     f"eligible={result['test_eligible']}, favorable={result['favorable']}; "
                     f"mean training-time ratio={result['mean_training_time_ratio']:.3f}.")
    lines += ["", "Six paired seeds remain a low-power arithmetic-only diagnostic. Whole-question intervals condition on these trained policies. "
              "Sign-flip inference assumes null symmetry/exchangeability. Saved probabilities were not recomputed by a fresh model forward."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("research/dev018_protocol.json"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    spec = json.loads(raw)
    registration = json.loads(args.registration.read_text())
    root = Path(__file__).resolve().parents[1]
    for name, digest in registration["files"].items():
        path = root / name
        _require(path.resolve().is_relative_to(root) and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                 f"Registered source changed: {name}")
    proof = registration["proof"]
    _require(proof["protocol_sha256"] == hashlib.sha256(raw).hexdigest(), "Registered protocol changed")
    _require(proof["source_digest"] == registration["source_digest"], "Registered source identity differs")
    paths = sorted(args.archives.glob("*.zip"))
    _require(bool(paths), "No complete trajectory ZIP archives found")
    report = analyze(paths, spec, expected_proof=proof, manifest_path=args.manifest)
    for path, content in ((args.output, json.dumps(report, indent=2, allow_nan=False) + "\n"),
                          (args.markdown, markdown(report))):
        if path is None:
            continue
        path = path.resolve()
        _require(path.is_relative_to(root / "artifacts") and not path.exists(),
                 "Preserve outputs in a fresh ignored artifacts/ path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    print(markdown(report))


if __name__ == "__main__":
    main()
