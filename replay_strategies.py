"""Frozen, history-only replay allocation strategies. CPU only; no new generation.

Adds prefix-truncation-conditioned mix probabilities and a shrinkage-cost control.
No unparseable answer is relabeled, and no human audit label enters dispatch.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from random import Random

from replay_feasibility import (
    CHUNK, dispatch, fit_estimates, load_cache, load_plan, run_arm, simulate, state_key, transitions,
)

VERSION = "prefix-truncation-v1"
ARMS = ("pooled_cost", "token_cost", "shrinkage_cost", "prefix_probability", 4, 8, 12, 16)


def load_rows(path, prompts, cap):
    cache, coverage, digest = load_cache(path, prompts, cap)
    rows = {pid: [None] * 16 for pid in cache}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[row["prompt_id"]][row["completion_index"]] = row
    return cache, rows, coverage, digest


def feature(prefix):
    # This rule is fixed before evaluation. At least half the observed outputs hit cap.
    return "high_truncation" if 2 * sum(row["truncated"] for row in prefix) >= len(prefix) else "low_truncation"


def fit_strategies(cache, rows, minimum=6, strength=6.0):
    if minimum < 1 or strength <= 0:
        raise ValueError("Support and shrinkage strength must be positive")
    estimates = fit_estimates(cache, minimum)
    cells = defaultdict(list)
    for pid, count, outcome, _, following in transitions(cache):
        if not count or state_key(count, outcome) not in estimates:
            continue
        key = state_key(count, outcome) + ":" + feature(rows[pid][:count])
        cells[key].append((pid, any(reward != outcome for _, reward in following)))
    tables = {}
    for key, values in cells.items():
        base = estimates[key.rsplit(":", 1)[0]]["mix_probability"]
        supported = len({pid for pid, _ in values}) >= minimum
        tables[key] = dict(
            prompts=len({pid for pid, _ in values}), observations=len(values),
            successes=sum(mixed for _, mixed in values), supported=supported,
            mix_probability=(sum(mixed for _, mixed in values) + strength * base) / (len(values) + strength)
            if supported else base,
        )
    return dict(version=VERSION, estimates=estimates, feature_tables=tables,
                min_support=minimum, prior_strength=strength, cost_weight=0.5)


def run_strategy(cache, rows, order, frozen, plan, arm):
    if arm not in ("shrinkage_cost", "prefix_probability"):
        return run_arm(cache, order, frozen["estimates"], plan, arm)
    visible = {}
    scores = []
    selection_diagnostics = []

    def reveal(pid, count):
        # Metadata become available only when the existing simulator dispatches a chunk.
        visible[pid] = rows[pid][:count + CHUNK]
        return cache[pid][count:count + CHUNK]

    def select(actions, slots):
        ranked = []
        for action in actions:
            estimate = frozen["estimates"].get(action.key)
            if estimate is None:
                continue
            probability = estimate["mix_probability"]
            cost = estimate["pooled_tokens"]
            cell_key = None
            score = Fraction(estimate["mixed"], estimate["next_tokens"])
            if action.count:
                prefix = visible[order[action.position]][:action.count]
                if arm == "prefix_probability":
                    cell_key = action.key + ":" + feature(prefix)
                    cell = frozen["feature_tables"].get(cell_key, {})
                    if cell.get("supported", False):
                        probability = cell["mix_probability"]
                        score = Fraction(str(probability)) / Fraction(estimate["next_tokens"], estimate["observations"])
                else:
                    weight = frozen["cost_weight"]
                    exact_weight = Fraction(str(weight))
                    exact_cost = (exact_weight * Fraction(CHUNK * action.prior_tokens, action.count)
                                  + (1 - exact_weight) * Fraction(estimate["next_tokens"], estimate["observations"]))
                    cost = float(exact_cost)
                    score = Fraction(estimate["mixed"], estimate["observations"]) / exact_cost
            ranked.append((score, action))
            scores.append(dict(prompt_id=order[action.position], count=action.count,
                               probability=probability, cost=cost, feature_cell=cell_key))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].position))
        selected = [action for _, action in ranked[:slots]]
        reference = dispatch(actions, frozen["estimates"], "pooled_cost", slots)
        eligible = [a for a in actions if a.key in frozen["estimates"]]
        selection_diagnostics.append(dict(
            both_action_types=len({bool(a.count) for a in eligible}) == 2,
            changed=set(selected) != set(reference),
            changed_action_type=sum(bool(a.count) for a in selected) != sum(bool(a.count) for a in reference),
            selected=[dict(prompt_id=order[a.position], start=a.count) for a in selected],
            pooled_same_state=[dict(prompt_id=order[a.position], start=a.count) for a in reference],
        ))
        return selected

    result = simulate(order, reveal, frozen["estimates"], plan, "pooled_cost", selector=select)
    result["candidate_scores"] = scores
    result["selection_diagnostics"] = selection_diagnostics
    return result


def contrast_summary(run, rows):
    counts = dict(parseable_contrast=0, unparseable_only_negative=0, truncated_negative_groups=0,
                  initially_all_fail=0, initially_all_correct=0)
    for group in run["groups"]:
        if group["reason"] != "mixed":
            continue
        prefix = rows[group["prompt_id"]][:group["rollouts"]]
        negatives = [row for row in prefix if row["reward"] == 0]
        counts["parseable_contrast"] += any(row["verifier_status"] == "incorrect" for row in negatives)
        counts["unparseable_only_negative"] += all(row["verifier_status"] == "unparseable" for row in negatives)
        counts["truncated_negative_groups"] += any(row["truncated"] for row in negatives)
        first = {row["reward"] for row in prefix[:4]}
        counts["initially_all_fail"] += first == {0}
        counts["initially_all_correct"] += first == {1}
    counts["parseable_contrast_per_1000_tokens"] = 1000 * counts["parseable_contrast"] / run["generated_tokens"] if run["generated_tokens"] else 0
    return counts


def signature(run):
    return [(a["prompt_id"], a["start"]) for w in run["windows"] for r in w["rounds"] for a in r["actions"]]


def compare(cache, rows, frozen, plan, seeds):
    reports = []
    for seed in seeds:
        order = list(cache)
        Random(seed).shuffle(order)
        runs = {str(arm): run_strategy(cache, rows, order, frozen, plan, arm) for arm in ARMS}
        base = runs["pooled_cost"]
        used = [run["generated_tokens"] for run in runs.values()]
        for run in runs.values():
            run["contrast_sources"] = contrast_summary(run, rows)
            run["trajectory_differs_from_pooled"] = signature(run) != signature(base)
            run["yield_gain_over_pooled"] = run["yield_per_1000_tokens"] - base["yield_per_1000_tokens"]
        reports.append(dict(seed=seed, runs=runs, max_token_gap=max(used) - min(used),
                            all_near_budget=all(r["unused_tokens"] <= CHUNK * plan["max_new_tokens"] - 1 for r in runs.values())))
    return dict(reports=reports, caveats=[
        "All order seeds reuse the same prompts; they are not independent training runs.",
        "Parseable contrast is verifier metadata, not human-adjudicated correctness or learning value.",
        "Compare budget utilization and stream exhaustion before interpreting yield rankings.",
        "No claim of accuracy or empirical improvement follows from synthetic fixtures.",
    ])


def write_new(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "evaluate"))
    parser.add_argument("--plan", type=Path, default=Path("replay_feasibility.json"))
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[53, 59, 61, 67, 71])
    args = parser.parse_args()
    plan = load_plan(args.plan)
    if args.mode == "calibrate":
        cache, rows, coverage, digest = load_rows(args.rollouts, plan["calibration"], plan["max_new_tokens"])
        value = fit_strategies(cache, rows, max(6, plan["min_continuation_prompts"]))
        value.update(calibration_sha256=digest, calibration_ids=list(cache), plan=plan,
                     plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(), coverage=coverage)
    else:
        if args.frozen is None:
            parser.error("evaluate requires --frozen")
        frozen = json.loads(args.frozen.read_text())
        if frozen["version"] != VERSION or frozen["plan"] != plan:
            raise ValueError("Frozen version or plan mismatch")
        if not plan["held_out"]:
            raise ValueError("No held-out manifest: do not evaluate the calibration-only study in-sample")
        cache, rows, coverage, digest = load_rows(args.rollouts, plan["held_out"], plan["max_new_tokens"])
        if set(cache) & set(frozen["calibration_ids"]):
            raise ValueError("Calibration/evaluation overlap")
        value = compare(cache, rows, frozen, plan, args.order_seeds)
        value.update(scope="frozen_policy_held_out_replay", evaluation_sha256=digest,
                     calibration_sha256=frozen["calibration_sha256"], coverage=coverage,
                     frozen_sha256=hashlib.sha256(args.frozen.read_bytes()).hexdigest())
    write_new(args.output, value)
    print(args.output)


if __name__ == "__main__":
    main()
