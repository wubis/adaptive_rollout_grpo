"""DEV-006: frozen CPU-only full-eight allocation screen, with external timeout."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from random import Random
import resource
from statistics import median
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.budgeted_allocation import ARMS, Lookahead, fit_costs, simulate
from replay_strategies import load_rows

PROTOCOL = ROOT / "research/dev006_budgeted_allocation.json"
EXPECTED_PROTOCOL_SHA256 = 'edc4f03d7356541e9019a777771edeed0b40c35d754c7c2f7934a4a1fbf769b5'
SOURCES = ("methods/budgeted_allocation.py", "research/run_budgeted_allocation.py",
           "tests/test_budgeted_allocation.py", "replay_strategies.py", "replay_feasibility.py",
           "verifier.py", "verifier_v2.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Identity mismatch: {path}")


def check_output(path, *, existing=False):
    path = path.resolve()
    if not path.is_relative_to((ROOT/"artifacts").resolve()) or (path.exists() and not existing):
        raise ValueError("Use a new output directory under artifacts/")
    return path


def check_input_config(config, protocol):
    if (not config.get("calibration_only") or config.get("held_out")
            or config["verifier"] != protocol["scorer"]["version"]
            or config["max_new_tokens"] != protocol["environment"]["answer_token_cap"]):
        raise ValueError("Only the pinned calibration-only input is allowed")


def folds(ids, count=5, seed=307):
    ids = sorted(ids)
    Random(seed).shuffle(ids)
    return [ids[i::count] for i in range(count)]


def review_labels(path, rows, expected_hash):
    review = json.loads(path.read_text())
    if review["cache_sha256"] != expected_hash:
        raise ValueError("Review belongs to another response cache")
    clear, optimistic = {}, {}
    seen = set()
    for item in review["rows"]:
        key = item["prompt_id"], item["completion_index"]
        row = rows[key[0]][key[1]]
        if (key in seen or item["reviewed_reward"] not in (0, 1, None)
                or row["reward"] != item["recorded_reward"]
                or hashlib.sha256(row["completion"].encode()).hexdigest() != item["completion_sha256"]):
            raise ValueError("Review answer identity or label mismatch")
        seen.add(key)
        if item["reviewed_reward"] is not None:
            clear[key] = optimistic[key] = item["reviewed_reward"]
        else:
            optimistic[key] = 1
    return {"recorded": {}, "clear_corrections_only": clear, "unresolved_assumed_correct": optimistic}, seen


def annotate(run, rows, labels, reviewed=()):
    retained, erased, complete, covered = 0, 0, 0, 0
    for group in run["groups"]:
        if group["reason"] != "mixed":
            continue
        pid = group["prompt_id"]
        rewards = [labels.get((pid, i), rows[pid][i]["reward"]) for i in range(8)]
        mixed = 0 < sum(rewards) < 8
        retained += mixed
        erased += not mixed
        n_reviewed = sum((pid, i) in reviewed for i in range(8))
        covered += n_reviewed
        complete += n_reviewed == 8
    tokens = run["generated_tokens"]
    return dict(retained_mixed=retained, erased_mixed=erased, fully_reviewed_groups=complete,
                reviewed_retained_answers=covered, yield_per_1000=1000*retained/tokens if tokens else 0)


def compare(runs, comparator):
    candidate = [r for r in runs if r["arm"] == "budget_lookahead"]
    reference = {(r["fold"], r["seed"]): r for r in runs if r["arm"] == comparator}
    pairs = [(a, reference[a["fold"], a["seed"]]) for a in candidate]
    common = [(a, b) for a, b in pairs if a["target_reached"] and b["target_reached"]]
    seeds = {}
    for a, b in common:
        seed = seeds.setdefault(a["seed"], dict(common_folds=0, candidate_tokens=0, control_tokens=0))
        seed["common_folds"] += 1
        seed["candidate_tokens"] += a["generated_tokens"]
        seed["control_tokens"] += b["generated_tokens"]
    savings = [1-a["generated_tokens"]/b["generated_tokens"] for a, b in common]
    return dict(comparator=comparator, common_success_pairs=len(common),
                candidate_successes=sum(a["target_reached"] for a, _ in pairs),
                control_successes=sum(b["target_reached"] for _, b in pairs),
                candidate_only=sum(a["target_reached"] and not b["target_reached"] for a, b in pairs),
                control_only=sum(b["target_reached"] and not a["target_reached"] for a, b in pairs),
                median_paired_token_saving=median(savings) if savings else None,
                nonnegative_order_seeds=sum(s["common_folds"] >= 3 and s["candidate_tokens"] <= s["control_tokens"]
                                            for s in seeds.values()), seed_totals=seeds)


def assess(comparisons, changed_states, reversals, gates):
    if any(c["candidate_successes"] < c["control_successes"] for c in comparisons):
        return "stop_candidate"
    if any(c["common_success_pairs"] < gates["minimum_common_success_pairs_per_cache_and_comparator"]
           for c in comparisons):
        return "inconclusive"
    passed = (all(c["median_paired_token_saving"] >= gates["minimum_median_paired_token_saving"]
                  and c["nonnegative_order_seeds"] >= gates["minimum_nonnegative_order_seed_totals"]
                  for c in comparisons)
              and len(changed_states) >= gates["minimum_distinct_changed_uniform_states_per_cache_vs_sara"]
              and not reversals)
    return gates["passed_screen_status"] if passed else "stop_candidate"


def summaries(runs, ceilings):
    result = []
    for ceiling in ceilings:
        for arm in ARMS:
            selected = [r for r in runs if r["ceiling"] == ceiling and r["arm"] == arm]
            tokens = sum(r["generated_tokens"] for r in selected)
            successes = [r["generated_tokens"] for r in selected if r["target_reached"]]
            result.append(dict(ceiling=ceiling, arm=arm, runs=len(selected),
                target_successes=len(successes), generated_tokens=tokens,
                mixed_groups=sum(r["mixed_groups"] for r in selected),
                median_tokens_to_target=median(successes) if successes else None,
                unused_tokens=sum(r["unused_tokens"] for r in selected),
                stream_exhausted=sum(r["stop_reason"] == "stream_exhausted" for r in selected),
                discarded_answers=sum(g["rollouts"] for r in selected for g in r["groups"] if g["reason"] != "mixed"),
                retained_answers=sum(8*r["mixed_groups"] for r in selected),
                scenarios={s: dict(retained_mixed=sum(r["scenarios"][s]["retained_mixed"] for r in selected),
                    yield_per_1000=1000*sum(r["scenarios"][s]["retained_mixed"] for r in selected)/tokens if tokens else 0,
                    erased_mixed=sum(r["scenarios"][s]["erased_mixed"] for r in selected),
                    fully_reviewed_groups=sum(r["scenarios"][s]["fully_reviewed_groups"] for r in selected))
                    for s in selected[0]["scenarios"]}))
    return result


def screen(cache, rows, protocol, emit, scenarios=None, reviewed=()):
    started = time.monotonic()
    split, env = protocol["split"], protocol["environment"]
    results, manifests, planning = [], [], []
    for fold, ids in enumerate(folds(cache, split["folds"], split["fold_seed"])):
        test_ids = set(ids)
        fitting = {p: cache[p] for p in sorted(cache) if p not in test_ids}
        if len(fitting) != split["fit_questions_per_fold"] or len(ids) != split["evaluation_questions_per_fold"]:
            raise ValueError("Unexpected fold support")
        costs = fit_costs(fitting, protocol["cost_model"]["minimum_distinct_questions"])
        planners = {name: Lookahead(costs, global_cost=name == "lookahead_global_cost", cap=env["answer_token_cap"])
                    for name in ("budget_lookahead", "lookahead_global_cost")}
        manifests.append(dict(fold=fold, evaluation_ids=sorted(ids), costs=costs.record()))
        for seed in split["order_seeds"]:
            order = ids.copy()
            Random(seed).shuffle(order)
            for ceiling in env["token_ceilings"]:
                for arm in ARMS:
                    context = dict(fold=fold, seed=seed, ceiling=ceiling, arm=arm)
                    def reveal(pid, start, count):
                        if pid not in test_ids or start + count > 8:
                            raise AssertionError("Read outside dispatched evaluation prefix")
                        return cache[pid][start:start+count]
                    before = time.monotonic()
                    run = simulate(order, reveal, arm, ceiling, planner=planners.get(arm),
                                   target=env["target_mixed_groups"], cap=env["answer_token_cap"],
                                   event=lambda event: emit(dict(context, **event)))
                    run.update(context, elapsed_seconds=time.monotonic()-before,
                        unique_questions=len(run["groups"]),
                        scenarios={s: annotate(run, rows, labels, reviewed)
                                   for s, labels in (scenarios or {"recorded": {}}).items()})
                    results.append(run)
        for name, planner in planners.items():
            planning.append(dict(fold=fold, arm=name, **planner.value.cache_info()._asdict()))
            planner.value.cache_clear()
    checkpoint_summaries = summaries(results, env["token_ceilings"])
    full = [r for r in results if r["ceiling"] == env["primary_token_ceiling"]]
    comparisons = [compare(full, arm) for arm in protocol["evaluation"]["comparators"]]
    changed = sorted({(d["n"], d["s"]) for r in full if r["arm"] == "budget_lookahead"
                      for d in r["decisions"] if d["chosen"] != d["sara"]})
    primary = {r["arm"]: r for r in checkpoint_summaries if r["ceiling"] == env["primary_token_ceiling"]}
    reversals = []
    for control in protocol["evaluation"]["comparators"]:
        for scenario in primary[control]["scenarios"]:
            if scenario == "recorded":
                continue
            deltas = {s: primary["budget_lookahead"]["scenarios"][s]["yield_per_1000"]-
                         primary[control]["scenarios"][s]["yield_per_1000"] for s in ("recorded", scenario)}
            if deltas["recorded"] >= 0 and deltas[scenario] < 0:
                reversals.append(dict(comparator=control, scenario=scenario, deltas=deltas))
    ablation = {(r["fold"], r["seed"], r["ceiling"]): r for r in results if r["arm"] == "lookahead_global_cost"}
    signature = lambda r: [(a["prompt_id"], a["start"], a["count"]) for a in r["actions"]]
    return dict(manifests=manifests, runs=results, summary=checkpoint_summaries, comparisons=comparisons,
        changed_uniform_states=changed, review_reversals=reversals, planning=planning,
        differing_global_cost_traces=sum(signature(r) != signature(ablation[r["fold"], r["seed"], r["ceiling"]])
                                         for r in results if r["arm"] == "budget_lookahead"),
        elapsed_seconds=time.monotonic()-started,
        decision=assess(comparisons, changed, reversals, protocol["evaluation"]))


def worker(output):
    output = check_output(output, existing=True)
    check_hash(PROTOCOL, EXPECTED_PROTOCOL_SHA256)
    freeze = json.loads((output/"freeze.json").read_text())
    protocol = freeze["protocol"]
    if (freeze["protocol_sha256"] != EXPECTED_PROTOCOL_SHA256 or protocol != json.loads(PROTOCOL.read_text())
            or set(freeze["source_sha256"]) != set(SOURCES)):
        raise ValueError("Frozen protocol/source set mismatch")
    for name, expected in freeze["source_sha256"].items():
        check_hash(ROOT/name, expected)
    check_hash(PROTOCOL, freeze["protocol_sha256"])
    reports = {}
    with (output/"events.jsonl").open("x", buffering=1) as events:
        for cohort in ("historical-a100", "colab-l4"):
            directory = Path(freeze["input_root"])/cohort
            check_hash(directory/"config.json", protocol["inputs"]["config_sha256"])
            check_hash(directory/"rollouts.jsonl", protocol["inputs"][cohort])
            config = json.loads((directory/"config.json").read_text())
            check_input_config(config, protocol)
            cache, rows, _, _ = load_rows(directory/"rollouts.jsonl", config["calibration"], config["max_new_tokens"])
            if len(cache) != 60:
                raise ValueError("Expected sixty calibration questions")
            scenarios, reviewed = {"recorded": {}}, set()
            if cohort == "colab-l4":
                review = ROOT/"research/scorer_review.json"
                check_hash(review, protocol["inputs"]["partial_review_sha256"])
                scenarios, reviewed = review_labels(review, rows, protocol["inputs"][cohort])
            report = screen(cache, rows, protocol,
                lambda event: events.write(json.dumps(dict(cohort=cohort, **event))+"\n"), scenarios, reviewed)
            check_hash(directory/"rollouts.jsonl", protocol["inputs"][cohort])
            check_hash(directory/"config.json", protocol["inputs"]["config_sha256"])
            write_new(output/(cohort+"-report.json"), report)
            reports[cohort] = {k: v for k, v in report.items() if k not in ("runs", "manifests")}
    for name, expected in freeze["source_sha256"].items():
        check_hash(ROOT/name, expected)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    decisions = {report["decision"] for report in reports.values()}
    overall = ("stop_candidate" if "stop_candidate" in decisions else "inconclusive"
               if "inconclusive" in decisions else protocol["evaluation"]["passed_screen_status"])
    write_new(output/"summary.json", dict(scope="development proxy; no learning or independent confirmation",
        reports=reports, overall_decision=overall, can_advance=False, independent_scorer_adjudication="pending",
        new_model_tokens=0, optimizer_updates=0, gpu_allocations=0,
        peak_rss_bytes=rss if sys.platform == "darwin" else rss*1024,
        freeze_sha256=digest(output/"freeze.json")))


def supervise(command, log, seconds):
    with log.open("x") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            return process.wait(timeout=seconds), False
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return process.returncode, True


def execute(output, input_root):
    started = time.monotonic()
    check_hash(PROTOCOL, EXPECTED_PROTOCOL_SHA256)
    protocol = json.loads(PROTOCOL.read_text())
    if not protocol["execution_ready"]:
        raise ValueError("Protocol has not passed execution readiness")
    output = check_output(output)
    for name, expected in (("verifier_v2.py", protocol["scorer"]["source_sha256"]),
                           ("verifier.py", protocol["scorer"]["dependency_sha256"])):
        check_hash(ROOT/name, expected)
    output.mkdir(parents=True)
    write_new(output/"freeze.json", dict(protocol=protocol, protocol_sha256=digest(PROTOCOL),
        source_sha256={name: digest(ROOT/name) for name in SOURCES}, input_root=str(input_root.resolve()),
        source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        python=platform.python_version(), started_at_unix=time.time()))
    print(f"Frozen sources and protocol: {output}/freeze.json", flush=True)
    code, timed_out = supervise([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(output)],
        output/"worker.log", max(0.001, protocol["budget"]["cpu_wall_seconds"]-(time.monotonic()-started)))
    status = "timeout" if timed_out else "passed" if code == 0 else "failed"
    write_new(output/"execution.json", dict(status=status, returncode=code,
        elapsed_seconds=time.monotonic()-started, outstanding_reservations="inspect events.jsonl if interrupted"))
    if status != "passed":
        raise RuntimeError(f"Screen {status}; partial events retained under {output}")
    summary = json.loads((output/"summary.json").read_text())
    for cohort, report in summary["reports"].items():
        print(cohort, report["decision"], json.dumps(report["comparisons"]), flush=True)
    print(f"Completed in {time.monotonic()-started:.2f}s; zero new model tokens or optimizer updates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--input-root", type=Path, default=ROOT/"artifacts/inputs")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.output_dir:
        execute(args.output_dir, args.input_root)
    else:
        parser.error("--output-dir is required")
