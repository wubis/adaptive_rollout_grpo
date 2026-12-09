from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from methods.allocation_bridge import ObservedBlock
from methods.vigor_allocation import collect_selective_third_update, collect_vigor_update
from research.dev018_analysis import (
    analyze, compare, generation_seed, replay_update, validate_run, verify_archive,
)


class Accounting:
    def admit_update(self, count, cap):
        assert count == 64 and cap == 1

    def reserve(self, *args):
        pass

    def settle(self, lengths):
        pass


def update_fixture(arm):
    cursors = [0] * 8

    def collect(slot, phase, block, count):
        labels = []
        for _ in range(count):
            n = cursors[slot]
            # Initially mixed slots0/4; initially uniform elsewhere, with some
            # newly mixed third responses and uneven subsequent group sizes.
            labels.append(int((n + slot) % 2 == 0) if slot % 4 == 0 or n >= 2 else 0)
            cursors[slot] += 1
        return ObservedBlock(slot, tuple(range(count)), tuple(labels), (1,) * count)

    if arm == "fixed8":
        # Construct this simple reference without importing the GPU worker.
        labels = [[] for _ in range(8)]
        rounds = []
        for index, count in enumerate((2, 6)):
            rounds.append(dict(index=index, active=list(range(8)), draws_per_prompt=count,
                               observed_rewards=deepcopy(labels), previous_selection=None))
            for slot in range(8):
                labels[slot].extend(collect(slot, "", 0, count).rewards)
        result = dict(final_counts=[8] * 8, rounds=rounds, selections=[], third_probe_slots=[], rewards=labels)
    else:
        fn = collect_vigor_update if arm == "vigor" else collect_selective_third_update
        acquired = fn(8, collect, Accounting(), lambda _: None, cap=1, seed=401, step=1)
        result = dict(final_counts=list(acquired.final_counts),
                      rounds=[p.as_dict() for p in acquired.rounds],
                      selections=[s.as_dict() for s in acquired.selections],
                      third_probe_slots=list(acquired.third_probe_slots), rewards=acquired.rewards)
    result.update(step=1, generated=64, optimized=64, max_logprob_error=0., mixed=sum(
        len(set(row)) > 1 for row in result["rewards"]), gradient=.1, loss=0.,
        generation_seconds=1., update_seconds=1.)
    return json.loads(json.dumps(result))


def fixture():
    spec = dict(scope="tiny arithmetic-only fixture", seeds=[401, 419, 443, 461, 487, 503],
                arms=["fixed8", "vigor", "selective_third"], prompts_per_update=8,
                total_responses_per_update=64, updates=1, training_generated_token_target=64,
                evaluation_training_token_checkpoints=[0, 64], evaluation_draws_per_prompt=8,
                evaluation_greedy_per_prompt=1, meaningful_effect_pp=3,
                bootstrap_seed=1801801, bootstrap_replicates=1000,
                same_learner={"answer_cap": 1}, data={"held_out_development_questions": 2},
                resource_envelope={"max_peak_gib": 13.5})
    runs = []
    for seed in spec["seeds"]:
        for arm in spec["arms"]:
            curve = []
            for step in (0, 1):
                cells = []
                for q in range(2):
                    p = .2 + (.1 if step and arm == "selective_third" and q == 1 else 0)
                    cells.append(dict(expected=p, greedy=0, sampled=.25, pass4=1 - 15 / 70,
                                      kl=.01 if step else 0., reference_logp=math.log(p),
                                      digit_mass=.5, conditional_digit_accuracy=p / .5, valid=.25))
                curve.append(dict(step=step, train_tokens=64 * step, cells=cells,
                                  **{k: sum(c[k] for c in cells) / 2 for k in cells[0]}))
            runs.append(dict(arm=arm, seed=seed, initial_adapter="1" * 64, final_adapter="2" * 64,
                protocol_sha256="a" * 64, source_digest="b" * 64, data_sha256="c" * 64,
                status="complete", evaluation_ids=["q1", "q2"], updates=[update_fixture(arm)], curve=curve,
                ledger=dict(training=64, evaluation=36, generated=100, limit=100, pending=None,
                            logical_input=1000, shared_input=100),
                peak_bytes=1024,
                raw_draws_independently_verified=True, initial_probe_tokens=[[10, 11]] * 8,
                archive_sha256="d" * 64))
    return runs, spec


class AnalysisTests(unittest.TestCase):
    def test_six_seed_complete_family_and_prospective_gate(self):
        runs, spec = fixture()
        report = compare(runs, spec)
        result = report["comparisons"]["primary"]
        self.assertEqual(report["completed_trajectories"], 18)
        self.assertEqual(report["total_generated_tokens"], 1800)
        self.assertAlmostEqual(result["mean_pp"], 5.)
        self.assertEqual(result["sign_flip_p"], .03125)
        self.assertTrue(result["favorable"])
        self.assertTrue(report["comparisons"]["secondary"]["test_eligible"])
        self.assertTrue(report["comparisons"]["secondary"]["favorable"])
        self.assertFalse(report["comparisons"]["descriptive"]["test_eligible"])
        self.assertEqual(result["conditional_question_interval_pp"], [0., 10.000000000000004])

    def test_secondary_not_eligible_when_primary_fails(self):
        runs, spec = fixture()
        # Both progressive methods beat fixed8, but their primary difference0.
        for seed in spec["seeds"]:
            src = next(r for r in runs if r["seed"] == seed and r["arm"] == "selective_third")
            dst = next(r for r in runs if r["seed"] == seed and r["arm"] == "vigor")
            dst["curve"] = deepcopy(src["curve"])
        report = compare(runs, spec)
        self.assertFalse(report["comparisons"]["primary"]["favorable"])
        secondary = report["comparisons"]["secondary"]
        self.assertTrue(secondary["descriptive_gate_pass"])
        self.assertFalse(secondary["test_eligible"])
        self.assertFalse(secondary["favorable"])

    def test_missing_duplicate_or_unverified_runs_cannot_report_efficacy(self):
        runs, spec = fixture()
        with self.assertRaisesRegex(ValueError, "Incomplete registered family"):
            compare(runs[:-1], spec)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare(runs + [runs[0]], spec)
        runs[0]["raw_draws_independently_verified"] = False
        with self.assertRaisesRegex(ValueError, "Full raw archive"):
            compare(runs, spec)

    def test_source_initial_probabilities_and_actual_initial_ids_must_match(self):
        for mutation, error in (
            (lambda r: r.update(source_digest="f" * 64), "identities differ"),
            (lambda r: r.update(initial_adapter="3" * 64), "initialization differs"),
            (lambda r: r["initial_probe_tokens"][0].__setitem__(0, 99), "token pairs differ"),
        ):
            runs, spec = fixture()
            runs = deepcopy(runs)
            mutation(runs[1])
            with self.assertRaisesRegex(ValueError, error):
                compare(runs, spec)

    def test_independent_plan_reconstruction_rejects_budget_and_selection_changes(self):
        for arm in ("fixed8", "vigor", "selective_third"):
            update = update_fixture(arm)
            events = replay_update(update, arm)
            self.assertEqual(sum(count for _, _, dispatches in events for _, _, count, _ in dispatches), 64)
            self.assertEqual(len(update["rewards"]), 8)
            changed = deepcopy(update)
            changed["rounds"][-1]["draws_per_prompt"] += 1
            with self.assertRaisesRegex(ValueError, "Allocation plans"):
                replay_update(changed, arm)
            changed = deepcopy(update)
            changed["rewards"][0].append(0)
            with self.assertRaises(ValueError):
                replay_update(changed, arm)

    def test_role_totals_logprob_and_saved_probabilities_are_validated(self):
        for mutation in (
            lambda r: r["updates"][0].update(optimized=63),
            lambda r: r["updates"][0].update(max_logprob_error=.011),
            lambda r: r["ledger"].update(pending={"n": 1}),
            lambda r: r["ledger"].update(limit=101),
            lambda r: r.update(peak_bytes=14 * 2**30),
            lambda r: r["curve"][0]["cells"][0].update(reference_logp=-.1),
            lambda r: r["curve"][0]["cells"][0].update(conditional_digit_accuracy=.9),
        ):
            runs, spec = fixture()
            mutation(runs[0])
            with self.assertRaises(ValueError):
                validate_run(runs[0], spec)

    def test_complete_analysis_requires_preflight_and_registered_total_spend(self):
        runs, spec = fixture()
        spec["preflight"] = {"generated_tokens": 352}
        spec["resource_envelope"].update(expected_generated_tokens=2152, max_generated_tokens=2200)
        with patch("research.dev018_analysis.verify_archive", side_effect=runs):
            with self.assertRaisesRegex(ValueError, "Exactly one verified preflight"):
                analyze(list(range(18)), spec, expected_proof={})
        preflight = dict(preflight=True, ledger={"generated": 352})
        with patch("research.dev018_analysis.verify_archive", side_effect=runs + [preflight]):
            result = analyze(list(range(19)), spec, expected_proof={})
        self.assertEqual(result["total_verified_generated_tokens_including_preflight"], 2152)
        spec["resource_envelope"]["max_generated_tokens"] = 2151
        with patch("research.dev018_analysis.verify_archive", side_effect=runs + [preflight]):
            with self.assertRaisesRegex(ValueError, "resource envelope"):
                analyze(list(range(19)), spec, expected_proof={})

    def test_unstable_seed_interval_and_wall_time_are_separate(self):
        runs, spec = fixture()
        for i, seed in enumerate(spec["seeds"]):
            run = next(r for r in runs if r["seed"] == seed and r["arm"] == "selective_third")
            p = (.01, .1, .25, .35, .5, .6)[i]
            cell = run["curve"][-1]["cells"][1]
            cell.update(expected=p, reference_logp=math.log(p), digit_mass=1., conditional_digit_accuracy=p)
            run["curve"][-1]["expected"] = (.2 + p) / 2
        result = compare(runs, spec)["comparisons"]["primary"]
        self.assertLess(result["seed_t_interval_pp"][0], 0)
        self.assertFalse(result["favorable"])
        runs, spec = fixture()
        for run in runs:
            if run["arm"] == "selective_third":
                run["updates"][0]["generation_seconds"] = 2.
        result = compare(runs, spec)["comparisons"]["primary"]
        self.assertTrue(result["favorable"])
        self.assertFalse(result["wall_time_efficiency_gate_pass"])


def archive_fixture(directory, arm="selective_third"):
    import torch
    runs, spec = fixture()
    run = deepcopy(next(r for r in runs if r["arm"] == arm))
    data = dict(train=[[10 + n, 30 + n] for n in range(8)], evaluation=[[20, 51], [23, 72]])
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(data))
    run["data_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    spec["data"]["manifest"] = str(manifest_path)
    order = data["train"][:]
    Random(run["seed"]).shuffle(order)
    qid = lambda r: f"product-tens:{r[0]}:{r[1]}"
    run["train_order_ids"] = list(map(qid, order))
    run["evaluation_ids"] = list(map(qid, data["evaluation"]))
    run["digit_ids"] = list(range(10, 20))
    update = run["updates"][0]
    update["prompt_ids"] = list(map(qid, order))
    records, offsets = [], {}
    for step in (0, 1):
        if step:
            for plan, phase, dispatches in replay_update(update, arm):
                records.append(dict(role="round", step=step, arm=arm, **plan))
                for slot, block, count, labels in dispatches:
                    row = order[slot]
                    gold = run["digit_ids"][int(str(row[0] * row[1])[-2])]
                    records.append(dict(role="training", step=step, slot=slot, phase=phase,
                        block=block, seed=generation_seed(run["seed"], step, slot, phase, block),
                        row=row, tokens=[gold if r else 999 for r in labels], rewards=labels))
            records.append(dict(role="decision", step=step, arm=arm,
                **{k: update[k] for k in ("final_counts", "rounds", "selections", "third_probe_slots")}))
        for row in data["evaluation"]:
            gold = run["digit_ids"][int(str(row[0] * row[1])[-2])]
            records.append(dict(evaluation=step, row=row, tokens=[gold] * 2 + [999] * 6, greedy=999))
        offsets[step] = len(("\n".join(json.dumps(r) for r in records) + "\n").encode())
    raw = ("\n".join(json.dumps(r) for r in records) + "\n").encode()
    contents = {"draws.jsonl": raw}
    identities = {k: run[k] for k in ("protocol_sha256", "source_digest", "data_sha256")}
    identities.update(seed=run["seed"], arm=arm, preflight=False)
    layout = [["weight", [1], "torch.float32", True]]
    for step in (0, 1):
        tensor = torch.tensor([float(step)])
        buffer = io.BytesIO()
        torch.save({"weight": tensor}, buffer)
        adapter = hashlib.sha256(b"weight" + tensor.numpy().tobytes()).hexdigest()
        run["initial_adapter" if step == 0 else "final_adapter"] = adapter
        eval_count = (step + 1) * 18
        state = dict(step=step, next_step=step + 1, cursor=step * 8,
            updates=run["updates"][:step], curve=run["curve"][:step + 1], draw_prefix_bytes=offsets[step],
            generation_scheme="dev018-generation-v1",
            ledger=dict(training=step * 64, evaluation=eval_count, generated=step * 64 + eval_count, pending=None))
        files = {"weights.pt": buffer.getvalue(), "optimizer.pt": b"optimizer", "rng.pt": b"rng",
                 "state.json": json.dumps(state).encode()}
        checkpoint = dict(format="trainable-checkpoint-v1", step=step, identities=identities,
            parameter_layout=layout, files={name: hashlib.sha256(value).hexdigest() for name, value in files.items()},
            rollout_sha256=hashlib.sha256(raw[:offsets[step]]).hexdigest())
        files["manifest.json"] = json.dumps(checkpoint).encode()
        contents.update({f"step-{step:03d}/{name}": value for name, value in files.items()})
    contents.update({"result.json": json.dumps(run).encode(), "ledger.json": json.dumps(run["ledger"]).encode()})
    path = directory / f"{arm}.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in contents.items():
            archive.writestr(name, value)
    return path, spec, manifest_path, contents


class ArchiveTests(unittest.TestCase):
    def test_each_arm_raw_events_decimal_rewards_and_checkpoint_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            for arm in ("fixed8", "vigor", "selective_third"):
                path, spec, manifest, _ = archive_fixture(Path(directory), arm)
                run = verify_archive(path, spec, manifest_path=manifest)
                self.assertTrue(run["raw_draws_independently_verified"])
                self.assertEqual(len(run["initial_probe_tokens"]), 8)
                self.assertEqual(len(run["checkpoint_verification"]), 2)

    def test_corrupt_raw_reward_event_order_and_checkpoint_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, spec, manifest, contents = archive_fixture(Path(directory))
            cases = []
            records = [json.loads(line) for line in contents["draws.jsonl"].splitlines()]
            index = next(i for i, r in enumerate(records) if r.get("role") == "training")
            changed = deepcopy(records)
            changed[index]["rewards"][0] ^= 1
            cases.append(dict(contents, **{"draws.jsonl": ("\n".join(map(json.dumps, changed)) + "\n").encode()}))
            changed = deepcopy(records)
            changed[index - 1], changed[index] = changed[index], changed[index - 1]
            cases.append(dict(contents, **{"draws.jsonl": ("\n".join(map(json.dumps, changed)) + "\n").encode()}))
            cases.append(dict(contents, **{"step-001/weights.pt": b"bad"}))
            for content in cases:
                with zipfile.ZipFile(path, "w") as archive:
                    for name, value in content.items():
                        archive.writestr(name, value)
                with self.assertRaises(ValueError):
                    verify_archive(path, spec, manifest_path=manifest)


if __name__ == "__main__":
    unittest.main()
