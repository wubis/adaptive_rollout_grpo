from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from random import Random
import tempfile
import unittest
import zipfile

from methods.rollout_allocation import AllocationContext, decide, random_bits
from research.dev017_analysis import (
    _generation_seed, compare, holm_adjust, sign_flip_p, validate_run, verify_archive,
)


def fixture():
    spec = dict(
        scope="tiny arithmetic analysis fixture",
        seeds=[331, 353, 379], arms=["fixed8", "uniform", "mixed", "random", "coba"],
        prompts_per_update=2, total_responses_per_update=16, probe_count=4,
        updates=2, training_generated_token_target=32,
        evaluation_training_token_checkpoints=[0, 16, 32],
        evaluation_draws_per_prompt=8, evaluation_greedy_per_prompt=1,
        meaningful_effect_pp=3, bootstrap_seed=1701701, bootstrap_replicates=1000,
        same_learner={"answer_cap": 1}, data={"held_out_development_questions": 2},
    )
    runs = []
    for seed in spec["seeds"]:
        for arm in spec["arms"]:
            history, updates = [], []
            for step in (1, 2):
                probes = [[0, 1, 0, 1], [0, 0, 0, 0]]
                coins = random_bits(seed, step, 1)
                plan = decide(arm, AllocationContext(probes, coins, history[-3:]))
                rewards = [probes[i] + [j % 2 for j in range(extra)]
                           for i, extra in enumerate(plan.extra_counts)]
                updates.append(dict(step=step, counts=list(plan.final_counts),
                                    extra_counts=list(plan.extra_counts), probe_rewards=probes,
                                    rewards=rewards, coins=list(coins), generated=16,
                                    optimized=16, max_logprob_error=0.0))
                history.append(rewards)
            curve = []
            for step in (0, 1, 2):
                # All seeds and arms start identically. The uniform arm changes
                # only question two; conditional bootstrap must retain seeds.
                expected = [.2, .2 + (.2 * step / 2 if arm == "uniform" else 0)]
                cells = [dict(expected=p, greedy=0, sampled=.25, pass4=.5,
                              kl=0.0 if not step else .01) for p in expected]
                curve.append(dict(step=step, train_tokens=16 * step, cells=cells,
                                  **{k: sum(c[k] for c in cells) / 2
                                     for k in ("expected", "greedy", "sampled", "pass4", "kl")}))
            runs.append(dict(arm=arm, seed=seed, initial_adapter=f"initial-{seed}",
                             final_adapter=f"trained-{seed}-{arm}",
                             protocol_sha256="a" * 64, source_digest="b" * 64,
                             data_sha256="c" * 64, evaluation_ids=["q1", "q2"],
                             updates=updates, curve=curve,
                             ledger=dict(training=32, evaluation=54, generated=86, pending=None)))
    return runs, spec


class AnalysisValidationTests(unittest.TestCase):
    def test_complete_family_reconciles_every_role_and_step(self):
        runs, spec = fixture()
        report = compare(runs, spec)
        self.assertEqual(report["completed_trajectories"], 15)
        self.assertEqual(report["total_training_tokens"], 480)
        self.assertEqual(report["total_evaluation_tokens"], 810)
        self.assertEqual(len(report["summaries"]), 15)
        self.assertTrue(all(r["initial_parameters_changed"] for r in report["summaries"]))

    def test_incomplete_or_duplicate_family_cannot_yield_efficacy_summary(self):
        runs, spec = fixture()
        with self.assertRaisesRegex(ValueError, "Incomplete registered family"):
            compare(runs[:-1], spec)
        with self.assertRaisesRegex(ValueError, "duplicate trajectory"):
            compare(runs + [runs[0]], spec)

    def test_held_out_order_and_initialization_must_match(self):
        runs, spec = fixture()
        modified = deepcopy(runs)
        modified[1]["evaluation_ids"] = ["q2", "q1"]
        with self.assertRaisesRegex(ValueError, "ordering differs"):
            compare(modified, spec)
        modified = deepcopy(runs)
        modified[1]["initial_adapter"] = "other"
        with self.assertRaisesRegex(ValueError, "different initialization"):
            compare(modified, spec)

    def test_changed_baseline_probabilities_and_proofs_are_rejected(self):
        runs, spec = fixture()
        modified = deepcopy(runs)
        modified[1]["curve"][0]["cells"][0]["expected"] += .01
        modified[1]["curve"][0]["expected"] += .005
        with self.assertRaisesRegex(ValueError, "Initial paired probabilities differ"):
            compare(modified, spec)
        modified = deepcopy(runs)
        modified[1]["data_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "identities differ"):
            compare(modified, spec)
        with self.assertRaisesRegex(ValueError, "Mismatched source_digest"):
            compare(runs, spec, expected_proof={"source_digest": "e" * 64})

    def test_allocation_audit_uses_recorded_probes_and_permitted_history(self):
        runs, spec = fixture()
        # An incorrect uniform-priority recipient preserves total counts, but
        # must fail the reward-conditioned decision reconstruction.
        run = deepcopy(next(r for r in runs if r["arm"] == "uniform"))
        run["updates"][0]["counts"] = [12, 4]
        run["updates"][0]["extra_counts"] = [8, 0]
        with self.assertRaisesRegex(ValueError, "observed-prefix allocation"):
            validate_run(run, spec)
        run = deepcopy(runs[0])
        run["updates"][0]["rewards"][0][0] = 1
        with self.assertRaisesRegex(ValueError, "retain the observed probes"):
            validate_run(run, spec)

    def test_unknown_spend_and_bad_role_totals_are_rejected(self):
        runs, spec = fixture()
        for mutation in (lambda r: r["ledger"].update(pending={"count": 1}),
                         lambda r: r["ledger"].update(generated=85),
                         lambda r: r["updates"][0].update(generated=15),
                         lambda r: r["updates"][0].update(max_logprob_error=.02)):
            run = deepcopy(runs[0]); mutation(run)
            with self.assertRaises(ValueError):
                validate_run(run, spec)

    def test_curves_require_actual_spend_and_cell_reconciliation(self):
        runs, spec = fixture()
        for mutation in (lambda r: r["curve"][1].update(train_tokens=15),
                         lambda r: r["curve"][1].update(expected=.9),
                         lambda r: r["curve"][1]["cells"][0].update(expected=float("nan")),
                         lambda r: r["curve"][1].update(cells=[])):
            run = deepcopy(runs[0]); mutation(run)
            with self.assertRaises(ValueError):
                validate_run(run, spec)


class PairedInferenceTests(unittest.TestCase):
    def test_seed_and_question_uncertainty_are_distinct_units(self):
        runs, spec = fixture()
        report = compare(runs, spec)
        result = report["comparisons"]["uniform"]
        self.assertEqual(result["paired_seed_differences_pp"], [10.0] * 3)
        self.assertEqual(result["seed_t_interval_pp"], [10.0, 10.0])
        # Every model improves q2 by20pp and q1 by0: whole-question samples can
        # select q1 twice, or q2 twice. Resampling seed-question rows independently
        # would give a falsely narrow conditional interval here.
        self.assertEqual(result["conditional_question_interval_pp"], [0.0, 20.0])
        self.assertEqual(result["sign_flip_p"], .25)
        self.assertEqual(result["holm_adjusted_sign_flip_p"], 1.0)
        self.assertTrue(result["exploratory_favorable"])
        self.assertAlmostEqual(result["mean_auc_difference_pp"], 5.0)
        self.assertFalse(report["raw_draws_independently_verified"])

    def test_large_mean_with_seed_instability_does_not_pass_interval_rule(self):
        runs, spec = fixture()
        # Exact per-seed effects2/10/18pp give a positive mean yet a negative
        # lower bound at only three training seeds.
        for index, seed in enumerate(spec["seeds"]):
            run = next(r for r in runs if r["seed"] == seed and r["arm"] == "uniform")
            probability = .2 + (.04, .20, .36)[index]
            run["curve"][-1]["cells"][1]["expected"] = probability
            run["curve"][-1]["expected"] = (.2 + probability) / 2
        result = compare(runs, spec)["comparisons"]["uniform"]
        self.assertAlmostEqual(result["mean_pp"], 10.)
        self.assertLess(result["seed_t_interval_pp"][0], 0)
        self.assertFalse(result["exploratory_favorable"])

    def test_sign_flip_ties_and_holm_monotonicity(self):
        self.assertEqual(sign_flip_p([0., 0., 0.]), 1.)
        self.assertEqual(sign_flip_p([1., 1., 1.]), .25)
        self.assertEqual(sign_flip_p([-1., -1., -1.]), .25)
        adjusted = holm_adjust({"a": .01, "b": .02, "c": .025, "d": .9})
        self.assertEqual(adjusted, {"a": .04, "b": .06, "c": .06, "d": .9})

    def test_bootstrap_is_deterministic_and_does_not_change_observed_effects(self):
        runs, spec = fixture()
        first = compare(runs, spec)
        self.assertEqual(first, compare(runs, spec))
        other = dict(spec, bootstrap_seed=912)
        second = compare(runs, other)
        for arm in first["comparisons"]:
            self.assertEqual(first["comparisons"][arm]["paired_seed_differences_pp"],
                             second["comparisons"][arm]["paired_seed_differences_pp"])


def archive_fixture(directory, *, preflight=False):
    import torch
    runs, spec = fixture()
    run = deepcopy(runs[0])
    run["preflight"] = preflight
    data = dict(train=[[10, 11], [12, 13], [14, 15], [16, 17]],
                evaluation=[[18, 19], [20, 21]], preflight=[[22, 23], [24, 25]])
    steps = 1 if preflight else 2
    if preflight:
        data["preflight"] = data["evaluation"][:]
        run["updates"] = run["updates"][:1]
        run["curve"] = run["curve"][:2]
        run["ledger"] = dict(training=16, evaluation=36, generated=52, pending=None)
    manifest = directory / "data.json"
    manifest.write_text(json.dumps(data))
    run["data_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    spec["data"]["manifest"] = str(manifest)
    order = data["preflight" if preflight else "train"][:]
    Random(run["seed"]).shuffle(order)
    qid = lambda row: f"product-tens:{row[0]}:{row[1]}"
    run["train_order_ids"] = [qid(row) for row in order]
    run["evaluation_ids"] = [qid(row) for row in data["evaluation"]]
    run["digit_ids"] = list(range(15, 25))
    for point in run["curve"]:
        for cell in point["cells"]:
            cell["pass4"] = 1 - 15 / 70
        point["pass4"] = 1 - 15 / 70
    records, offsets = [], {}
    for step in range(steps + 1):
        if step:
            update = run["updates"][step - 1]
            def training(slot, phase, block, labels):
                row = order[(step - 1) * 2 + slot]
                gold = run["digit_ids"][int(str(row[0] * row[1])[-2])]
                records.append(dict(role="training", step=step, slot=slot, row=row,
                                    phase=phase, block=block,
                                    seed=_generation_seed(run["seed"], step, slot, phase, block),
                                    tokens=[gold if r else 999 for r in labels], rewards=labels))
            for slot in range(2):
                training(slot, "probe", 0, update["probe_rewards"][slot])
            records.append(dict(role="decision", step=step, arm=run["arm"],
                                **{k: update[k] for k in ("probe_rewards", "extra_counts", "counts", "coins")}))
            for slot, extra in enumerate(update["extra_counts"]):
                for block, start in enumerate(range(0, extra, 4)):
                    training(slot, "extension", block, update["rewards"][slot][4 + start:4 + start + min(4, extra - start)])
        for row in data["evaluation"]:
            gold = run["digit_ids"][int(str(row[0] * row[1])[-2])]
            records.append(dict(evaluation=step, row=row, tokens=[gold] * 2 + [999] * 6, greedy=999))
        offsets[step] = sum(len((json.dumps(record) + "\n").encode()) for record in records)
    raw = b"".join((json.dumps(record) + "\n").encode() for record in records)
    files = {"ledger.json": json.dumps(run["ledger"]).encode(), "draws.jsonl": raw}
    identities = {k: run[k] for k in ("protocol_sha256", "source_digest", "data_sha256", "seed", "arm", "preflight")}
    for step in range(steps + 1):
        prefix = f"step-{step:03d}/"
        buffer = io.BytesIO()
        tensor = torch.tensor([float(step)])
        torch.save({"lora": tensor}, buffer)
        digest = hashlib.sha256(b"lora" + tensor.numpy().tobytes()).hexdigest()
        if step == 0:
            run["initial_adapter"] = digest
        if step == steps:
            run["final_adapter"] = digest
        state = dict(step=step, next_step=step + 1, cursor=2 * step,
                     ledger=dict(training=step * 16, evaluation=(step + 1) * 18,
                                 generated=step * 16 + (step + 1) * 18, pending=None),
                     updates=run["updates"][:step], curve=run["curve"][:step + 1],
                     history=[u["rewards"] for u in run["updates"][:step][-3:]],
                     generation_scheme="dev017-generation-v1", draw_prefix_bytes=offsets[step])
        members = {"weights.pt": buffer.getvalue(), "optimizer.pt": b"optimizer-fixture",
                   "rng.pt": b"rng-fixture", "state.json": json.dumps(state).encode()}
        checkpoint = dict(format="trainable-checkpoint-v1", step=step, identities=identities,
                          parameter_layout=[["lora", [1], "torch.float32", True]],
                          rollout_sha256=hashlib.sha256(raw[:offsets[step]]).hexdigest(),
                          files={name: hashlib.sha256(value).hexdigest() for name, value in members.items()})
        files.update({prefix + name: value for name, value in members.items()})
        files[prefix + "manifest.json"] = json.dumps(checkpoint).encode()
    files["result.json"] = json.dumps(run).encode()
    path = directory / "trajectory.zip"
    def write(contents):
        with zipfile.ZipFile(path, "w") as archive:
            for name, value in contents.items():
                archive.writestr(name, value)
    write(files)
    return path, spec, files, write


class ArchiveVerificationTests(unittest.TestCase):
    def test_short_preflight_is_verified_with_its_own_cost_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, spec, files, write = archive_fixture(Path(temporary), preflight=True)
            result = verify_archive(path, spec)
            self.assertTrue(result["preflight"])
            self.assertTrue(result["raw_draws_independently_verified"])
            self.assertEqual(result["ledger"]["generated"], 52)
            self.assertEqual(len(result["checkpoint_verification"]), 2)

    def test_raw_arithmetic_and_every_checkpoint_prefix_are_reconciled(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, spec, files, write = archive_fixture(Path(temporary))
            result = verify_archive(path, spec)
            self.assertTrue(result["raw_draws_independently_verified"])
            self.assertEqual(len(result["checkpoint_verification"]), 3)
            self.assertEqual(result["archive_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_changed_token_reward_or_event_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, spec, original, write = archive_fixture(Path(temporary))
            for mode in ("reward", "seed", "order"):
                files = dict(original)
                records = [json.loads(line) for line in files["draws.jsonl"].splitlines()]
                first = next(i for i, row in enumerate(records) if row.get("role") == "training")
                if mode == "reward":
                    records[first]["rewards"][0] = 1 - records[first]["rewards"][0]
                elif mode == "seed":
                    records[first]["seed"] += 1
                else:
                    records[first], records[first + 1] = records[first + 1], records[first]
                files["draws.jsonl"] = b"".join((json.dumps(row) + "\n").encode() for row in records)
                write(files)
                with self.assertRaises(ValueError):
                    verify_archive(path, spec)

    def test_checkpoint_file_and_state_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, spec, original, write = archive_fixture(Path(temporary))
            for filename in ("step-001/optimizer.pt", "step-001/state.json", "step-001/weights.pt"):
                files = dict(original)
                files[filename] += b"tampered"
                write(files)
                with self.assertRaises(ValueError):
                    verify_archive(path, spec)

    def test_manifest_membership_and_extra_archive_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, spec, original, write = archive_fixture(Path(temporary))
            files = dict(original); files["../outside"] = b"bad"
            write(files)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                verify_archive(path, spec)
            files = dict(original); files["extra.txt"] = b"unaccounted"
            write(files)
            with self.assertRaisesRegex(ValueError, "Unexpected or missing archive files"):
                verify_archive(path, spec)
            write(original)
            Path(spec["data"]["manifest"]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "Frozen data manifest differs"):
                verify_archive(path, spec)


if __name__ == "__main__":
    unittest.main()
