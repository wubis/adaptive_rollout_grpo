from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from methods.budgeted_allocation import (
    ARMS, CostModel, Lookahead, fit_costs, pair_probabilities, sara_action, simulate,
)
from research.run_budgeted_allocation import (
    ROOT, PROTOCOL, annotate, assess, check_hash, check_input_config,
    check_output, compare, digest, folds, screen, supervise,
)


def toy_costs(cost=64):
    cells = {(n, s): dict(mean=Fraction(cost), pool="toy", questions=6, observations=6)
             for n in (0, 2, 4, 6) for s in range(n+1)}
    return CostModel(cells, Fraction(cost), tuple("abcdef"))


class BudgetedAllocationTests(unittest.TestCase):
    def test_pair_probabilities_match_individual_polya_draws(self):
        for n in (0, 2, 4, 6):
            for s in range(n+1):
                expected = [Fraction() for _ in range(3)]
                for seq in product((0, 1), repeat=2):
                    a, b, probability = s+1, n-s+1, Fraction(1)
                    for reward in seq:
                        probability *= Fraction(a if reward else b, a+b)
                        a += reward
                        b += 1-reward
                    expected[sum(seq)] += probability
                for a, b in zip(pair_probabilities(n, s), expected):
                    self.assertAlmostEqual(a, float(b), places=14)

    def test_distinct_fitting_support_and_prefix_only_costs(self):
        cache = {p: tuple((10+i, i % 2) for i in range(8)) for p in "abcdef"}
        class Guarded:
            def __getitem__(self, key):
                if key != slice(None, 8):
                    raise AssertionError("Read beyond fitting prefix")
                return cache["a"]
        fitted = fit_costs({p: Guarded() for p in cache}, 6)
        self.assertEqual(fitted.fitting_ids, tuple("abcdef"))
        self.assertEqual(fitted.cells[0, 0]["mean"], 21)
        self.assertEqual(fitted.global_mean, 27)
        # Three transitions from one question are not three distinct questions.
        with self.assertRaises(ValueError):
            fit_costs({"a": cache["a"]}, 2)
        altered = {p: cache[p] + ((999, 1),)*8 for p in cache}
        self.assertEqual(fit_costs(altered).record(), fitted.record())

    def test_planning_matches_exhaustive_binary_outcome_trees(self):
        # Independent exact recursion enumerates four two-draw sequences instead
        # of the implementation's three beta-binomial branches, without caching.
        def exact(budget, fresh, needed, n, s):
            if needed == 0:
                return Fraction(1), Fraction()
            if n == 8:
                return exact(budget, fresh, needed-int(0 < s < 8), 0, 0)
            if needed > fresh + bool(n) or budget < 2:
                return Fraction(), Fraction()
            choices = []
            for action in ("fresh", "continue"):
                if (action == "fresh" and (not fresh or (n and 0 < s < n))) or (action == "continue" and not n):
                    continue
                old_n, old_s = (0, 0) if action == "fresh" else (n, s)
                total_p, total_cost = Fraction(), Fraction(1)
                for seq in product((0, 1), repeat=2):
                    a, beta, weight = old_s+1, old_n-old_s+1, Fraction(1)
                    for reward in seq:
                        weight *= Fraction(a if reward else beta, a+beta)
                        a += reward
                        beta += 1-reward
                    p, c = exact(budget-1, fresh-int(action == "fresh"), needed,
                                 old_n+2, old_s+sum(seq))
                    total_p += weight*p
                    total_cost += weight*c
                choices.append((total_p, total_cost))
            if not choices:
                return Fraction(), Fraction()
            result = max(choices, key=lambda v: (v[0], -v[1]))
            return result if result[0] else (Fraction(), Fraction())
        planner = Lookahead(toy_costs(), cap=64)
        for b, k, g, n, s in [(2, 1, 1, 6, 0), (4, 1, 1, 4, 2), (5, 1, 1, 2, 0),
                              (6, 1, 1, 6, 6), (4, 0, 1, 2, 0), (5, 1, 2, 4, 0)]:
            with self.subTest(state=(b, k, g, n, s)):
                expected = exact(b, k, g, n, s)
                actual = planner.value(b, k, g, n, s)
                self.assertAlmostEqual(actual[0], float(expected[0]), places=12)
                self.assertAlmostEqual(actual[1], float(expected[1]), places=12)
        self.assertEqual(planner.decide(5*64, 1, 1, 2, 0), "fresh")
        self.assertEqual(planner.value(10, 0, 2, 2, 1), (0, 0))
        self.assertEqual(planner.value(0, 0, 0), (1, 0))

    def test_sara_commit_floor_and_strict_threshold(self):
        self.assertEqual(sara_action(2, 0, 1), "continue")
        self.assertEqual(sara_action(4, 0, 1), "fresh")
        self.assertEqual(sara_action(4, 4, 0), "stop")
        self.assertEqual(sara_action(6, 1, 0), "continue")

    def test_only_reserved_actions_are_read_and_discarded_tokens_count(self):
        events, reads = [], []
        cache = {"a": [(5, 0)]*4, "b": [(5, i % 2) for i in range(8)]}
        def reveal(pid, start, count):
            reservation = events[-1]
            self.assertEqual(reservation["event"], "reserved")
            self.assertEqual((reservation["prompt_id"], reservation["start"], reservation["count"]), (pid, start, count))
            self.assertLessEqual(reservation["tokens_before"] + reservation["reserved_tokens"], 320)
            reads.append((pid, start, count))
            if start+count > len(cache[pid]):
                raise AssertionError("Unselected future answer was read")
            return cache[pid][start:start+count]
        run = simulate(["a", "b"], reveal, "sara_step2", 320, target=1, cap=10, event=events.append)
        self.assertEqual(reads, [("a", 0, 2), ("a", 2, 2), ("b", 0, 2), ("b", 2, 2), ("b", 4, 2), ("b", 6, 2)])
        self.assertEqual(run["generated_tokens"], 60)
        self.assertEqual(run["groups"][0]["reason"], "abandoned_uniform")
        self.assertTrue(run["target_reached"])
        self.assertEqual(run["groups"][-1]["rollouts"], 8)

    def test_early_mixed_prefix_and_unaffordable_action_cannot_count(self):
        reads = []
        run = simulate(["a"], lambda *args: reads.append(args), "sara_step2", 19, cap=10, target=1)
        self.assertFalse(reads)
        self.assertEqual(run["mixed_groups"], 0)
        run = simulate(["a"], lambda *args: ((10, 0), (10, 1)), "sara_step2", 40, cap=10, target=1)
        self.assertEqual((run["generated_tokens"], run["mixed_groups"]), (40, 0))
        self.assertEqual(run["groups"][0]["rollouts"], 4)

    def test_all_arms_preserve_full_eight_accounting(self):
        cache = {p: [(32, i % 2) for i in range(8)] for p in "abcd"}
        for arm in ARMS:
            planner = Lookahead(toy_costs(), cap=64) if "lookahead" in arm else None
            run = simulate(list(cache), lambda p, n, c: cache[p][n:n+c], arm, 1024,
                           planner=planner, cap=64, target=2)
            with self.subTest(arm=arm):
                self.assertTrue(run["target_reached"])
                self.assertEqual(run["generated_tokens"], 512)
                self.assertTrue(all(g["rollouts"] == 8 for g in run["groups"] if g["reason"] == "mixed"))
                self.assertEqual(sum(a["tokens"] for a in run["actions"]), sum(g["tokens"] for g in run["groups"]))

    def test_failed_reveal_preserves_outstanding_reservation_event(self):
        events = []
        def fail(*args):
            raise RuntimeError("lost response")
        with self.assertRaises(RuntimeError):
            simulate(["a"], fail, "sara_step2", 100, cap=10, target=1, event=events.append)
        self.assertEqual(events[-1]["event"], "reserved")
        self.assertEqual(events[-1]["reserved_tokens"], 20)

    def test_review_can_only_annotate_a_fixed_retained_group(self):
        cache = {"a": [(5, i % 2) for i in range(8)]}
        run = simulate(["a"], lambda p, n, c: cache[p][n:n+c], "full8_filter", 100, cap=10, target=1)
        before = deepcopy(run)
        rows = {"a": [dict(reward=i % 2) for i in range(8)]}
        result = annotate(run, rows, {("a", i): 1 for i in range(8)}, {("a", i) for i in range(8)})
        self.assertEqual((result["retained_mixed"], result["erased_mixed"]), (0, 1))
        self.assertEqual(run, before)

    def test_gate_and_common_success_comparison_do_not_reward_incomplete_batch(self):
        runs = []
        for fold, candidate_success in [(0, True), (1, False)]:
            for arm in ("budget_lookahead", "full8_filter"):
                runs.append(dict(fold=fold, seed=53, arm=arm,
                    target_reached=candidate_success if arm == "budget_lookahead" else True,
                    generated_tokens=(80 if candidate_success else 1) if arm == "budget_lookahead" else 100))
        comparison = compare(runs, "full8_filter")
        self.assertEqual(comparison["common_success_pairs"], 1)
        self.assertAlmostEqual(comparison["median_paired_token_saving"], .2)
        gates = json.loads(PROTOCOL.read_text())["evaluation"]
        self.assertEqual(assess([comparison], [(2, 0), (4, 0), (6, 0)], [], gates), "stop_candidate")
        good = dict(common_success_pairs=25, candidate_successes=25, control_successes=25,
                    median_paired_token_saving=.12, nonnegative_order_seeds=5)
        self.assertEqual(assess([good], [(2, 0), (4, 0), (6, 0)], [], gates), gates["passed_screen_status"])
        bad = dict(good, common_success_pairs=19)
        self.assertEqual(assess([bad], [], [], gates), "inconclusive")
        bad = dict(good, median_paired_token_saving=.09)
        self.assertEqual(assess([bad], [(2, 0), (4, 0), (6, 0)], [], gates), "stop_candidate")
        self.assertEqual(assess([good], [(2, 0), (4, 0)], [], gates), "stop_candidate")
        self.assertEqual(assess([good], [(2, 0), (4, 0), (6, 0)], ["reversal"], gates), "stop_candidate")

    def test_fold_partition_is_whole_question_and_repeatable(self):
        ids = [f"p{i}" for i in range(60)]
        result = folds(ids)
        self.assertEqual(result, folds(list(reversed(ids))))
        self.assertEqual(sorted(p for f in result for p in f), sorted(ids))
        self.assertTrue(all(len(f) == 12 for f in result))

    def test_full_screen_isolates_fits_and_review_labels_from_dispatch(self):
        protocol = json.loads(PROTOCOL.read_text())
        protocol["split"].update(folds=3, fit_questions_per_fold=4, evaluation_questions_per_fold=2, order_seeds=[53])
        protocol["environment"].update(token_ceilings=[512, 1024, 1536], primary_token_ceiling=1536,
                                       target_mixed_groups=1, answer_token_cap=64)
        protocol["cost_model"]["minimum_distinct_questions"] = 2
        cache = {p: tuple((32, i % 2) for i in range(8)) for p in "abcdef"}
        rows = {p: [dict(reward=r) for _, r in answers] for p, answers in cache.items()}
        before = screen(cache, rows, protocol, lambda event: None)
        reviewed = screen(cache, rows, protocol, lambda event: None,
                          {"recorded": {}, "synthetic_all_correct": {(p, i): 1 for p in cache for i in range(8)}})
        self.assertEqual([r["actions"] for r in before["runs"]], [r["actions"] for r in reviewed["runs"]])
        self.assertEqual(before["manifests"], reviewed["manifests"])
        selected = set(folds(cache, 3)[0])
        changed = {p: tuple((63, 0) for _ in range(8)) if p in selected else answers for p, answers in cache.items()}
        changed_rows = {p: [dict(reward=r) for _, r in answers] for p, answers in changed.items()}
        after = screen(changed, changed_rows, protocol, lambda event: None)
        self.assertEqual(before["manifests"][0], after["manifests"][0])
        for manifest in before["manifests"]:
            self.assertFalse(set(manifest["evaluation_ids"]) & set(manifest["costs"]["fitting_ids"]))

    def test_reserved_inputs_output_escape_and_source_drift_are_rejected(self):
        protocol = json.loads(PROTOCOL.read_text())
        config = dict(calibration_only=True, held_out=[], verifier="final-answer-v2", max_new_tokens=384)
        check_input_config(config, protocol)
        with self.assertRaises(ValueError):
            check_input_config(dict(config, held_out=["synthetic-reserved"]), protocol)
        with self.assertRaises(ValueError):
            check_output(ROOT/"research/raw-result.json")
        with tempfile.TemporaryDirectory(dir=ROOT/"artifacts") as directory:
            with self.assertRaises(ValueError):
                check_output(Path(directory))
            source = Path(directory)/"source.py"
            source.write_text("before")
            expected = digest(source)
            source.write_text("after")
            with self.assertRaises(ValueError):
                check_hash(source, expected)

    def test_external_supervisor_terminates_a_blocked_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            start = time.monotonic()
            code, timeout = supervise([sys.executable, "-c", "import time; time.sleep(5)"],
                                      Path(directory)/"worker.log", .1)
            self.assertTrue(timeout)
            self.assertNotEqual(code, 0)
            self.assertLess(time.monotonic()-start, 2)


if __name__ == "__main__":
    unittest.main()
