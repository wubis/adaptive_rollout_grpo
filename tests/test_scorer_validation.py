import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("scorer_audit", Path(__file__).resolve().parents[1] / "research/audit_scorer_v3.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class ScorerValidationTests(unittest.TestCase):
    def test_packets_hide_labels_and_keep_short_long_separate(self):
        records = [dict(stage=stage, cohort="private", prompt_id="private", problem="Find $x$.",
                        gold_answer="7", completion_index=0,
                        view=dict(completion="Thus $x=7$.", truncated=False, reward=1, token_ids=[1]))
                   for stage in ("primary", "secondary-short", "secondary-long")]
        packets, keys = audit.make_packets(records, 19)
        self.assertEqual(packets, audit.make_packets(records, 19)[0])
        for stage, cases in packets.items():
            self.assertEqual(len(cases), 1)
            self.assertEqual(set(cases[0]), {"case_id", "problem", "completion", "truncated"})
            self.assertEqual(keys[cases[0]["case_id"]]["stage"], stage)

    def test_lock_requires_complete_unique_identified_judgments(self):
        packet = {"cases": [{"case_id": "one"}, {"case_id": "two"}]}
        valid = dict(stage="primary", status="locked", annotation_origin="assistant", packet_sha256="abc",
                     rows=[dict(case_id=case_id, answer=None, uncertain=False, rationale="No conclusion.")
                           for case_id in ("one", "two")])
        mutations = [lambda x: x.update(status="pending"), lambda x: x.update(packet_sha256="wrong"),
                     lambda x: x["rows"].pop(), lambda x: x["rows"].append(x["rows"][0]),
                     lambda x: x["rows"][0].pop("uncertain")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "judgments.json"
            path.write_text(json.dumps(valid))
            self.assertEqual(len(audit.load_judgments(path, packet, "abc", "primary")), 2)
            for mutation in mutations:
                bad = copy.deepcopy(valid)
                mutation(bad)
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    audit.load_judgments(path, packet, "abc", "primary")

    def test_gates_do_not_turn_small_sample_or_parity_into_success(self):
        gates = audit.read(audit.PROTOCOL)["gates"]
        primary = dict(questions=8, clear_views=32, baseline_extraction_errors=3,
                       candidate_extraction_errors=1, new_false_credits=0)
        metrics = {"primary": primary, "historical-a100": primary.copy(), "colab-l4": primary.copy(),
                   "secondary-short": dict(new_false_credits=0), "secondary-long": dict(new_false_credits=0)}
        self.assertEqual(audit.decision(metrics, ["a", "b"], gates), "hold_for_independent_adjudication")
        primary["clear_views"] = 23
        self.assertEqual(audit.decision(metrics, ["a", "b"], gates), "inconclusive")
        primary["clear_views"] = 32
        primary["baseline_extraction_errors"] = 1
        self.assertEqual(audit.decision(metrics, ["a", "b"], gates), "inconclusive")
        primary["baseline_extraction_errors"] = 3
        metrics["secondary-long"]["new_false_credits"] = 1
        self.assertEqual(audit.decision(metrics, ["a", "b"], gates), "reject_candidate")

    def test_exports_cannot_escape_artifacts_and_seals_detect_drift(self):
        with self.assertRaises(ValueError):
            audit.artifact_directory(audit.ROOT / "research/raw.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.py"
            path.write_text("before")
            sha = audit.digest(path)
            audit.require_hash(path, sha)
            path.write_text("after")
            with self.assertRaises(ValueError):
                audit.require_hash(path, sha)


if __name__ == "__main__":
    unittest.main()
