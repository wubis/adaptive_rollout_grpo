"""Fresh-development split integrity across all earlier assigned task roles."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

from research.dev017_data import populations as previous
from research.dev018_data import populations, validate


class FreshDataTests(unittest.TestCase):
    def test_no_historical_or_cross_role_unordered_overlap(self):
        old = previous()
        historical = {tuple(row) for row in old["exclusions"]}
        for role in ("train", "evaluation", "preflight"):
            historical.update(tuple(sorted(row)) for row in old[role])
        fresh = validate(populations())
        self.assertEqual(len(historical), 2130)
        self.assertEqual(historical, {tuple(row) for row in fresh["exclusions"]})
        seen = set(historical)
        for role, count in (("train", 384), ("evaluation", 96), ("preflight", 16)):
            pairs = {tuple(sorted(row)) for row in fresh[role]}
            self.assertEqual(len(pairs), count)
            self.assertFalse(pairs & seen)
            seen.update(pairs)

    def test_manifest_bytes_and_registered_identity(self):
        path = Path("research/dev018_manifest.json")
        spec = json.loads(Path("research/dev018_protocol.json").read_text())
        self.assertEqual(json.loads(path.read_text()), populations())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         spec["data"]["manifest_sha256"])
        self.assertEqual(spec["resource_envelope"]["expected_generated_tokens"],
                         len(spec["arms"]) * len(spec["seeds"]) * 6528 + 352)
        self.assertLessEqual(spec["resource_envelope"]["expected_generated_tokens"],
                             spec["resource_envelope"]["max_generated_tokens"])

    def test_reassignment_or_reordering_is_rejected(self):
        data = populations()
        for role in ("train", "evaluation", "preflight"):
            tampered = deepcopy(data)
            tampered[role][0] = list(reversed(tampered[role][0]))
            with self.assertRaisesRegex(ValueError, "frozen deterministic"):
                validate(tampered)


if __name__ == "__main__":
    unittest.main()
