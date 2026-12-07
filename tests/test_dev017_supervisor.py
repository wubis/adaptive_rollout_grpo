"""CPU-only supervisor recovery tests; every command and signal is mocked."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts import dev017_execute as supervisor


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checkpoint_archive(*, corrupt=False, checkpoint=True):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        if checkpoint:
            files = {"weights.pt": b"weights", "optimizer.pt": b"optimizer",
                     "rng.pt": b"rng", "state.json": b"{}"}
            manifest = {"format": "trainable-checkpoint-v1",
                        "files": {name: digest(raw) for name, raw in files.items()}}
            archive.writestr("step-048/manifest.json", json.dumps(manifest))
            for name, raw in files.items():
                archive.writestr("step-048/" + name, b"changed" if corrupt and name == "weights.pt" else raw)
        else:
            archive.writestr("partial-note.json", json.dumps({"efficacy_eligible": False}))
    return stream.getvalue()


class SupervisorTests(unittest.TestCase):
    def fixture(self, root):
        spec = {
            "execution_authorized": True,
            "resource_envelope": {"gpu": "T4", "max_hours": 1.5,
                                  "max_units": 2.5, "max_rate_per_hour": 1.5},
            "arms": ["fixed8", "uniform", "mixed", "random", "coba"],
            "proposed_seeds": [331, 353, 379],
        }
        with zipfile.ZipFile(root / "source.zip", "w") as archive:
            archive.writestr("research/dev017_protocol.json", json.dumps(spec))
        (root / "registration.json").write_text(json.dumps({
            "package_sha256": digest((root / "source.zip").read_bytes())}))
        return ["preflight-317-coba.zip"] + [
            f"{seed}-{arm}.zip" for seed in spec["proposed_seeds"] for arm in spec["arms"]]

    def simulated_host(self, root, *, mode="complete"):
        names = self.fixture(root)
        raw = checkpoint_archive()
        receipts = [{"name": name, "bytes": len(raw), "sha256": digest(raw),
                     "remote_directory": "archives"} for name in names]
        partial = checkpoint_archive(checkpoint=False)
        partial_receipt = {"name": "partial-state.zip", "bytes": len(partial),
                           "sha256": digest(partial), "status": "incomplete_preservation_only",
                           "efficacy_eligible": False}
        status = {
            "receipts": receipts if mode == "complete" else receipts[:2],
            "progress": {"step": 48},
            "series": {"status": "complete"} if mode == "complete" else None,
            "errors": {} if mode in ("complete", "unregistered") else {"worker.failure.json": {}},
            "running": mode == "complete", "log_tail": "",
        }
        if mode == "unregistered":
            status["receipts"] = [dict(receipts[0], name="999-coba.zip")]
        calls, usage_count = [], 0

        def command(args, **kwargs):
            nonlocal usage_count
            calls.append((args, kwargs))
            if args[0] == "fixture-colab" and args[1] == "usage":
                usage_count += 1
                active = usage_count == 2
                return SimpleNamespace(returncode=0, stdout=(
                    "Current balance: 34.25 compute units\n"
                    f"Usage rate: {1.32 if active else 0}/hr\nActive assignments: {int(active)}\n"), stderr="")
            if "exec" in args:
                filename = args[args.index("--file") + 1]
                Path(args[args.index("--receipt") + 1]).write_text(json.dumps({"status": "passed"}))
                if filename.endswith("preserve-partial.py") and mode == "snapshot-failure":
                    raise subprocess.TimeoutExpired(args, kwargs["timeout"])
                return SimpleNamespace(returncode=0, stdout=(
                    "DEV017 " + json.dumps(status) if filename.endswith("inspect.py") else ""), stderr="")
            if args[0] == "fixture-colab" and args[1] == "download":
                remote, destination = args[-2], Path(args[-1])
                if remote.endswith("partial-state.receipt.json"):
                    if mode == "snapshot-failure":
                        return SimpleNamespace(returncode=1, stdout="", stderr="fixture unavailable")
                    destination.write_text(json.dumps(partial_receipt))
                elif remote.endswith(".zip"):
                    destination.write_bytes(partial if remote.endswith("partial-state.zip") else raw)
                else:
                    destination.write_bytes(b"{}")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if (args[0] == "fixture-colab" and args[1] in ("stop", "upload")) or "ensure" in args:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            raise AssertionError("Unmocked external command")

        return names, calls, command

    def run_host(self, root, command):
        # Constant clocks are sufficient: every fixture returns a terminal state
        # on the first inspection. An unexpected retry must never sleep or hang.
        with patch.object(supervisor.subprocess, "run", side_effect=command), \
                patch.object(supervisor, "time", return_value=1000000.), \
                patch.object(supervisor, "monotonic", return_value=10.), \
                patch.object(supervisor, "sleep", side_effect=AssertionError("Unexpected wait")), \
                redirect_stdout(io.StringIO()):
            supervisor.execute(root, "dev017-fixture", "fixture-colab")

    def test_preflight_and_all_fifteen_runs_required_and_unregistered_archive_rejected(self):
        for mode in ("complete", "unregistered"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(
                    prefix="dev017-supervisor-", dir="artifacts") as tmp:
                root = Path(tmp).resolve()
                names, calls, command = self.simulated_host(root, mode=mode)
                if mode == "complete":
                    self.run_host(root, command)
                    self.assertEqual({p.name for p in (root / "downloads").glob("*.zip")}, set(names))
                    self.assertEqual(len(names), 16)
                    self.assertTrue(json.loads((root / "release.json").read_text())["completed"])
                else:
                    with self.assertRaisesRegex(ValueError, "Unexpected trajectory"):
                        self.run_host(root, command)
                    self.assertFalse(any("999-coba.zip" in arg for args, _ in calls for arg in args))
                self.assertTrue(any(args[:2] == ["fixture-colab", "stop"] for args, _ in calls))
                self.assertEqual(json.loads((root / "release.json").read_text())["final"]["active"], 0)

    def test_worker_failure_and_snapshot_failure_both_release_owned_runtime(self):
        for mode in ("worker-failure", "snapshot-failure"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(
                    prefix="dev017-supervisor-", dir="artifacts") as tmp:
                root = Path(tmp).resolve()
                _, calls, command = self.simulated_host(root, mode=mode)
                with self.assertRaisesRegex(RuntimeError, "Worker failure"):
                    self.run_host(root, command)
                note = json.loads((root / "partial-preservation.json").read_text())
                self.assertFalse(note["efficacy_eligible"])
                self.assertEqual(note["status"], "preserved_incomplete" if mode == "worker-failure" else "preservation_failed")
                release = json.loads((root / "release.json").read_text())
                self.assertFalse(release["completed"])
                self.assertEqual(release["final"]["active"], 0)
                if mode == "worker-failure":
                    self.assertEqual(note["verified_checkpoints"], 0)
                    self.assertTrue((root / "downloads/partial-state.zip").is_file())
                snapshot_calls = [(args, kw) for args, kw in calls if "--file" in args
                                  and args[args.index("--file") + 1].endswith("preserve-partial.py")]
                self.assertEqual(len(snapshot_calls), 1)
                self.assertLessEqual(snapshot_calls[0][1]["timeout"], 40)
                self.assertTrue(any(args[:2] == ["fixture-colab", "stop"] for args, _ in calls))

    def test_archive_hash_and_checkpoint_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="dev017-supervisor-", dir="artifacts") as tmp:
            path = Path(tmp) / "archive.zip"
            for corrupt in (False, True):
                raw = checkpoint_archive(corrupt=corrupt)
                path.write_bytes(raw)
                receipt = {"bytes": len(raw), "sha256": digest(raw)}
                if corrupt:
                    with self.assertRaisesRegex(ValueError, "Checkpoint file"):
                        supervisor.verify_archive(path, receipt)
                else:
                    self.assertEqual(supervisor.verify_archive(path, receipt), 1)
                    with self.assertRaisesRegex(ValueError, "size or SHA256"):
                        supervisor.verify_archive(path, dict(receipt, sha256="0" * 64))
            raw = checkpoint_archive(checkpoint=False)
            path.write_bytes(raw)
            receipt = {"bytes": len(raw), "sha256": digest(raw)}
            with self.assertRaisesRegex(ValueError, "no verified checkpoint"):
                supervisor.verify_archive(path, receipt)
            self.assertEqual(supervisor.verify_archive(path, receipt, require_checkpoint=False), 0)

    def test_partial_snapshot_signals_only_verified_own_group_and_keeps_pending_spend(self):
        for owned in (False, True):
            with self.subTest(owned=owned), tempfile.TemporaryDirectory(
                    prefix="dev017-supervisor-", dir="artifacts") as tmp:
                base = Path(tmp).resolve()
                active = base / "artifacts/dev017-live/runs/331-fixed8"
                active.mkdir(parents=True)
                (active / "ledger.json").write_text(json.dumps({"training": 64, "pending": {"n": 4}}))
                (active / "draws.jsonl").write_text('{"sampled":true}\n')
                (base / "worker-process.json").write_text(json.dumps({"pid": 22222}))
                proc = base / "fake-proc/22222"
                proc.mkdir(parents=True)
                (proc / "cmdline").write_bytes(b"timeout\x00research.run_dev017" if owned else b"unrelated-worker")
                if owned:
                    checkpoint = active / "step-001"
                    checkpoint.mkdir()
                    (checkpoint / "weights.pt").write_bytes(b"saved")
                    (checkpoint / "manifest.json").write_text(json.dumps({
                        "format": "trainable-checkpoint-v1", "files": {"weights.pt": digest(b"saved")}}))
                    damaged = active / "step-002"
                    damaged.mkdir()
                    (damaged / "manifest.json").write_text(json.dumps({
                        "format": "trainable-checkpoint-v1", "files": {"weights.pt": digest(b"missing")}}))
                signals = []
                def fake_signal(pid, signum):
                    signals.append((pid, signum))
                    if signum != signal.SIGTERM:
                        raise ProcessLookupError()
                code = supervisor.PARTIAL.replace("/content/dev017", str(base)).replace(
                    "'/proc'", repr(str(base / "fake-proc")))
                with patch.object(os, "getpgrp", return_value=22223), \
                        patch.object(os, "getpgid", return_value=22222), \
                        patch.object(os, "killpg", side_effect=fake_signal), redirect_stdout(io.StringIO()):
                    exec(compile(code, "fixture-partial", "exec"), {})
                receipt = json.loads((base / "partial-state.receipt.json").read_text())
                self.assertFalse(receipt["efficacy_eligible"])
                self.assertEqual(supervisor.verify_archive(base / "partial-state.zip", receipt,
                                                           require_checkpoint=False), int(owned))
                if owned:
                    self.assertEqual(signals[0], (22222, signal.SIGTERM))
                    self.assertTrue(all(pid == 22222 for pid, _ in signals))
                    self.assertEqual(receipt["latest_complete_checkpoint"], "step-001")
                else:
                    self.assertEqual(signals, [])
                    self.assertEqual(receipt["termination"], "worker_identity_unverified_no_signal")
                with zipfile.ZipFile(base / "partial-state.zip") as archive:
                    self.assertEqual(json.loads(archive.read("runs/331-fixed8/ledger.json"))["pending"], {"n": 4})
                    self.assertEqual(archive.read("runs/331-fixed8/draws.jsonl"), b'{"sampled":true}\n')
                    self.assertFalse(any("step-002" in name for name in archive.namelist()))

    def test_package_tampering_fails_before_any_command(self):
        with tempfile.TemporaryDirectory(prefix="dev017-supervisor-", dir="artifacts") as tmp:
            root = Path(tmp).resolve()
            self.fixture(root)
            (root / "registration.json").write_text(json.dumps({"package_sha256": "0" * 64}))
            with patch.object(supervisor.subprocess, "run") as command:
                with self.assertRaisesRegex(ValueError, "Prepared package differs"):
                    supervisor.execute(root, "dev017-fixture", "fixture-colab")
            command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
