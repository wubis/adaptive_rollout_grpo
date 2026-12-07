"""Supervise the two registered fixed-eight pilots on one already bounded T4.

Each remote process stops after one additional update. Verify and preserve that
boundary locally before dispatching the next. A failed poll can be retried
without resampling. An ambiguous dispatch requires inspection of the remote log.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from research.final_project.results_analysis import analyze


def run(session, root, first_started, lease, pause_after=None):
    cli = str(Path(sys.executable).parent / "colab")

    def cmd(args, timeout=100):
        return subprocess.check_output(
            args, text=True, stderr=subprocess.STDOUT, timeout=timeout
        )

    def cell(file, receipt):
        return cmd(
            [
                sys.executable,
                "scripts/colab_control.py",
                "exec",
                "--session",
                session,
                "--file",
                str(file),
                "--receipt",
                str(receipt),
                "--idle-timeout",
                "60",
            ]
        )

    def transfer(*args):
        for attempt in range(3):
            try:
                return cmd([cli, *args[:1], "-s", session, *map(str, args[1:])])
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep(4)

    budget = json.loads((lease / "active.json").read_text())
    deadline = budget["start_unix"] + budget["max_hours"] * 3600 - 150
    results = []
    for arm_name in ("field-low", "field-high"):
        stage = root / arm_name
        if arm_name == "field-high" and not (stage / "boundary-1/launch.json").exists():
            transfer("upload", stage / "source.zip", f"/content/{arm_name}.zip")
        for step in range(1, 5):
            evidence = stage / f"boundary-{step}"
            verified = evidence / "verified.json"
            if verified.exists():
                continue
            if time.time() > deadline - 360:
                raise RuntimeError(
                    "Insufficient supervised time for a new complete update"
                )
            evidence.mkdir(exist_ok=True)
            remote = f"/content/{arm_name}"
            if not (first_started and arm_name == "field-low" and step == 1):
                launch = evidence / "launch.py"
                source = (stage / "launch.py").read_text()
                marker = "'--steps', '1'"
                if source.count(marker) != 1:
                    raise ValueError("Unexpected stage launch template")
                launch.write_text(source.replace(marker, f"'--steps', '{step}'"))
                if not (evidence / "launch.json").exists():
                    print(cell(launch, evidence / "launch.json"), flush=True)
            log = evidence / "training.log"
            while time.time() < deadline:
                if log.exists() and f"CHECKPOINT {step} " in log.read_text():
                    break
                time.sleep(35)
                transfer(
                    "download", remote + "/training.log", evidence / "training.log"
                )
                content = (evidence / "training.log").read_text()
                if f"CHECKPOINT {step} " in content:
                    break
                if "Traceback (most recent call last):" in content:
                    raise RuntimeError(content[-3000:])
            else:
                raise RuntimeError("Lease expired before checkpoint")
            # Packaging an already-complete checkpoint is idempotent. A lost
            # WebSocket receipt does not require generating another trajectory.
            for attempt in range(3):
                try:
                    receipt = cell(
                        stage / "archive.py",
                        evidence / f"archive-{time.time_ns()}.json",
                    )
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    if attempt == 2:
                        raise
                    time.sleep(5)
            remote_hash = receipt.strip().splitlines()[-1]
            archive = evidence / "result.zip"
            transfer("download", remote + "-result.zip", archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != remote_hash:
                raise ValueError("Archive transfer mismatch")
            with zipfile.ZipFile(archive) as z:
                z.extractall(evidence)
            report = analyze(evidence / "run")
            if report["steps"][-1]["step"] != step:
                raise ValueError("Archive step mismatch")
            verified.write_text(
                json.dumps(dict(archive_sha256=remote_hash, **report), indent=2)
            )
            end = report["steps"][-1]
            print(
                arm_name,
                step,
                "tokens",
                end["training_tokens"],
                "correct",
                end["correct"],
                flush=True,
            )
            if pause_after == f"{arm_name}:{step}":
                return
        results.append(json.loads((stage / "boundary-4/verified.json").read_text()))
    (root / "pilot-results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("session")
    p.add_argument("root", type=Path)
    p.add_argument("lease", type=Path)
    p.add_argument("--first-started", action="store_true")
    p.add_argument(
        "--pause-after",
        help="Verified boundary at which to rotate leases, e.g. field-high:3",
    )
    run(**vars(p.parse_args()))
