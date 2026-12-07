"""Run one isolated adaptive GPU update after the fixed-eight stage has stopped."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from research.final_project.results_analysis import analyze


def run(session, stage, deadline):
    cli = str(Path(sys.executable).parent / "colab")

    def command(args):
        return subprocess.check_output(
            args, text=True, stderr=subprocess.STDOUT, timeout=120
        )

    def cell(source, destination):
        return command(
            [
                sys.executable,
                "scripts/colab_control.py",
                "exec",
                "--session",
                session,
                "--file",
                str(source),
                "--receipt",
                str(destination),
                "--idle-timeout",
                "60",
            ]
        )

    remote = "/content/" + stage.name
    final = stage / "complete"
    final.mkdir(exist_ok=True)
    if (final / "verified.json").exists():
        return
    if deadline - time.time() < 480:
        raise RuntimeError("Insufficient managed time for complete update")
    if not (stage / "launch.json").exists():
        command(
            [cli, "upload", "-s", session, str(stage / "source.zip"), remote + ".zip"]
        )
        print(cell(stage / "launch.py", stage / "launch.json"), flush=True)
    while time.time() < deadline:
        time.sleep(40)
        command(
            [
                cli,
                "download",
                "-s",
                session,
                remote + "/training.log",
                str(final / "training.log"),
            ]
        )
        log = (final / "training.log").read_text()
        if "CHECKPOINT 1 " in log:
            break
        if "Traceback (most recent call last):" in log:
            raise RuntimeError(log[-3000:])
    else:
        raise RuntimeError("Checkpoint missing at deadline")
    for attempt in range(3):
        try:
            receipt = cell(
                stage / "archive.py", final / f"archive-{time.time_ns()}.json"
            )
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            time.sleep(5)
    checksum = receipt.strip().splitlines()[-1]
    archive = final / "result.zip"
    command([cli, "download", "-s", session, remote + "-result.zip", str(archive)])
    if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
        raise ValueError("Incomplete transfer")
    with zipfile.ZipFile(archive) as z:
        z.extractall(final)
    report = analyze(final / "run")
    (final / "verified.json").write_text(
        json.dumps(dict(archive_sha256=checksum, **report), indent=2)
    )
    print(stage.name, report["steps"][-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("session")
    p.add_argument("stage", type=Path)
    p.add_argument("lease", type=Path)
    args = p.parse_args()
    meta = json.loads((args.lease / "active.json").read_text())
    run(args.session, args.stage, meta["start_unix"] + meta["max_hours"] * 3600 - 150)
