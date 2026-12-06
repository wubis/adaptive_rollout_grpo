"""Preserve each completed trajectory and verify archive SHA, CRC and checkpoint files."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import sleep, time
import zipfile

from learning_controls import save
from scripts.watch_dev015 import verify_file

REMOTE = "/content/dev016/artifacts/dev016/archives/"


def verify_checkpoints(path):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith("/manifest.json"):
                continue
            manifest = json.loads(z.read(name))
            for part, expected in manifest["files"].items():
                if (
                    hashlib.sha256(z.read(str(Path(name).parent / part))).hexdigest()
                    != expected
                ):
                    raise ValueError("Checkpoint file digest differs")


def watch(stage, out, session, cli, deadline=None):
    out.mkdir(parents=True, exist_ok=True)
    while deadline is None or time() < deadline:
        receipt = out / f"inspect-{time():.6f}.json"
        try:
            call = subprocess.run(
                [
                    sys.executable,
                    "scripts/colab_control.py",
                    "exec",
                    "--session",
                    session,
                    "--file",
                    "scripts/dev016_preserve.py",
                    "--receipt",
                    str(receipt),
                    "--idle-timeout",
                    "100",
                ],
                capture_output=True,
                text=True,
                timeout=150,
                check=True,
            )
            state = json.loads(
                next(
                    line[7:]
                    for line in call.stdout.splitlines()
                    if line.startswith("DEV016 ")
                )
            )
            for info in state["receipts"]:
                name = info["name"]
                if Path(name).name != name:
                    raise ValueError("Invalid archive name")
                dest = out / (name + ".zip")
                if not dest.exists():
                    tmp = dest.with_suffix(".partial")
                    subprocess.run(
                        [
                            cli,
                            "download",
                            "-s",
                            session,
                            REMOTE + name + ".zip",
                            str(tmp),
                        ],
                        check=True,
                        timeout=240,
                        stdout=subprocess.DEVNULL,
                    )
                    verify_file(tmp, info)
                    verify_checkpoints(tmp)
                    tmp.replace(dest)
                    print("Preserved", name, info["sha256"], flush=True)
            save(out / "latest.json", state)
            if stage in ("algebra", "reference") and (out / (stage + ".zip")).exists():
                return
            if stage in ("control", "product") and state["decision"] is not None:
                return
            if "Traceback (most recent call last)" in state["logs"].get(stage, ""):
                raise RuntimeError(state["logs"][stage])
        except (
            subprocess.TimeoutExpired,
            subprocess.CalledProcessError,
            StopIteration,
        ) as exc:
            print("Transport needs reconciliation", type(exc).__name__, flush=True)
        sleep(30)
    raise TimeoutError("Supervised session deadline reached")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("algebra", "reference", "control", "product"))
    p.add_argument("out", type=Path)
    p.add_argument("--session", default="dev016-t4")
    p.add_argument("--cli", default=".venv/bin/colab")
    a = p.parse_args()
    watch(a.stage, a.out, a.session, a.cli)
