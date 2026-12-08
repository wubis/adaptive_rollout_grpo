"""Run whole qualification collections on supervised T4 assignments and verify each archive."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from research.requalification.stage import build

CLI = ".venv/bin/colab"


def execute(root, parent=None):
    root.mkdir(parents=True, exist_ok=True)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source_file = root / "source.txt"
    if source_file.exists():
        source = source_file.read_text().strip()
    source_file.write_text(source + "\n")
    previous = parent
    for boundary in [2, 4, 6, 8, 10, 12, 14, 16, 17]:
        dest = root / f"boundary-{boundary:02}"
        archive = dest / "evidence.zip"
        verified = dest / "verified.json"
        if verified.exists():
            if (
                hashlib.sha256(archive.read_bytes()).hexdigest()
                != json.loads(verified.read_text())["archive_sha256"]
            ):
                raise ValueError("Previously verified archive changed")
            previous = archive
            with zipfile.ZipFile(archive) as z:
                if (
                    json.loads(z.read("out/trajectory.json")).get("panel_admitted")
                    is False
                ):
                    return
            continue
        dest.mkdir(parents=True, exist_ok=True)
        stamp = str(time.time_ns())
        attempt = dest / stamp
        attempt.mkdir()
        session = "vigor-qual959-" + stamp
        resume_sha = (
            hashlib.sha256(previous.read_bytes()).hexdigest() if previous else None
        )
        script = attempt / "remote.py"
        build(
            script,
            stop_after=boundary,
            resume_sha=resume_sha,
            hard_panel=parent is not None,
            commit=source,
        )
        lease_dir = attempt / "lease"
        with (attempt / "lease.log").open("w") as monitor:
            lease = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "scripts.dev016_lease",
                    CLI,
                    session,
                    str(lease_dir),
                ],
                stdout=monitor,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 240
                while not (lease_dir / "active.json").exists():
                    if lease.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("T4 lease did not become active")
                    time.sleep(4)
                if previous:
                    subprocess.run(
                        [
                            CLI,
                            "upload",
                            "-s",
                            session,
                            str(previous),
                            "/content/resume.zip",
                        ],
                        check=True,
                        timeout=240,
                    )
                subprocess.run(
                    [CLI, "upload", "-s", session, str(script), "/content/stage.py"],
                    check=True,
                    timeout=120,
                )
                runner = attempt / "start.py"
                runner.write_text(
                    "from pathlib import Path\nimport subprocess,sys\n"
                    "guard=Path('/content/stage.started')\n"
                    "if not guard.exists():\n"
                    "    with guard.open('x'): pass\n"
                    "    with open('/content/stage.log','w') as log:\n"
                    "        subprocess.Popen(['bash','-c',sys.executable+' -u /content/stage.py; echo $? > /content/stage.exit'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\n"
                )
                for attempt_number in range(3):
                    launch = subprocess.run(
                        [
                            CLI,
                            "exec",
                            "-s",
                            session,
                            "--file",
                            str(runner),
                            "--timeout",
                            "90",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    (attempt / f"launch-{attempt_number}.log").write_text(
                        launch.stdout + launch.stderr
                    )
                    if launch.returncode == 0:
                        break
                    time.sleep(5)
                end = time.monotonic() + 4800
                while time.monotonic() < end and lease.poll() is None:
                    listing = subprocess.run(
                        [CLI, "ls", "-s", session, "/content"],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if "stage.exit" in listing.stdout.splitlines():
                        break
                    if (
                        "stage.started" not in listing.stdout.splitlines()
                        and launch.returncode
                    ):
                        raise RuntimeError("Remote launch not confirmed")
                    time.sleep(55)
                else:
                    raise RuntimeError(
                        "Remote stage exceeded lease or execution window"
                    )
                for remote, local in [
                    ("stage.log", "runtime.log"),
                    ("stage.exit", "status.txt"),
                ]:
                    subprocess.run(
                        [
                            CLI,
                            "download",
                            "-s",
                            session,
                            "/content/" + remote,
                            str(attempt / local),
                        ],
                        check=True,
                        timeout=120,
                    )
                with (attempt / "download.log").open("w") as log:
                    subprocess.run(
                        [
                            CLI,
                            "download",
                            "-s",
                            session,
                            "/content/overfit-evidence.zip",
                            str(attempt / "evidence.zip"),
                        ],
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=240,
                    )
                payload = attempt / "evidence.zip"
                sha = hashlib.sha256(payload.read_bytes()).hexdigest()
                if sha not in (attempt / "runtime.log").read_text():
                    raise RuntimeError("Remote and local archive digests differ")
                if int((attempt / "status.txt").read_text()):
                    raise RuntimeError("Remote training failed; evidence preserved")
                with zipfile.ZipFile(payload) as z:
                    state = json.loads(z.read("out/trajectory.json"))
                    if (
                        state["step"] != boundary
                        or z.read("commit.txt").decode().strip() != source
                    ):
                        raise ValueError("Incorrect checkpoint or source")
                    manifest = json.loads(
                        z.read(f"out/collection-{boundary:02}/manifest.json")
                    )
                    assert (
                        hashlib.sha256(z.read("out/responses.jsonl")).hexdigest()
                        == manifest["rollout_sha256"]
                    )
                    assert (
                        hashlib.sha256(z.read("out/evaluation.jsonl")).hexdigest()
                        == state["eval_digest"]
                    )
                    for name, h in manifest["files"].items():
                        assert (
                            hashlib.sha256(
                                z.read(f"out/collection-{boundary:02}/" + name)
                            ).hexdigest()
                            == h
                        )
                payload.replace(archive)
                verified.write_text(
                    json.dumps(
                        dict(
                            archive_sha256=sha,
                            source=source,
                            step=boundary,
                            generated=state["ledger"]["generated"],
                            optimized=state["optimized"],
                        )
                    )
                    + "\n"
                )
                previous = archive
                print("VERIFIED", boundary, flush=True)
                if state.get("panel_admitted") is False:
                    print("PANEL_STOP", flush=True)
                    return
            finally:
                lease_dir.mkdir(exist_ok=True)
                (lease_dir / "release").touch()
                lease.wait(timeout=150)
                if (
                    not (lease_dir / "released.json").exists()
                    or json.loads((lease_dir / "released.json").read_text())[
                        "remaining_assignments"
                    ]
                ):
                    raise RuntimeError("GPU release not verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--parent", type=Path)
    execute(**vars(p.parse_args()))
