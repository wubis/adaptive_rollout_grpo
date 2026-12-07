"""Advance the registered trajectory on bounded, foreground Colab T4 assignments."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import zipfile

from research.requalification.segments import CLI
from research.requalification.stage import build


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usage(path):
    report = subprocess.check_output([CLI, "usage"], text=True, timeout=45)
    path.write_text(report)
    return [
        float(re.search(label + r":\s*([\d.]+)", report)[1])
        for label in ("Current balance", "Usage rate", "Active assignments")
    ]


def segment(attempt, previous, boundary, source):
    script = attempt / "remote.py"
    build(script, boundary, digest(previous), hard_panel=True, commit=source)
    script.write_text(
        "import time\nfrom pathlib import Path\n"
        "for _ in range(360):\n"
        "    if Path('/content/resume.ready').exists(): break\n"
        "    time.sleep(1)\n"
        "else: raise RuntimeError('Checkpoint upload timed out')\n" + script.read_text()
    )
    ready = attempt / "ready"
    ready.touch()
    name = "vigor-fg-" + attempt.name
    balance, rate, active = usage(attempt / "before.txt")
    if active or rate or balance < 2.5:
        raise RuntimeError("Reservation unavailable")
    start = time.monotonic()
    log = attempt / "runtime.log"
    proc = None
    try:
        with log.open("w") as stream:
            proc = subprocess.Popen(
                [
                    CLI,
                    "run",
                    "--gpu",
                    "T4",
                    "--keep",
                    "--session",
                    name,
                    "--timeout",
                    "4750",
                    str(script),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            while "Session READY" not in log.read_text():
                if proc.poll() is not None or time.monotonic() - start > 180:
                    raise RuntimeError("Session startup failed")
                time.sleep(2)
            _, rate, active = usage(attempt / "active.txt")
            if active != 1 or not 0 < rate <= 1.5:
                raise RuntimeError("Unexpected T4 account rate")
            for local, remote in [(previous, "resume.zip"), (ready, "resume.ready")]:
                subprocess.run(
                    [CLI, "upload", "-s", name, str(local), "/content/" + remote],
                    check=True,
                    timeout=210,
                )
            rc = proc.wait(timeout=max(1, 5000 - (time.monotonic() - start)))
        payload = attempt / "evidence.zip"
        subprocess.run(
            [
                CLI,
                "download",
                "-s",
                name,
                "/content/overfit-evidence.zip",
                str(payload),
            ],
            check=True,
            timeout=180,
        )
        sha = digest(payload)
        if rc or "ARCHIVE_SHA " + sha not in log.read_text():
            raise RuntimeError("Training failure or archive transfer mismatch")
        with zipfile.ZipFile(payload) as z:
            state = json.loads(z.read("out/trajectory.json"))
            prefix = f"out/collection-{boundary:02}/"
            manifest = json.loads(z.read(prefix + "manifest.json"))
            assert (
                z.read("commit.txt").decode().strip() == source
                and state["step"] == boundary
            )
            assert json.loads(z.read(prefix + "state.json")) == state
            for filename, expected in {
                **{prefix + n: h for n, h in manifest["files"].items()},
                "out/responses.jsonl": manifest["rollout_sha256"],
                "out/evaluation.jsonl": state["eval_digest"],
            }.items():
                assert hashlib.sha256(z.read(filename)).hexdigest() == expected
        payload.replace(attempt.parent / "evidence.zip")
        (attempt.parent / "verified.json").write_text(
            json.dumps(dict(archive_sha256=sha, source=source, step=boundary)) + "\n"
        )
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
        subprocess.run([CLI, "stop", "-s", name], timeout=60)
        _, _, active = usage(attempt / "after.txt")
        (attempt / "seconds.txt").write_text(str(time.monotonic() - start))
        if active:
            raise RuntimeError("GPU release requires reconciliation")


def run(root):
    source = (root / "source.txt").read_text().strip()
    previous = None
    for boundary in (2, 4, 5, 8, 9, 12, 13, 16, 17):
        dest = root / f"boundary-{boundary:02}"
        dest.mkdir(exist_ok=True)
        receipt = dest / "verified.json"
        if not receipt.exists():
            if previous is None:
                raise ValueError("Missing verified parent")
            attempt = dest / str(time.time_ns())
            attempt.mkdir()
            segment(attempt, previous, boundary, source)
        previous = dest / "evidence.zip"
        if digest(previous) != json.loads(receipt.read_text())["archive_sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        print("VERIFIED", boundary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
