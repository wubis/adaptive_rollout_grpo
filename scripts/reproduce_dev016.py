"""Reproduce the bounded GPU study in a new private output directory."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from research.dev016_analysis import analyze
from research.dev016_reference import package


def verify_and_release(root):
    analyze(root, released=False)
    (root / "lease/release").touch()


def reproduce(root, cli, session, archives, product):
    root.mkdir(parents=True, exist_ok=False)
    if archives is not None:
        package(archives, root / "adapters.zip")
    lease = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "scripts.dev016_lease",
            cli,
            session,
            str(root / "lease"),
            *(["--product"] if product else []),
        ]
    )
    try:
        deadline = monotonic() + 200
        while not (root / "lease/active.json").exists():
            if lease.poll() is not None or monotonic() > deadline:
                raise RuntimeError("T4 acquisition failed")
            sleep(1)
        for stage in ("product",) if product else ("algebra", "reference", "control"):
            if stage == "reference":
                if archives is None:
                    continue
                subprocess.run(
                    [
                        cli,
                        "upload",
                        "-s",
                        session,
                        str(root / "adapters.zip"),
                        "/content/dev016/artifacts/dev016/adapters.zip",
                    ],
                    check=True,
                    timeout=240,
                )
            # Reproduce the exact computational worker, with the current host's
            # supervision, accounting and verification.
            source = {
                "algebra": "5a25669f7ecbbab7771a3b671bc55a84d3c9d7cb",
                "reference": "dc15dafd9e04b9b49caaa40832f12ec009f62609",
                "control": "dc15dafd9e04b9b49caaa40832f12ec009f62609",
                "product": "954bc9e8fa9b8acde38c1f119adde852d786acbc",
            }[stage]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.dev016_launch",
                    stage,
                    str(root),
                    "--source",
                    source,
                    "--cli",
                    cli,
                ],
                check=True,
            )
        verify_and_release(root)
    finally:
        # Preserve completed stages as they finish. A failed worker leaves its
        # previous verified archives local and the lease supervisor bounds cost.
        (root / "lease").mkdir(exist_ok=True)
        (root / "lease/release").touch()
        if lease.wait(timeout=200):
            raise RuntimeError("Check the lease release receipt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--archives",
        type=Path,
        help="Optional DEV-015 archives for the zero-generation replay",
    )
    p.add_argument("--cli", default=".venv/bin/colab")
    p.add_argument("--session", default="dev016-t4")
    p.add_argument("--product", action="store_true")
    a = p.parse_args()
    reproduce(a.out, a.cli, a.session, a.archives, a.product)
