"""Supervise one named T4 for the registered wall-clock and account budget."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep, time

from research.dev014_compute import usage_field


def run(cli, session, out, product=False):
    protocol = "dev016_product_protocol.json" if product else "dev016_protocol.json"
    spec = json.loads((Path("research") / protocol).read_text())["resource"]
    out.mkdir(parents=True, exist_ok=False)

    def usage(name):
        raw = subprocess.check_output([cli, "usage"], text=True, timeout=35)
        (out / (name + ".txt")).write_text(raw)
        return (
            usage_field(raw, "Current balance"),
            usage_field(raw, "Usage rate"),
            int(re.search(r"Active assignments:\s*(\d+)", raw).group(1)),
        )

    initial, rate, active = usage("before")
    if active or rate or initial < spec["max_units"]:
        raise RuntimeError("T4 reservation unavailable")
    start = monotonic()
    allocated = False
    try:
        subprocess.run(
            [
                sys.executable,
                "scripts/colab_control.py",
                "ensure",
                "--session",
                session,
                "--gpus",
                spec["gpu"],
            ],
            check=True,
            timeout=180,
        )
        allocated = True
        while True:
            balance, rate, active = usage("latest")
            if active != 1 or not 0 < rate <= spec["max_rate_per_hour"]:
                raise RuntimeError("Assignment count or rate differs from reservation")
            if not (out / "active.json").exists():
                (out / "active.json").write_text(
                    json.dumps(
                        dict(
                            start_unix=time() - (monotonic() - start),
                            start_balance=initial,
                            rate=rate,
                            session=session,
                            max_hours=spec["max_hours"],
                        )
                    )
                )
            if (
                (out / "release").exists()
                or monotonic() - start >= spec["max_hours"] * 3600 - 90
                or initial - balance >= spec["max_units"] - 0.10
            ):
                break
            sleep(20)
    finally:
        if allocated:
            subprocess.run([cli, "stop", "-s", session], check=True, timeout=60)
            _, _, remaining = usage("after")
            (out / "released.json").write_text(
                json.dumps(
                    dict(seconds=monotonic() - start, remaining_assignments=remaining)
                )
            )
            if remaining:
                raise RuntimeError("Release needs reconciliation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cli")
    p.add_argument("session")
    p.add_argument("out", type=Path)
    p.add_argument("--product", action="store_true")
    a = p.parse_args()
    run(a.cli, a.session, a.out, a.product)
