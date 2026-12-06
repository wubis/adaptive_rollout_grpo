"""Summarize GPU allocation, utilization samples and displayed Colab charges."""
import argparse
import csv
import json
from pathlib import Path
import re


def usage_field(report, key):
    match = re.search(r'^' + re.escape(key) + r':\s*([0-9.]+)', report, re.MULTILINE)
    if not match:
        raise ValueError(f"Missing Colab usage field {key}")
    return float(match[1])


def compute(verified, telemetry, proof, initial_usage, final_usage):
    run = verified["execution"]
    with telemetry.open() as stream:
        samples = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    if len(samples) < 2 or any(not 0 <= row["utilization_pct"] <= 100 for row in samples):
        raise ValueError("Incomplete GPU telemetry")

    active_seconds = energy_joules = observed_seconds = 0.0
    for first, second in zip(samples, samples[1:]):
        seconds = second["unix"] - first["unix"]
        if seconds <= 0:
            raise ValueError("GPU telemetry timestamps are out of order")
        # Avoid interpolation over an outage in the five-second sampler.
        if seconds > 30:
            continue
        active_seconds += seconds * (first["utilization_pct"] + second["utilization_pct"]) / 200
        energy_joules += seconds * (first["power_w"] + second["power_w"]) / 2
        observed_seconds += seconds
    if not observed_seconds:
        raise ValueError("No usable telemetry intervals")

    if proof["archive_sha256"] != verified["archive_sha256"]:
        raise ValueError("The hardware proof and reconciled archive have different identities")
    before = usage_field(initial_usage, "Current balance")
    after = usage_field(final_usage, "Current balance")
    span = samples[-1]["unix"] - samples[0]["unix"]
    return dict(
        archive_sha256=verified["archive_sha256"],
        upstream_checkpoint_sha256=proof["weight_sha256"],
        baseline_commit=proof["baseline"],
        worker_wall_seconds=run["elapsed_seconds"],
        torch_peak_bytes=run["peak_bytes"],
        device_bytes=run["memory_bytes"],
        sampled_span_seconds=span,
        covered_interval_seconds=observed_seconds,
        samples=len(samples),
        sampled_active_equivalent_seconds=active_seconds,
        average_sampled_utilization_pct=100 * active_seconds / observed_seconds,
        sampled_board_energy_kwh=energy_joules / 3.6e6,
        sampled_peak_board_memory_mib=max(row["memory_mib"] for row in samples),
        displayed_initial_units=before,
        displayed_final_units=after,
        displayed_balance_change=round(before - after, 2),
        observed_units_per_hour=usage_field(initial_usage, "Usage rate"),
        active_assignments_after_release=int(usage_field(final_usage, "Active assignments")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control_dir", type=Path)
    root = parser.parse_args().control_dir
    result = compute(
        json.loads((root / "verified.json").read_text()),
        root / "gpu-samples.csv",
        json.loads((root / "final-proof.json").read_text()),
        (root / "usage-start.txt").read_text(),
        (root / "usage-end.txt").read_text(),
    )
    print(json.dumps(result, indent=2, allow_nan=False))
