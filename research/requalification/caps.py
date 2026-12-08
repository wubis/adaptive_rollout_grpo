"""Score exact prefixes. The decoder never sees reference answers."""

import argparse
import base64
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import mean, median


def first_box(text):
    for marker in re.finditer(r"\\boxed\s*\{", text):
        level = 1
        for i in range(marker.end(), len(text)):
            level += (text[i] == "{") - (text[i] == "}")
            if not level:
                return text[marker.start() : i + 1]
    return None


def read_log(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            rows = [json.loads(line) for line in stream]
    else:
        rows = [
            json.loads(gzip.decompress(base64.b64decode(m)))
            for m in re.findall(r"TRAJECTORY\s+([A-Za-z0-9+/=]+)", path.read_text())
        ]
    if len(rows) != 40 or len({(r["key"], r["draw"]) for r in rows}) != 40:
        raise ValueError("Expected 40 distinct trajectories")
    if len({r["key"] for r in rows}) != 8 or any(
        r["draw"] not in range(5) for r in rows
    ):
        raise ValueError("Invalid question or draw coverage")
    return sorted(rows, key=lambda r: (r["draw"], r["key"]))


def analyze(rows):
    from math_verify import parse, verify, LatexExtractionConfig

    def parsed(box):
        return (
            []
            if not box
            else parse(
                "$" + box + "$",
                extraction_config=[LatexExtractionConfig()],
                fallback_mode="no_fallback",
            )
        )

    results = []
    for cap in (256, 512, 1024):
        for sampled in (False, True):
            labels, lengths = defaultdict(list), []
            truncated = missing = 0
            for row in rows:
                if bool(row["draw"]) != sampled:
                    continue
                box = parsed(first_box(row["prefixes"][str(cap)]))
                correct = bool(
                    box
                    and verify(
                        parsed(r"\boxed{" + row["gold"].replace(",", "") + "}"), box
                    )
                )
                labels[row["key"]].append(correct)
                missing += not box
                lengths.append(min(cap, len(row["ids"])))
                truncated += len(row["ids"]) > cap or (
                    len(row["ids"]) == cap and not row["eos"]
                )
            groups = Counter(
                "uniform_correct" if all(g) else "mixed" if any(g) else "uniform_wrong"
                for g in labels.values()
            )
            results.append(
                dict(
                    cap=cap,
                    sampled=sampled,
                    n=len(lengths),
                    correct=sum(map(sum, labels.values())),
                    truncated=truncated,
                    unparseable=missing,
                    min_length=min(lengths),
                    median_length=median(lengths),
                    mean_length=mean(lengths),
                    max_length=max(lengths),
                    groups=dict(groups),
                    lengths=lengths,
                    question_rewards=dict(labels),
                )
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(read_log(args.log)), indent=2) + "\n")
