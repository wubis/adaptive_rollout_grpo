"""Reconcile completed optimizer collections and detect uncommitted generated draws."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import zipfile


def summarize(archive, out):
    with zipfile.ZipFile(archive) as z:
        raw = z.read("out/responses.jsonl")
        state = (
            json.loads(z.read("out/trajectory.json"))
            if "out/trajectory.json" in z.namelist()
            else {"records": []}
        )
        source = z.read("commit.txt").decode().strip()
        stops = (
            json.loads(z.read("out/screen_stop.json"))
            if "out/screen_stop.json" in z.namelist()
            else None
        )
        manifests = [p for p in z.namelist() if p.endswith("/manifest.json")]
        if manifests:
            manifest = json.loads(z.read(manifests[-1]))
            for name, expected in manifest["files"].items():
                assert (
                    hashlib.sha256(
                        z.read(manifests[-1].rsplit("/", 1)[0] + "/" + name)
                    ).hexdigest()
                    == expected
                )
        else:
            manifest = None
    rows = [json.loads(line) for line in raw.splitlines()]
    groups = defaultdict(list)
    for r in rows:
        groups[r["collection"]].append(r)
    records = []
    for c, batch in sorted(groups.items()):
        keys = list(dict.fromkeys(r["key"] for r in batch))
        assert len({(r["key"], r["draw"]) for r in batch}) == len(batch)
        clean = [r for r in batch if not r["key"].startswith("5b78c5")]
        sizes = [sum(r["key"] == k for r in batch) for k in keys]
        scores = [[r["reward"] for r in batch if r["key"] == k] for k in keys]
        rec = dict(
            collection=c,
            draws=len(batch),
            sizes=sizes,
            sampled_correct=sum(r["reward"] for r in batch),
            unambiguous_correct=sum(r["reward"] for r in clean),
            unambiguous_draws=len(clean),
            mixed=sum(len(set(g)) > 1 for g in scores),
            truncated=sum(not r["eos"] for r in batch),
            generated=sum(len(r["ids"]) for r in batch),
        )
        if c < len(state["records"]):
            stored = state["records"][c]
            assert (
                rec["generated"] == stored["generated"]
                and scores == stored["question_rewards"]
            )
            rec.update(
                {
                    k: stored[k]
                    for k in [
                        "preceding_updates",
                        "logical_prompt_tokens",
                        "unparseable",
                        "fixed_reference_kl",
                        "seconds",
                        "peak_bytes",
                    ]
                }
            )
            if "ppo" in stored:
                result = stored["ppo"]
                assert (
                    result["generated"] == rec["generated"]
                    and result["optimized"] == 2 * rec["generated"]
                )
                rec["optimizer_updates"] = len(result["updates"])
                rec["optimized"] = result["optimized"]
                rec["initial_max_error"] = result["initial_max_error"]
                rec["updates"] = result["updates"]
        records.append(rec)
    if manifest:
        committed = state["step"]
        prefix = b"".join(
            s
            for s in raw.splitlines(keepends=True)
            if json.loads(s)["collection"] < committed
        )
        assert hashlib.sha256(prefix).hexdigest() == manifest["rollout_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "overfit.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    summary = dict(
        source=source,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        screen_stop=stops,
        records=records,
        completed_collections=len(state["records"]),
        raw_sha256=hashlib.sha256(raw).hexdigest(),
    )
    (out / "overfit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(summarize(a.archive, a.out)["completed_collections"])
