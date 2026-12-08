"""Reconcile streamed evaluations and change only evaluation metadata of a verified checkpoint."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

from research.requalification.caps import first_box


def reconcile(log, parent, root):
    from math_verify import parse, LatexExtractionConfig

    here = Path(__file__).parent
    raw = log.read_text()
    rows = [
        json.loads(gzip.decompress(base64.b64decode(x)))
        for x in re.findall(r"^EVAL_ROW (\S+)", raw, re.M)
    ]
    result = json.loads(re.search(r"^EVAL_RESULT (.+)$", raw, re.M)[1])
    panel = json.loads((here / "hard_panel.json").read_text())
    assert {(r["key"], r["draw"]) for r in rows} == {
        (k, i) for k in panel["validation"] for i in range(5)
    } and len(rows) == 320
    assert all(r["step"] == 0 and r["reward"] in (0, 1) for r in rows)
    for k in panel["validation"]:
        obs = sorted((r for r in rows if r["key"] == k), key=lambda r: r["draw"])
        assert [r["reward"] for r in obs] == [result["greedy"][k], *result["scores"][k]]
    sampled = [r for r in rows if r["draw"]]
    assert result["pass1"] == sum(r["reward"] for r in sampled) / 256
    assert result["generated"] == sum(len(r["ids"]) for r in rows)

    def parseable(r):
        box = first_box(r["text"])
        return bool(
            box
            and parse(
                "$" + box + "$",
                extraction_config=[LatexExtractionConfig()],
                fallback_mode="no_fallback",
            )
        )

    missing = sum(not parseable(r) for r in sampled)
    capped = sum(not r["eos"] for r in sampled)
    mixed = sum(len(set(g)) > 1 for g in result["scores"].values())
    admit = result["pass1"] <= 0.90 and mixed >= 8 and max(missing, capped) <= 25
    payload = b"".join((json.dumps(r) + "\n").encode() for r in rows)
    (here / "hard_baseline.jsonl.gz").write_bytes(gzip.compress(payload, mtime=0))
    (here / "hard_baseline.json").write_text(
        json.dumps(
            dict(
                evaluation=result,
                admitted=admit,
                mixed=mixed,
                sampled_unparseable=missing,
                sampled_capped=capped,
            ),
            indent=2,
        )
        + "\n"
    )
    if not admit:
        return False
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == panel["parent_sha256"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "boundary-02"
    dest.mkdir(exist_ok=False)
    output = dest / "evidence.zip"
    cp = "out/collection-02/"
    with (
        zipfile.ZipFile(parent) as src,
        zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as out,
    ):
        state = json.loads(src.read(cp + "state.json"))
        manifest = json.loads(src.read(cp + "manifest.json"))
        assert (
            state == json.loads(src.read("out/trajectory.json")) and state["step"] == 2
        )
        assert manifest["identities"]["questions"] == panel["training"]
        for name, h in manifest["files"].items():
            assert hashlib.sha256(src.read(cp + name)).hexdigest() == h
        assert (
            hashlib.sha256(src.read("out/responses.jsonl")).hexdigest()
            == manifest["rollout_sha256"]
        )
        assert (
            hashlib.sha256(src.read("out/evaluation.jsonl")).hexdigest()
            == state["eval_digest"]
        )
        out.writestr("commit.txt", commit)
        for name in ("weights.pt", "rng.pt", "optimizer.pt"):
            out.writestr(cp + name, src.read(cp + name))
        out.writestr("out/responses.jsonl", src.read("out/responses.jsonl"))
        out.writestr(
            "out/unfiltered_evaluation.jsonl", src.read("out/evaluation.jsonl")
        )
        out.writestr("out/evaluation.jsonl", payload)
        state.update(
            unfiltered_evaluations=state["evaluations"],
            evaluations=[result],
            panel_admitted=True,
            eval_digest=hashlib.sha256(payload).hexdigest(),
            parent_archive_sha256=panel["parent_sha256"],
        )
        state_data = (json.dumps(state, indent=2, allow_nan=False) + "\n").encode()
        out.writestr(cp + "state.json", state_data)
        out.writestr("out/trajectory.json", state_data)
        manifest["files"]["state.json"] = hashlib.sha256(state_data).hexdigest()
        manifest["identities"].update(
            source=hashlib.sha256((here / "overfit.py").read_bytes()).hexdigest(),
            validation_ids=panel["validation"],
        )
        out.writestr(cp + "manifest.json", json.dumps(manifest, indent=2) + "\n")
    (root / "source.txt").write_text(commit + "\n")
    (dest / "verified.json").write_text(
        json.dumps(
            dict(
                kind="CPU evaluation metadata migration",
                source=commit,
                archive_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                parent_sha256=panel["parent_sha256"],
                step=2,
            )
        )
        + "\n"
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("log", "parent", "root"):
        p.add_argument(name, type=Path)
    print("ADMITTED", reconcile(**vars(p.parse_args())))
