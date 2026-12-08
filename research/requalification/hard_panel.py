"""Select hard validation questions without inspecting answers or model outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from research.final_project.train import split


def choose(data, checkpoint, old):
    with zipfile.ZipFile(checkpoint) as z:
        manifest = json.loads(z.read("out/collection-02/manifest.json"))
    ids = manifest["identities"]
    excluded = set(old["excluded"] + old["validation"] + ids["questions"])
    counts = {
        " ".join(r["question"].split()): r["answer"].count("<<")
        for r in map(json.loads, data.read_text().splitlines())
    }
    eligible = [k for k, q, _ in split(data)[0] if k not in excluded and counts[q] >= 6]
    eligible.sort(
        key=lambda k: hashlib.sha256(("hard-panel-967/" + k).encode()).digest()
    )
    assert len(eligible) >= 64
    return dict(
        validation=eligible[:64],
        training=ids["questions"],
        parent_commit="27f472fd9cff08d6a61a1e6efb80bfadf457295f",
        parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        eligible=len(eligible),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    root = Path(__file__).parent
    panel = choose(
        args.data,
        args.checkpoint,
        json.loads((root / "validation_split.json").read_text()),
    )
    (root / "hard_panel.json").write_text(json.dumps(panel, indent=2) + "\n")
