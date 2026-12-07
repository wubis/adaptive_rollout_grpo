"""Build a minimal source bundle and remote stage launcher for a named Colab VM."""

import argparse
from pathlib import Path
import zipfile
from training_checkpoint import digest
from research.final_project.train import TRAIN_SHA


FILES = [
    "fixed8.py",
    "smoke_fixed8.py",
    "memory_checkpointing.py",
    "training_checkpoint.py",
    "verifier.py",
    "methods/vigor.py",
    "methods/cost_aware_vigor.py",
    "methods/allocation_bridge.py",
    "methods/rollout_allocation.py",
    "research/final_project/train.py",
    "research/final_project/answer_field.py",
    "research/final_project/scorer.py",
]


def build(data, out, arm, seed, lr, steps, validation, budget):
    if digest(data) != TRAIN_SHA:
        raise ValueError("Training data mismatch")
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(out / "source.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(name)
        z.write(data, "train.jsonl")
    args = [
        "-m",
        "research.final_project.train",
        "train.jsonl",
        "run",
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--lr",
        str(lr),
        "--steps",
        str(steps),
        "--budget",
        str(budget),
        "--validation",
        str(validation),
    ]
    (out / "launch.py").write_text(f"""
from pathlib import Path
import hashlib, zipfile, os, subprocess, sys
bundle = Path("/content/{out.name}.zip")
if hashlib.sha256(bundle.read_bytes()).hexdigest() != {digest(out / "source.zip")!r}:
    raise ValueError("Transfer mismatch")
root = Path("/content/{out.name}")
root.mkdir(exist_ok=True)
with zipfile.ZipFile(bundle) as z:
    z.extractall(root)
with (root/"training.log").open("a") as log:
    p = subprocess.Popen([sys.executable, *{args!r}], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                         env=dict(os.environ, USE_TF="0", PYTHONUNBUFFERED="1"), start_new_session=True)
print("Training PID", p.pid)
""")
    (out / "archive.py").write_text(f"""
from pathlib import Path
import hashlib, zipfile
root = Path("/content/{out.name}")
dest = Path("/content/{out.name}-result.zip")
with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in sorted((root/"run").rglob("*")):
        if p.is_file(): z.write(p,p.relative_to(root))
    z.write(root/"training.log","training.log")
print(hashlib.sha256(dest.read_bytes()).hexdigest())
""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=["fixed8", "vigor", "ca_vigor"])
    p.add_argument("seed", type=int)
    p.add_argument("lr", type=float)
    p.add_argument("steps", type=int)
    p.add_argument("validation", type=int)
    p.add_argument("budget", type=int)
    build(**vars(p.parse_args()))
