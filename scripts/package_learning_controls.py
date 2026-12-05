"""Create an explicit source snapshot, including untracked learning modules."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("fixed8.py", "smoke_fixed8.py", "learning_controls.py", "verifier.py", "verifier_v2.py",
           "tests/test_learning_controls.py", "tests/test_fixed8.py", "requirements-colab.txt")


def build(destination, config=None):
    data = {name: (ROOT/name).read_bytes() for name in SOURCES}
    if config:
        data["config.json"] = config.read_bytes()
    manifest = {name: hashlib.sha256(content).hexdigest() for name, content in data.items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive:
        for name, content in data.items():
            archive.writestr(name, content)
        archive.writestr("source-manifest.json", json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--config", type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.destination, a.config), indent=2))
