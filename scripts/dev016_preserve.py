"""Run inside Colab to publish immutable DEV-016 result archives and status."""

import hashlib
import json
from pathlib import Path
import zipfile

root = Path("/content/dev016/artifacts/dev016")
store = root / "archives"
store.mkdir(exist_ok=True)
candidates = [
    (root / stage, stage)
    for stage in ("algebra", "reference")
    if (root / stage / "summary.json").exists()
]
for result in sorted(
    [
        *(root / "control").glob("*/result.json"),
        *(root / "control").glob("*/qualification.json"),
    ]
):
    candidates.append((result.parent, result.parent.name))
receipts = []
for directory, name in candidates:
    receipt = store / (name + ".json")
    if not receipt.exists():
        dest = store / (name + ".zip")
        temp = store / (name + ".pending")
        with zipfile.ZipFile(
            temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1
        ) as archive:
            for file in sorted(directory.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(directory))
        temp.replace(dest)
        temp = receipt.with_suffix(".tmp")
        with dest.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        temp.write_text(
            json.dumps(dict(name=name, bytes=dest.stat().st_size, sha256=checksum))
        )
        temp.replace(receipt)
    receipts.append(json.loads(receipt.read_text()))
decision = root / "control/decision.json"
selection = root / "control/selection.json"
logs = {p.stem: p.read_text()[-1600:] for p in root.glob("*.log")}
print(
    "DEV016 "
    + json.dumps(
        dict(
            receipts=receipts,
            logs=logs,
            decision=json.loads(decision.read_text()) if decision.exists() else None,
            selection=json.loads(selection.read_text()) if selection.exists() else None,
        )
    ),
    flush=True,
)
