"""Recover a completed archive when the foreground receipt stream disconnected."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def recover(attempt, previous):
    dest = attempt.parent
    boundary = int(dest.name.split("-")[-1])
    payload = attempt / "evidence.zip"
    source = (dest.parent / "source.txt").read_text().strip()
    with zipfile.ZipFile(payload) as z, zipfile.ZipFile(previous) as parent:
        assert z.testzip() is None and z.read("commit.txt").decode().strip() == source
        state = json.loads(z.read("out/trajectory.json"))
        old = json.loads(parent.read("out/trajectory.json"))
        assert (
            state["step"] == boundary
            and state["records"][: len(old["records"])] == old["records"]
        )
        assert state["evaluations"][: len(old["evaluations"])] == old["evaluations"]
        prefix = f"out/collection-{boundary:02}/"
        manifest = json.loads(z.read(prefix + "manifest.json"))
        assert json.loads(z.read(prefix + "state.json")) == state
        assert (
            manifest["identities"]
            == json.loads(
                parent.read(f"out/collection-{old['step']:02}/manifest.json")
            )["identities"]
        )
        for name, checksum in manifest["files"].items():
            assert hashlib.sha256(z.read(prefix + name)).hexdigest() == checksum
        for name, checksum in [
            ("out/responses.jsonl", manifest["rollout_sha256"]),
            ("out/evaluation.jsonl", state["eval_digest"]),
        ]:
            data = z.read(name)
            assert (
                data.startswith(parent.read(name))
                and hashlib.sha256(data).hexdigest() == checksum
            )
    sha = hashlib.sha256(payload.read_bytes()).hexdigest()
    assert not (dest / "verified.json").exists()
    payload.rename(dest / "evidence.zip")
    (dest / "verified.json").write_text(
        json.dumps(
            dict(
                step=boundary,
                source=source,
                archive_sha256=sha,
                recovery="Local ZIP CRCs, all manifest hashes, trajectory, registered identity and exact parent prefixes verified. Remote digest receipt unavailable.",
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attempt", type=Path)
    p.add_argument("previous", type=Path)
    recover(**vars(p.parse_args()))
