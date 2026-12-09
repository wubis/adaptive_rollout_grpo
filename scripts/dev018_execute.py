"""Run one bounded DEV-018 T4 series and preserve immutable archives locally.

The prepared host directory supplies source.zip and registration.json. This
supervisor owns the single named runtime; it never purchases compute or clones
a repository. All transport, usage and verification records remain in that
private output directory.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
from time import monotonic, sleep, time
import zipfile

from research.dev014_compute import usage_field
from scripts.package_dev018 import HOST_FILES


REMOTE = "/content/dev018/artifacts/dev018-live"
ARMS = ("fixed8", "vigor", "selective_third")
SEEDS = (401, 419, 443, 461, 487, 503)
PREFLIGHT = (389, "selective_third")
CLEANUP_SECONDS = 360


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_host_sources(registration, *, root=None):
    """Reconcile the complete frozen analysis/supervision code before allocation."""
    root = Path.cwd() if root is None else Path(root)
    expected = registration.get("host_analysis_files")
    if not isinstance(expected, dict) or not expected or set(expected) != set(HOST_FILES):
        raise ValueError("Missing or incomplete registered host source hashes")
    for name, digest in expected.items():
        path = root / name
        if (path.is_symlink() or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError("Registered host source changed: " + name)


def verify_archive(path, receipt, *, require_checkpoint=True):
    if (path.stat().st_size != receipt["bytes"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]):
        raise ValueError("Archive size or SHA256 differs")
    checkpoints = 0
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError("Archive CRC differs")
        for name in archive.namelist():
            part = PurePosixPath(name)
            if part.is_absolute() or ".." in part.parts:
                raise ValueError("Unsafe archive path")
            if not (name == "manifest.json" or name.endswith("/manifest.json")):
                continue
            manifest = json.loads(archive.read(name))
            if manifest.get("format") != "trainable-checkpoint-v1":
                continue
            checkpoints += 1
            for filename, expected in manifest["files"].items():
                member = str(part.parent / filename)
                if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                    raise ValueError("Checkpoint file SHA256 differs")
    if require_checkpoint and not checkpoints:
        raise ValueError("Trajectory archive has no verified checkpoint")
    return checkpoints


def bootstrap(package_sha256, deadline):
    return f'''import hashlib,json,os,pathlib,shutil,stat,subprocess,sys,time,zipfile
package=pathlib.Path('/content/dev018-source.zip')
if hashlib.sha256(package.read_bytes()).hexdigest() != {package_sha256!r}:
    raise ValueError('Uploaded source package differs')
root=pathlib.Path('/content/dev018')
root.mkdir(exist_ok=False)
with zipfile.ZipFile(package) as archive:
    for member in archive.infolist():
        path=pathlib.PurePosixPath(member.filename)
        if path.is_absolute() or '..' in path.parts or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError('Unsafe source package path')
    archive.extractall(root)
shutil.copyfile('/content/dev018-registration.json',root/'registration.json')
spec=json.loads((root/'research/dev018_protocol.json').read_text())
subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements-colab.txt','peft==0.17.1'],cwd=root,check=True,timeout=min(420,max(1,{deadline!r}-time.time())))
from huggingface_hub import snapshot_download
model=spec['same_learner']
snapshot_download(model['model'],revision=model['revision'],allow_patterns=['*.json','model.safetensors','merges.txt','vocab.json'])
remaining=int({deadline!r}-time.time())
if remaining<120:
    raise TimeoutError('Setup exhausted the registered runtime window')
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',DEV018_DEADLINE=str({deadline!r}))
with (root/'worker.log').open('x') as log:
    job=subprocess.Popen(['timeout','--signal=TERM','--kill-after=30',str(remaining),sys.executable,'-B','-u','-m','research.run_dev018',{REMOTE!r},'--registration',str(root/'registration.json')],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker-process.json').write_text(json.dumps(dict(pid=job.pid,deadline={deadline!r})))
print('DEV018_LAUNCHED '+json.dumps(dict(pid=job.pid,deadline={deadline!r})),flush=True)
'''


INSPECT = f'''import json,pathlib
root=pathlib.Path({REMOTE!r})
read=lambda p:json.loads(p.read_text())
receipts=[]
for directory in ('archives','atomicarchives'):
    for path in sorted((root/directory).glob('*.receipt.json')):
        info=read(path);info['remote_directory']=directory;receipts.append(info)
progress=read(root/'progress.json') if (root/'progress.json').exists() else None
series=read(root/'series.json') if (root/'series.json').exists() else None
errors={{p.name:read(p) for p in root.glob('*.failure.json')}}
proof=pathlib.Path('/content/dev018/worker-process.json')
process=read(proof) if proof.exists() else None
running=False
if process:
    status=pathlib.Path('/proc')/str(process['pid'])/'stat'
    running=status.exists() and status.read_text().split()[2]!='Z'
log=pathlib.Path('/content/dev018/worker.log')
tail='\\n'.join(log.read_text(errors='replace').splitlines()[-30:]) if log.exists() else ''
print('DEV018 '+json.dumps(dict(receipts=receipts,progress=progress,series=series,errors=errors,running=running,log_tail=tail)),flush=True)
'''


PARTIAL = f'''import hashlib,json,os,pathlib,signal,time,zipfile
base=pathlib.Path('/content/dev018')
root=pathlib.Path({REMOTE!r})
base.mkdir(exist_ok=True)
proof=base/'worker-process.json'
termination='no_worker_proof'
if proof.exists():
    pid=json.loads(proof.read_text()).get('pid')
    if type(pid) is int and pid>1 and pid!=os.getpgrp():
        proc=pathlib.Path('/proc')/str(pid)
        if not proc.exists():
            termination='already_exited'
        else:
            try:
                owned=os.getpgid(pid)==pid and b'research.run_dev018' in (proc/'cmdline').read_bytes()
                if owned:
                    os.killpg(pid,signal.SIGTERM)
                    termination='own_group_term'
                    until=time.monotonic()+5
                    while time.monotonic()<until:
                        try: os.killpg(pid,0)
                        except ProcessLookupError: break
                        time.sleep(.1)
                    try:
                        os.killpg(pid,signal.SIGKILL)
                        termination='own_group_kill_after_term'
                    except ProcessLookupError: pass
                else:
                    termination='worker_identity_unverified_no_signal'
            except ProcessLookupError:
                termination='already_exited'
candidates=[p for kind in ('runs','preflight') for p in (root/kind).glob('*') if p.is_dir()]
def activity(path):
    files=[p for p in path.iterdir() if p.is_file()]
    return max([path.stat().st_mtime_ns]+[p.stat().st_mtime_ns for p in files])
active=max(candidates,key=activity) if candidates else None
sources=[]
for name in ('worker.failure.json','progress.json','series-progress.json','series.json'):
    path=root/name
    if path.is_file(): sources.append((path,'series/'+name))
for name in ('worker.log','worker-process.json','registration.json'):
    path=base/name
    if path.is_file(): sources.append((path,name))
checkpoint=None
if active:
    for name in ('ledger.json','draws.jsonl','result.json'):
        path=active/name
        if path.is_file(): sources.append((path,str(active.relative_to(root)/name)))
    complete=[]
    for path in active.glob('step-*'):
        try:
            manifest=json.loads((path/'manifest.json').read_text())
            if manifest.get('format')!='trainable-checkpoint-v1': continue
            if all((path/name).is_file() and hashlib.sha256((path/name).read_bytes()).hexdigest()==digest for name,digest in manifest['files'].items()):
                complete.append(path)
        except (OSError,ValueError,KeyError): pass
    if complete:
        checkpoint=max(complete,key=lambda p:int(p.name.split('-')[-1]))
        for path in checkpoint.iterdir():
            if path.is_file(): sources.append((path,str(path.relative_to(root))))
note=dict(status='incomplete_preservation_only',efficacy_eligible=False,termination=termination,
          trajectory=str(active.relative_to(root)) if active else None,
          latest_complete_checkpoint=checkpoint.name if checkpoint else None,taken_unix=time.time())
destination=base/'partial-state.zip'
temporary=destination.with_suffix('.partial')
with zipfile.ZipFile(temporary,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
    archive.writestr('partial-note.json',json.dumps(note,indent=2))
    for path,name in sources:
        if not path.is_symlink(): archive.write(path,name)
temporary.rename(destination)
receipt=dict(name=destination.name,bytes=destination.stat().st_size,
             sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),**note)
(base/'partial-state.receipt.json').write_text(json.dumps(receipt,indent=2))
print('DEV018_PARTIAL '+json.dumps(receipt),flush=True)
'''


def execute(root, session, cli):
    root = root.resolve()
    if not root.is_relative_to((Path.cwd() / "artifacts").resolve()):
        raise ValueError("Execution records must stay in ignored artifacts/")
    package, registration_file = root / "source.zip", root / "registration.json"
    registration = json.loads(registration_file.read_text())
    package_sha = hashlib.sha256(package.read_bytes()).hexdigest()
    if package_sha != registration["package_sha256"]:
        raise ValueError("Prepared package differs from registration")
    with zipfile.ZipFile(package) as archive:
        spec = json.loads(archive.read("research/dev018_protocol.json"))
    resource = spec["resource_envelope"]
    if (not spec["execution_authorized"] or spec.get("status") != "execution_registered"
            or tuple(spec["arms"]) != ARMS
            or tuple(spec.get("seeds", ())) != SEEDS
            or tuple(spec.get("proposed_seeds", SEEDS)) != SEEDS
            or (spec["preflight"]["seed"], spec["preflight"]["arm"]) != PREFLIGHT
            or resource["gpu"] != "T4" or resource.get("max_active") != 1
            or resource.get("compute_purchase") is not False
            or not 0 < resource["max_hours"] <= 2
            or not 0 < resource["max_units"] <= 3
            or not 0 < resource["max_rate_per_hour"] <= 1.5
            or resource.get("expected_generated_tokens") != 117856
            or not 117856 <= resource.get("max_generated_tokens", 0) <= 120000):
        raise ValueError("Missing or excessive registered DEV-018 series/T4 envelope")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", session):
        raise ValueError("Invalid session name")
    validate_host_sources(registration)
    host = root / "host"
    host.mkdir(exist_ok=False)
    downloads = root / "downloads"
    downloads.mkdir(exist_ok=False)
    counter = 0
    work_deadline = None

    def call(args, *, label, timeout=90, check=True):
        nonlocal counter
        if work_deadline is not None:
            remaining = work_deadline - time()
            if remaining <= 0:
                raise TimeoutError("Registered worker deadline reached")
            timeout = min(timeout, remaining)
        counter += 1
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        (host / f"{counter:04d}-{label}.stdout.txt").write_text(result.stdout)
        (host / f"{counter:04d}-{label}.stderr.txt").write_text(result.stderr)
        if check and result.returncode:
            raise RuntimeError(f"{label} failed; inspect private transport log {counter:04d}")
        return result

    def usage(label):
        report = call([cli, "usage"], label=label, timeout=45).stdout
        value = dict(balance=usage_field(report, "Current balance"),
                     rate=usage_field(report, "Usage rate"),
                     active=int(usage_field(report, "Active assignments")))
        save(host / f"usage-{label}.json", value)
        return value

    def preserve_partial():
        """Bounded best effort; failure must not prevent releasing the owned VM."""
        until = monotonic() + 85
        try:
            source = host / "preserve-partial.py"
            source.write_text(PARTIAL)
            try:
                call([sys.executable, "scripts/colab_control.py", "exec", "--session", session,
                      "--file", str(source), "--receipt", str(host / "partial-execution.json"),
                      "--idle-timeout", "35"], label="partial-snapshot", timeout=40, check=False)
            except subprocess.TimeoutExpired:
                # A lost control transport does not prove the snapshot failed.
                pass
            receipt_path = downloads / "partial-state.receipt.json"
            call([cli, "download", "-s", session, "/content/dev018/partial-state.receipt.json",
                  str(receipt_path)], label="partial-receipt", timeout=min(15, max(1, until - monotonic())))
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("status") != "incomplete_preservation_only" or receipt.get("efficacy_eligible") is not False:
                raise ValueError("Partial snapshot is not marked incomplete")
            temporary = downloads / "partial-state.download"
            call([cli, "download", "-s", session, "/content/dev018/partial-state.zip", str(temporary)],
                 label="partial-download", timeout=min(30, max(1, until - monotonic())))
            checkpoints = verify_archive(temporary, receipt, require_checkpoint=False)
            temporary.replace(downloads / "partial-state.zip")
            save(root / "partial-preservation.json", dict(status="preserved_incomplete", efficacy_eligible=False,
                 archive_sha256=receipt["sha256"], verified_checkpoints=checkpoints,
                 trajectory=receipt.get("trajectory"), termination=receipt.get("termination")))
            print("Preserved incomplete worker state", receipt.get("trajectory"), flush=True)
        except BaseException as error:
            save(root / "partial-preservation.json", dict(status="preservation_failed", efficacy_eligible=False,
                 error_type=type(error).__name__))
            print("Partial snapshot unavailable:", type(error).__name__, flush=True)

    before = usage("before")
    if before["active"] or before["rate"] or before["balance"] < resource["max_units"]:
        raise RuntimeError("An existing assignment or insufficient existing balance prevents reservation")
    started, wall_start = monotonic(), time()
    deadline = wall_start + resource["max_hours"] * 3600 - CLEANUP_SECONDS
    work_deadline = deadline
    attempted, completed, terminal_error = False, False, None
    save(host / "reservation.json", dict(session=session, start_unix=wall_start,
         deadline_unix=deadline, resource=resource, initial=before))
    try:
        attempted = True
        call([sys.executable, "scripts/colab_control.py", "ensure", "--session", session,
              "--gpus", "T4"], label="ensure", timeout=180)
        live = usage("allocated")
        if live["active"] != 1 or not 0 < live["rate"] <= resource["max_rate_per_hour"]:
            raise RuntimeError("Assignment count or rate differs from reservation")
        call([cli, "upload", "-s", session, str(package), "/content/dev018-source.zip"], label="upload-source", timeout=180)
        call([cli, "upload", "-s", session, str(registration_file), "/content/dev018-registration.json"], label="upload-registration", timeout=90)
        source = host / "bootstrap.py"
        source.write_text(bootstrap(package_sha, deadline))
        launch_receipt = host / "launch-receipt.json"
        result = call([sys.executable, "scripts/colab_control.py", "exec", "--session", session,
                       "--file", str(source), "--receipt", str(launch_receipt), "--idle-timeout", "540"],
                      label="launch", timeout=min(600, max(1, deadline - time())), check=False)
        receipt = json.loads(launch_receipt.read_text())
        if result.returncode and receipt["status"] != "unknown":
            raise RuntimeError("Remote setup failed; inspect launch receipt and transport logs")
        inspector = host / "inspect.py"
        inspector.write_text(INSPECT)
        last_usage = monotonic()
        expected_runs = {f"{seed}-{arm}.zip" for seed in spec["seeds"]
                         for arm in spec["arms"]}
        expected_names = expected_runs | {f"preflight-{PREFLIGHT[0]}-{PREFLIGHT[1]}.zip"}
        while time() < deadline:
            if monotonic() - last_usage >= 60:
                state = usage("latest")
                if (state["active"] != 1 or not 0 < state["rate"] <= resource["max_rate_per_hour"]
                        or before["balance"] - state["balance"] >= resource["max_units"] - .10):
                    raise RuntimeError("Runtime account reservation ended")
                last_usage = monotonic()
            path = host / f"inspection-{time():.6f}.json"
            try:
                result = call([sys.executable, "scripts/colab_control.py", "exec", "--session", session,
                               "--file", str(inspector), "--receipt", str(path), "--idle-timeout", "60"],
                              label="inspect", timeout=90)
                status = json.loads(next(line[7:] for line in result.stdout.splitlines() if line.startswith("DEV018 ")))
            except (subprocess.TimeoutExpired, RuntimeError, StopIteration, json.JSONDecodeError) as error:
                print("Inspection transport needs reconciliation:", type(error).__name__, flush=True)
                sleep(min(20, max(0, deadline - time())))
                continue
            save(host / "latest.json", status)
            for info in status["receipts"]:
                name = info["name"]
                if not name.endswith(".zip"):
                    name += ".zip"
                if name not in expected_names or info["remote_directory"] not in ("archives", "atomicarchives"):
                    raise ValueError("Unexpected trajectory archive name")
                dest = downloads / name
                if not dest.exists():
                    temporary = dest.with_suffix(".download")
                    remote = REMOTE + "/" + info["remote_directory"] + "/" + name
                    call([cli, "download", "-s", session, remote, str(temporary)], label="download-" + name, timeout=180)
                    verify_archive(temporary, info)
                    temporary.replace(dest)
                    save(dest.with_suffix(".receipt.json"), info)
                    print("Preserved", name, flush=True)
                else:
                    verify_archive(dest, info)
            print("DEV018 progress", json.dumps(status["progress"], separators=(",", ":")), flush=True)
            if status["errors"]:
                raise RuntimeError("Worker failure recorded; completed archives are preserved")
            if status["series"] is not None:
                save(root / "series.json", status["series"])
                if {path.name for path in downloads.glob("*.zip")} != expected_names:
                    raise RuntimeError("Terminal series has missing trajectory archives")
                completed = status["series"].get("status") == "complete"
                if not completed:
                    raise RuntimeError("Series terminated without complete status")
                for filename in ("series.json", "progress.json"):
                    call([cli, "download", "-s", session, REMOTE + "/" + filename,
                          str(root / ("remote-" + filename))], label="final-" + filename, timeout=45)
                break
            if not status["running"]:
                raise RuntimeError("Worker exited without a terminal series; inspect private log tail")
            sleep(min(20, max(0, deadline - time())))
        if not completed:
            raise TimeoutError("Registered runtime deadline reached")
    except BaseException as error:
        terminal_error = type(error).__name__
        raise
    finally:
        # All live work stops early enough for bounded preservation and release.
        work_deadline = None
        if attempted:
            # Best-effort log capture must never prevent releasing the owned VM.
            try:
                if not completed:
                    preserve_partial()
                call([cli, "download", "-s", session, "/content/dev018/worker.log", str(root / "worker.log")],
                     label="final-worker-log", timeout=45, check=False)
            finally:
                stop_code = None
                try:
                    stop_code = call([cli, "stop", "-s", session], label="stop", timeout=60, check=False).returncode
                except subprocess.TimeoutExpired:
                    print("Stop transport timed out; reconciling account state", flush=True)
                after = usage("after")
                if after["active"] and stop_code != 0:
                    stop_code = call([cli, "stop", "-s", session], label="stop-retry", timeout=60, check=False).returncode
                    after = usage("after-retry")
                save(root / "release.json", dict(session=session, seconds=monotonic() - started,
                     initial=before, final=after, displayed_units_used=round(before["balance"] - after["balance"], 2),
                     stop_returncode=stop_code, completed=completed, error_type=terminal_error))
                if after["active"]:
                    raise RuntimeError("Release requires reconciliation: active assignments remain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--session", default="dev018-t4-20261209")
    parser.add_argument("--cli", default=".venv/bin/colab")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    execute(args.root, args.session, args.cli)
