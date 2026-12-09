"""Freeze an explicit source/data allowlist without staging or publishing Git."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


FILES = (
    'fixed8.py', 'smoke_fixed8.py', 'verifier.py', 'verifier_v2.py',
    'learning_controls.py', 'warmup_fixed8.py', 'memory_checkpointing.py', 'training_checkpoint.py',
    'requirements-colab.txt', 'requirements-warmup.txt', 'requirements-study.txt',
    'methods/rollout_allocation.py', 'methods/allocation_bridge.py',
    'methods/vigor_allocation.py',
    'research/dev016_control.py', 'research/dev016_task.py', 'research/dev016_products.py',
    'research/dev016_protocol.json', 'research/dev016_product_protocol.json',
    'research/dev017_data.py', 'research/run_dev017.py',
    'research/dev018_data.py', 'research/dev018_manifest.json',
    'research/dev018_protocol.json', 'research/run_dev018.py',
)

HOST_FILES = (
    'scripts/package_dev018.py', 'scripts/dev018_execute.py',
    'scripts/colab_control.py', 'research/dev014_compute.py',
    'research/dev018_analysis.py', 'tests/test_dev018_supervisor.py',
    'tests/test_dev018_runtime.py', 'tests/test_dev018_analysis.py',
    'tests/test_dev018_data.py', 'tests/test_vigor_allocation.py',
    'research/dev018_progressive_allocation.md',
)


def prepare(output):
    root = Path.cwd().resolve()
    output = output.resolve()
    if not output.is_relative_to(root / 'artifacts'):
        raise ValueError('Source package must stay in ignored artifacts/')
    # Read the explicit allowlist directly: untracked new modules are mandatory
    # package inputs, while raw artifacts and unrelated working changes stay out.
    if len(FILES) != len(set(FILES)):
        raise ValueError('Duplicate source allowlist entry')
    for name in FILES + HOST_FILES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Required regular source file missing: ' + name)
    payloads = {name: (root / name).read_bytes() for name in FILES}
    spec = json.loads(payloads['research/dev018_protocol.json'])
    if not spec['execution_authorized'] or spec['status'] != 'execution_registered':
        raise ValueError('Execution must be registered before packaging')
    files = {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()}
    host_files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in HOST_FILES}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(output / 'source.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.writestr(name, payloads[name])
    proof = dict(protocol_sha256=files['research/dev018_protocol.json'], source_digest=digest,
                 data_sha256=files['research/dev018_manifest.json'])
    registration = dict(version='dev018-registration-v1', files=files, proof=proof,
        source_digest=digest,
        package_sha256=hashlib.sha256((output / 'source.zip').read_bytes()).hexdigest(),
        git_basis=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        dev016_source='cd9161c8773957f074bc763eea4afdf277eb930b',
        prepared_at=datetime.now(timezone.utc).isoformat(),
        host_analysis_files=host_files)
    for name, value in (('registration.json', registration), ('proof.json', proof)):
        (output / name).write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), files=list(FILES), **proof), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args().output)
