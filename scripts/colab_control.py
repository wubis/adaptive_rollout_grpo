"""Bounded GPU allocation and checked execution using google-colab-cli 0.8.0.

T4 is the default because the paid-GPU allocation path can fail independently.
Execution receipts distinguish remote Python errors from a successful transport.
No study settings or model-generation code are changed by this controller.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import uuid

GPUS = ('T4', 'L4', 'G4', 'A100', 'H100')


class RemoteExecutionError(RuntimeError):
    pass


def load_code(path, cell_number=None):
    raw = path.read_bytes()
    if path.suffix == '.ipynb':
        cells = [cell for cell in json.loads(raw)['cells'] if cell['cell_type'] == 'code']
        if cell_number is None or not 1 <= cell_number <= len(cells):
            raise ValueError('Select one code cell with --cell (numbered from 1); running all cells is disabled')
        source = cells[cell_number-1]['source']
        return source if isinstance(source, str) else ''.join(source)
    if cell_number is not None:
        raise ValueError('--cell is only valid for a notebook')
    return raw.decode()


def hardware(assignment):
    return getattr(assignment.accelerator, 'value', assignment.accelerator)


def register(assignment, name, store, session_factory, previous=None, kernel_id=None):
    info = assignment.runtime_proxy_info
    if previous is None:
        session = session_factory(name=name, endpoint=assignment.endpoint,
            token=info.token, url=info.url, token_expires_at=info.expires_at(),
            accelerator=hardware(assignment), variant='GPU',
            machine_shape=getattr(assignment.machine_shape, 'name', 'STANDARD'))
    else:
        session = deepcopy(previous)
        session.token, session.url = info.token, info.url
        session.token_expires_at = info.expires_at()
    if kernel_id is not None:
        session.kernel_id = kernel_id
    store.add(session)
    return session


def ensure_runtime(name, candidates, client, store, session_factory, allocate):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', name):
        raise ValueError('Invalid session name')
    if not candidates or len(set(candidates)) != len(candidates) or any(g not in GPUS for g in candidates):
        raise ValueError('Choose distinct supported GPU names')
    before = {a.endpoint:a for a in client.list_assignments()}
    previous = store.get(name)
    if previous is not None:
        current = before.get(previous.endpoint)
        if current is None or hardware(current) not in candidates:
            raise ValueError('Existing session is stale or uses a different GPU; preserve it and choose explicitly')
        return register(current, name, store, session_factory, previous)
    if before:
        raise ValueError('An existing runtime must be selected explicitly; refusing a second allocation')
    failures = []
    for gpu in candidates:
        try:
            response = allocate(gpu)
        except Exception as error:
            # An uncertain allocation can still have succeeded. Reconcile before
            # trying another GPU, without printing request URLs or credentials.
            failures.append(gpu + ':' + type(error).__name__)
            response = None
        after = {a.endpoint:a for a in client.list_assignments()}
        created = [a for key,a in after.items() if key not in before]
        if len(created) > 1:
            raise RuntimeError('Multiple new assignments; inspect them before proceeding')
        if created:
            selected = created[0]
            if hardware(selected) != gpu:
                raise RuntimeError('Allocated hardware differs from the requested GPU')
            if response is not None and response.endpoint != selected.endpoint:
                raise RuntimeError('Allocation response and live assignment disagree')
            return register(selected, name, store, session_factory)
        if response is not None:
            raise RuntimeError('Allocation was acknowledged but is not live; reconcile before retrying')
    raise RuntimeError('No GPU allocated (' + ', '.join(failures) + ')')


def attach_runtime(name, endpoint, client, store, session_factory, fetch_kernels, kernel_id=None):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', name):
        raise ValueError('Invalid session name')
    matches = [a for a in client.list_assignments() if a.endpoint == endpoint]
    if len(matches) != 1 or hardware(matches[0]) not in GPUS:
        raise ValueError('Select one live GPU endpoint from the authenticated account')
    previous = store.get(name)
    if previous is not None and previous.endpoint != endpoint:
        raise ValueError('Session name already identifies another runtime')
    current = matches[0]
    kernels = fetch_kernels(current)
    selected = [k for k in kernels if kernel_id is None or k['id'] == kernel_id]
    if len(selected) > 1 or (kernel_id is not None and not selected):
        raise ValueError('Select an existing kernel explicitly with --kernel-id')
    if selected and selected[0].get('execution_state') != 'idle':
        raise ValueError('The selected kernel is busy; it will not be restarted or interrupted')
    return register(current, name, store, session_factory, previous,
                    kernel_id=selected[0]['id'] if selected else None)


def execute_checked(runtime, code, output_hook, *, idle_timeout=0):
    outputs = runtime.execute_code(code, output_hook=output_hook, timeout=idle_timeout)
    errors = [item.get('ename', 'Error') for item in outputs if item.get('output_type') == 'error']
    if errors:
        raise RemoteExecutionError('Remote Python failed: ' + ', '.join(errors))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ensure = sub.add_parser('ensure')
    ensure.add_argument('--session', required=True)
    ensure.add_argument('--gpus', nargs='+', default=['T4'], choices=GPUS)
    ensure.add_argument('--request-timeout', type=float, default=90)
    attach = sub.add_parser('attach')
    attach.add_argument('--session', required=True)
    attach.add_argument('--endpoint', required=True)
    attach.add_argument('--kernel-id')
    execute = sub.add_parser('exec')
    execute.add_argument('--session', required=True)
    execute.add_argument('--file', type=Path, required=True)
    execute.add_argument('--cell', type=int, help='One code cell in a notebook, numbered from 1')
    execute.add_argument('--receipt', type=Path, required=True)
    execute.add_argument('--idle-timeout', type=float, default=0)
    args = parser.parse_args()

    if args.command == 'ensure':
        if not 1 <= args.request_timeout <= 120:
            parser.error('Allocation request timeout must be between 1 and 120 seconds')
        os.environ['COLAB_CLI_REQUEST_TIMEOUT'] = str(args.request_timeout)
        os.environ['COLAB_CLI_ASSIGN_RETRIES'] = '0'

    from colab_cli.common import state
    from colab_cli.state import SessionState
    if args.command == 'attach':
        import requests
        from urllib.parse import urljoin
        def fetch_kernels(current):
            info = current.runtime_proxy_info
            response = requests.get(urljoin(info.url.rstrip('/')+'/', 'api/kernels'),
                headers={'X-Colab-Client-Agent':'colab-cli',
                         'X-Colab-Runtime-Proxy-Token':info.token}, timeout=30)
            response.raise_for_status()
            return response.json()
        session = attach_runtime(args.session, args.endpoint, state.client,
            state.store, SessionState, fetch_kernels, args.kernel_id)
        print(json.dumps(dict(session=session.name, gpu=session.accelerator,
                              endpoint=session.endpoint, kernel_id=session.kernel_id)))
        return
    if args.command == 'ensure':
        from colab_cli.client import Accelerator, Variant
        session = ensure_runtime(args.session, args.gpus, state.client, state.store,
            SessionState, lambda gpu:state.client.assign(uuid.uuid4(),
                variant=Variant.GPU, accelerator=Accelerator(gpu)))
        print(json.dumps(dict(session=session.name, gpu=session.accelerator,
                              endpoint=session.endpoint)))
        return

    source = ("import os\nos.environ['COLAB_CONTROL_NO_BROWSER_DOWNLOAD']='1'\n"
              + load_code(args.file, args.cell)).encode()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(session=args.session, source_sha256=hashlib.sha256(source).hexdigest(),
                   input_sha256=hashlib.sha256(args.file.read_bytes()).hexdigest(),
                   cell_number=args.cell, status='starting', elapsed_seconds=0)
    with args.receipt.open('x') as file:
        json.dump(receipt, file)
    session = state.get_session(args.session)
    from colab_cli.runtime import ColabRuntime
    def save_kernel(kernel_id):
        session.kernel_id = kernel_id
        state.store.add(session)
    def save_connection(session_id):
        session.session_id = session_id
        state.store.add(session)
    def display(item):
        if item.get('output_type') == 'stream':
            stream = sys.stderr if item.get('name') == 'stderr' else sys.stdout
            stream.write(item.get('text', '')); stream.flush()
        elif item.get('output_type') == 'error':
            print(item.get('ename', 'Error') + ': ' + item.get('evalue', ''), file=sys.stderr)
    runtime = ColabRuntime(session.url, session.token, kernel_id=session.kernel_id,
        session_id=session.session_id, on_kernel_started=save_kernel,
        on_session_started=save_connection)
    started = perf_counter()
    try:
        execute_checked(runtime, source.decode(), display, idle_timeout=args.idle_timeout)
        receipt['status'] = 'passed'
    except BaseException as error:
        # A lost transport does not prove that remote computation stopped.
        receipt.update(status='failed' if isinstance(error, RemoteExecutionError) else 'unknown',
                       error_type=type(error).__name__)
        raise
    finally:
        receipt['elapsed_seconds'] = perf_counter() - started
        temporary = args.receipt.with_name(args.receipt.name + '.tmp')
        temporary.write_text(json.dumps(receipt, indent=2) + '\n')
        temporary.replace(args.receipt)
        runtime.stop()


if __name__ == '__main__':
    main()
