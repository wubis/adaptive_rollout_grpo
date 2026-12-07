"""Registered one-action DEV-017 learning using the unchanged DEV-016 learner."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import monotonic, time
import zipfile

import torch

from learning_controls import identity, save, sha
from memory_checkpointing import enable
from methods.allocation_bridge import ObservedBlock, collect_update
from methods.rollout_allocation import ARMS, random_bits
from research import dev016_control as shared
from research.dev017_data import question_id, validate
from training_checkpoint import save_checkpoint
from warmup_fixed8 import Backend


TASK = "product-tens-v1"


def seed_for(seed, step, slot, phase, block):
    text = f"dev017-generation-v1:{seed}:{step}:{slot}:{phase}:{block}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) % (2**63)


class Accounting:
    """Bind bridge hooks to the existing one-action Ledger, without double debit."""
    def __init__(self, ledger, lengths, evaluation_obligation=0):
        self.ledger, self.lengths = ledger, lengths
        self.remaining = 0
        self.evaluation_obligation = evaluation_obligation

    def admit_update(self, count, cap):
        state = self.ledger.state
        if (cap != 1 or count != 8 * len(self.lengths) or self.remaining
                or state['pending'] is not None
                or state['generated'] + count + self.evaluation_obligation > state['limit']):
            raise RuntimeError("Cannot admit complete update and remaining evaluation")
        self.remaining = count

    def reserve(self, slot, phase, count, cap):
        if not 0 < count <= self.remaining or cap != 1:
            raise ValueError("Invalid one-action allocation dispatch")
        # The behavior forward was already performed for all prompts. Logical
        # input repeats per sampled answer; physical shared input is charged once.
        self.ledger.reserve("training", [count], [0])
        self.ledger.state['pending']['logical'] = count * self.lengths[slot]
        save(self.ledger.path, self.ledger.state)

    def settle(self, lengths):
        if any(n != 1 for n in lengths) or len(lengths) != self.ledger.state['pending']['n']:
            raise ValueError("One-action reservation mismatch")
        self.ledger.finish()
        self.remaining -= len(lengths)


def train(model, tokenizer, optimizer, rows, digits, seed, step, arm, history,
          ledger, log, evaluation_obligation=0):
    start = monotonic()
    before = ledger.state['generated']
    with torch.no_grad():
        model.eval()
        behavior, lengths = shared.batch_logits(model, tokenizer, rows, TASK)
        ledger.state['shared_input'] += sum(lengths)
        save(ledger.path, ledger.state)
        accounting = Accounting(ledger, lengths, evaluation_obligation)
        decision = {}

        def collect(slot, phase, block, count):
            gen_seed = seed_for(seed, step, slot, phase, block)
            ids = shared.draw(behavior[slot:slot + 1], [count],
                              torch.Generator(device=model.device).manual_seed(gen_seed))[0]
            old = behavior[slot, ids]
            rewards = (ids == shared.gold_token(rows[slot], digits, TASK)).long().tolist()
            # Log before settling; an interrupted transport must not refund draws.
            print(json.dumps(dict(role='training', step=step, slot=slot, row=rows[slot],
                  phase=phase, block=block, seed=gen_seed, tokens=ids.tolist(), rewards=rewards)),
                  file=log, flush=True)
            completions = tuple((int(token), saved) for token, saved in zip(ids.tolist(), old))
            return ObservedBlock(tuple(rows[slot]), completions, tuple(rewards), (1,) * count)

        def on_decision(context, plan):
            decision.update(probe_rewards=context.probes, extra_counts=plan.extra_counts,
                            counts=plan.final_counts, coins=context.coins)
            print(json.dumps(dict(role='decision', step=step, arm=arm, **decision)), file=log, flush=True)

        acquired = collect_update(arm, len(rows), random_bits(seed, step, len(rows) // 2),
                                  collect, accounting, on_decision, cap=1, history=history)
        if accounting.remaining or acquired.generated_tokens != 8 * len(rows):
            raise ValueError("Incomplete registered one-action update")
        ids = [torch.tensor([c[0] for c in group], device=model.device) for _, group, _ in acquired.groups]
        old = [torch.stack([c[1] for c in group]) for _, group, _ in acquired.groups]
        rewards = [list(r) for r in acquired.rewards]
        for slot, ((prompt, group, _), tokens) in enumerate(zip(acquired.groups, ids)):
            if prompt != tuple(rows[slot]) or len(group) != len(tokens):
                raise ValueError("Sampler changed slot identity")
            if rewards[slot] != (tokens == shared.gold_token(rows[slot], digits, TASK)).long().tolist():
                raise ValueError("Finalized reward/response mismatch")
    generation_seconds = monotonic() - start
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logps, _ = shared.batch_logits(model, tokenizer, rows, TASK)
    loss, error, clipped = shared.objective(logps, ids, old, rewards)
    loss.backward()
    gradients = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    norm = torch.stack(gradients).norm().item()
    mixed = sum(len(set(r)) > 1 for r in rewards)
    if not math.isfinite(norm) or (mixed and not norm):
        raise RuntimeError("Invalid mixed-group gradient")
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Nonfinite trainable parameter")
    model.eval()
    generated = ledger.state['generated'] - before
    if generated != acquired.generated_tokens:
        raise ValueError("Generated token ledger differs from acquired responses")
    return dict(step=step, **decision, rewards=rewards, generated=generated, optimized=generated,
                mixed=mixed, gradient=norm, loss=loss.item(), max_logprob_error=error,
                clipped=clipped, generation_seconds=generation_seconds,
                update_seconds=monotonic() - start - generation_seconds,
                prompt_ids=[question_id(r) for r in rows])


def check_deadline():
    deadline = float(os.environ.get('DEV017_DEADLINE', '0'))
    if not deadline or time() >= deadline:
        raise TimeoutError("Registered execution deadline ended")


def trajectory(root, spec, data, proof, seed, arm, *, preflight=False):
    root.mkdir(parents=True, exist_ok=False)
    check_deadline()
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    backend = Backend()
    model, tokenizer = backend.load(seed)
    enable(model)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    digits = shared.digit_tokens(tokenizer)
    optimizer = backend.optimizer(model, {'profile': {'learning_rate': spec['same_learner']['optimizer']['lr']}})
    if (optimizer.defaults['betas'] != (.9, .999) or optimizer.defaults['eps'] != 1e-8
            or optimizer.defaults['weight_decay'] or optimizer.defaults['foreach'] is not False):
        raise ValueError("Shared optimizer defaults differ from registration")
    order = list(data['preflight'] if preflight else data['train'])
    random.Random(seed).shuffle(order)
    evaluation = data['preflight'] if preflight else data['evaluation']
    steps = 1 if preflight else spec['updates']
    milestones = [0, 1] if preflight else [n // 64 for n in spec['evaluation_training_token_checkpoints']]
    limit = steps * 64 + len(milestones) * len(evaluation) * 9
    ledger = shared.Ledger(root, limit)
    identities = dict(**proof, seed=seed, arm=arm, preflight=preflight)
    initial = identity(model)
    updates, curve, history = [], [], []
    base = None
    log_path = root / 'draws.jsonl'
    with log_path.open('x') as log:
        for step in range(steps + 1):
            check_deadline()
            if step:
                remaining_evaluations = sum(n >= step for n in milestones) * len(evaluation) * 9
                update = train(model, tokenizer, optimizer, order[(step - 1) * 8:step * 8],
                               digits, seed, step, arm, tuple(history[-3:]), ledger, log,
                               remaining_evaluations)
                updates.append(update)
                history.append(update['rewards'])
            if step in milestones:
                point, initial_logps = shared.evaluate(model, tokenizer, evaluation, digits, seed,
                                                      ledger, log, step, base, TASK)
                if base is None:
                    base = initial_logps
                curve.append(point)
            log.flush()
            state = dict(step=step, next_step=step + 1, cursor=step * 8, ledger=dict(ledger.state),
                         history=history[-3:], updates=updates, curve=curve,
                         draw_prefix_bytes=log_path.stat().st_size, generation_scheme='dev017-generation-v1')
            save_checkpoint(root / f'step-{step:03d}', model, optimizer, state, identities, log_path)
            save(root.parent.parent / 'progress.json', dict(seed=seed, arm=arm, preflight=preflight,
                 step=step, train_tokens=ledger.state['training'], generated=ledger.state['generated']))
    if ledger.state['generated'] != limit or ledger.state['pending'] is not None:
        raise ValueError("Terminal ledger is incomplete")
    result = dict(**identities, initial_adapter=initial, final_adapter=identity(model),
                  status='complete', digit_ids=digits,
                  train_order_ids=[question_id(r) for r in order],
                  evaluation_ids=[question_id(r) for r in evaluation],
                  updates=updates, curve=curve, ledger=dict(ledger.state),
                  seconds=monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated(),
                  runtime=backend.resources(), milestones=milestones)
    save(root / 'result.json', result)
    del optimizer, model, tokenizer, base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def publish(root, archives, name, milestones):
    archives.mkdir(exist_ok=True)
    dest = archives / f'{name}.zip'
    temporary = dest.with_suffix('.partial')
    with zipfile.ZipFile(temporary, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for filename in ('result.json', 'ledger.json', 'draws.jsonl'):
            archive.write(root / filename, filename)
        for step in milestones:
            checkpoint = root / f'step-{step:03d}'
            for filename in checkpoint.iterdir():
                archive.write(filename, f'{checkpoint.name}/{filename.name}')
    temporary.rename(dest)
    save(dest.with_suffix('.receipt.json'), dict(name=dest.name, bytes=dest.stat().st_size, sha256=sha(dest)))


def run(output, registration):
    package = Path.cwd()
    registration = json.loads(registration.read_text())
    for name, digest in registration['files'].items():
        if sha(package / name) != digest:
            raise ValueError('Registered source/data changed: ' + name)
    spec = json.loads(Path('research/dev017_protocol.json').read_text())
    if not spec['execution_authorized'] or spec['status'] != 'execution_registered':
        raise ValueError("Execution registration is not authorized")
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name():
        raise RuntimeError("Registered T4 required")
    data = validate(json.loads(Path(spec['data']['manifest']).read_text()))
    proof = dict(protocol_sha256=sha('research/dev017_protocol.json'),
                 source_digest=registration['source_digest'], data_sha256=sha(spec['data']['manifest']))
    if proof != registration['proof']:
        raise ValueError("Execution proof mismatch")
    output.mkdir(parents=True, exist_ok=False)
    completed = []
    try:
        preflight_root = output / 'preflight' / '317-coba'
        preflight = trajectory(preflight_root, spec, data, proof, 317, 'coba', preflight=True)
        publish(preflight_root, output / 'archives', 'preflight-317-coba', preflight['milestones'])
        if (preflight['peak_bytes'] >= 13.5 * 2**30
                or not preflight['updates'][0]['mixed']
                or preflight['initial_adapter'] == preflight['final_adapter']):
            raise RuntimeError("Preflight memory, reward contrast or parameter-change check failed")
        for index, seed in enumerate(spec['proposed_seeds']):
            ordered = spec['arms'][index:] + spec['arms'][:index]
            for arm in ordered:
                check_deadline()
                root = output / 'runs' / f'{seed}-{arm}'
                result = trajectory(root, spec, data, proof, seed, arm)
                publish(root, output / 'archives', f'{seed}-{arm}', result['milestones'])
                completed.append(dict(seed=seed, arm=arm, seconds=result['seconds']))
                save(output / 'series-progress.json', dict(completed=completed))
                print('DEV017_COMPLETE', seed, arm, result['ledger']['training'], flush=True)
        save(output / 'series.json', dict(status='complete', completed=completed, **proof))
    except BaseException as error:
        save(output / 'worker.failure.json', dict(type=type(error).__name__, message=str(error),
                                                completed=completed))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--registration', type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.registration)
