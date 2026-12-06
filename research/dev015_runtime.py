"""Common on-policy collection, scoring and checkpointed learner for DEV-015."""
import json
import random
from time import monotonic

import torch
from checkpointed_fixed8 import formatted
from learning_controls import collected, evaluated_batch, init_metrics, save
from memory_checkpointing import enable, update
from methods.probe_reuse import collect_groups
from smoke_fixed8 import make_optimizer
from warmup_fixed8 import Backend


def policy(seed):
    backend = Backend()
    model, tokenizer = backend.load(seed)
    enable(model)
    return backend, model.eval(), tokenizer, make_optimizer(model)


def record(log, row, phase, step, block, answers, grades, input_length, **details):
    for i, (answer, grade) in enumerate(zip(answers, grades, strict=True)):
        log.write(json.dumps(dict(prompt_id=row['prompt_id'], phase=phase, step=step,
            block=block, index=i, completion=answer.text, ids=answer.ids.tolist(),
            input_tokens=input_length, reward=grade.reward, status=grade.status,
            truncated=answer.truncated, **details)) + '\n')


def train(context, rows, arm, seed, step, cap, ledger, log, decision_path):
    backend, model, tokenizer, optimizer = context
    metrics = init_metrics()
    start = monotonic()
    original_spend = ledger['generated_tokens']
    # A fixed stream per slot/stage/block pairs common draws until policies diverge.
    coin = random.Random(f'dev015:{seed}:{step}').randrange(2)
    decision = {}

    def collect(slot, phase, block):
        block_seed = seed * 100000 + step * 16 + slot * 4 + (0 if phase == 'probe' else 1 + block)
        torch.manual_seed(block_seed)
        row = rows[slot]
        prompt, answers, _ = collected(model, tokenizer, row['problem'], 4, cap, ledger,
                                       phase='training', arm=arm, microbatch=4)
        grades = backend.grade(row, answers)
        record(log, row, phase, step, block, answers, grades, prompt.numel(), seed=block_seed)
        return prompt, answers, [g.reward for g in grades]

    def decide(rewards, sizes):
        decision.update(step=step, arm=arm, probe_rewards=rewards, extensions=sizes, coin=coin)
        save(decision_path, decision)

    groups, rewards = collect_groups(arm, coin, collect, decide)
    gen_seconds = monotonic() - start
    metrics['mixed_groups'] = sum(len(set(group)) > 1 for group in rewards)
    update(model, groups, metrics, optimizer, group_size=None)
    spent = ledger['generated_tokens'] - original_spend
    if spent != metrics['optimized_tokens'] or metrics['optimizer_steps'] != 1:
        raise ValueError("Generated training tokens differ from optimized tokens")
    return dict(**decision, prompts=[r['prompt_id'] for r in rows], sizes=[len(r) for r in rewards],
                successes=[sum(r) for r in rewards], cap=cap, generated=spent,
                optimized=metrics['optimized_tokens'], mixed=metrics['mixed_groups'],
                max_logprob_error=metrics['max_logprob_error'], gradient_norm=metrics['gradient_norm'],
                gen_seconds=gen_seconds, update_seconds=metrics['update_seconds'], seconds=monotonic()-start)


def evaluate(context, rows, step, cap, batch_size, ledger, log):
    backend, model, tokenizer, _ = context
    before = ledger['generated_tokens']
    start = monotonic()
    rewards = []
    for block, offset in enumerate(range(0, len(rows), batch_size)):
        batch = rows[offset:offset+batch_size]
        max_prompt = max(len(tokenizer(formatted(row['problem']))['input_ids']) for row in batch)
        safe_batch = batch_size if max_prompt <= 512 else min(batch_size, 4)
        for start_index in range(0, len(batch), safe_batch):
            part = batch[start_index:start_index+safe_batch]
            generated = evaluated_batch(model, tokenizer, part, cap, ledger, 'common')
            for row, (prompt, answer) in zip(part, generated, strict=True):
                grade = backend.grade(row, [answer])
                record(log, row, 'evaluation', step, block, [answer], grade, prompt.numel())
                rewards.append(grade[0].reward)
    return dict(rewards=rewards, generated=ledger['generated_tokens']-before, seconds=monotonic()-start)
