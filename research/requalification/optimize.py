"""Optimize a fresh, immutable rollout collection with equal prompt weighting."""

import math
import random

import torch

from smoke_fixed8 import LOGPROB_TOLERANCE, completion_logps, update_policy


def optimize_collection(
    model,
    optimizer,
    groups,
    *,
    prompts_per_minibatch,
    epochs,
    seed,
    response_logps=None,
):
    if (
        epochs < 1
        or prompts_per_minibatch < 1
        or not groups
        or len(groups) % prompts_per_minibatch
    ):
        raise ValueError("Expected whole, equal-sized prompt minibatches")
    if response_logps is None:

        def response_logps(policy, prompt, draw):
            return completion_logps(policy, prompt, draw.ids)

    generated = 0
    parity = 0.0
    with torch.no_grad():
        for prompt, draws, advantages in groups:
            if len(draws) != len(advantages) or len(draws) < 2:
                raise ValueError("Invalid group")
            for draw in draws:
                current = response_logps(model, prompt, draw)
                old = draw.old_logps
                if (
                    old is None
                    or old.requires_grad
                    or old.shape != current.shape
                    or old.numel() != draw.ids.numel()
                ):
                    raise ValueError(
                        "Expected frozen per-action behavior log probabilities"
                    )
                error = (current - old).abs().max().item()
                if not math.isfinite(error) or error > LOGPROB_TOLERANCE:
                    raise ValueError(
                        "Behavior-policy parity failed before optimization"
                    )
                parity = max(parity, error)
                generated += old.numel()

    rng = random.Random(seed)
    records = []
    for epoch in range(epochs):
        order = list(range(len(groups)))
        rng.shuffle(order)
        for start in range(0, len(order), prompts_per_minibatch):
            indices = order[start : start + prompts_per_minibatch]
            minibatch = [groups[i] for i in indices]
            metrics = dict(
                max_logprob_error=0.0,
                loss=0.0,
                loss_tokens=0,
                clipped_tokens=0,
                mixed_groups=sum(any(a) for _, _, a in minibatch),
            )
            update_policy(
                model,
                minibatch,
                metrics,
                optimizer=optimizer,
                require_mixed=False,
                group_size=None,
                response_logps=response_logps,
                behavior_checked=True,
            )
            metrics["max_abs_log_ratio"] = metrics.pop("max_logprob_error")
            records.append(dict(epoch=epoch, prompt_indices=indices, **metrics))
    exposure = sum(m["optimized_tokens"] for m in records)
    if exposure != epochs * generated:
        raise RuntimeError("Optimization exposure mismatch")
    return dict(
        generated=generated,
        optimized=exposure,
        initial_max_error=parity,
        updates=records,
    )
