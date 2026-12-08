"""Published VIGOR schedule, Jiang et al., Algorithm 1 (COLM 2026)."""

import random
from statistics import pvariance

from fixed8 import group_advantages


def collect_update(arm, slots, cap, accounting, collect, record, *, selection_seed=None, paired_blocks=False):
    """collect(slot, round_index, offset, count) returns an ObservedBlock.

    The caller owns a durable ledger and saves raw responses. The update uses
    every response from every round, including prompts eliminated in round one.
    """
    from methods.cost_aware_vigor import estimated_lengths

    if arm not in ("fixed8", "vigor", "ca_vigor", "random_progressive"):
        raise ValueError("Unknown allocator")
    if (
        type(slots) is not int
        or slots < 8
        or slots % 8
        or type(cap) is not int
        or cap < 1
    ):
        raise ValueError("Need whole eighths of a batch and a positive response cap")
    if arm == "random_progressive" and selection_seed is None:
        raise ValueError("Random progressive allocation requires a selection seed")
    rng = random.Random(selection_seed) if selection_seed is not None else None
    block_width = 2 if paired_blocks else 4
    accounting.admit_update(8 * slots, cap)
    prompts = [None] * slots
    completions = [[] for _ in range(slots)]
    rewards = [[] for _ in range(slots)]
    lengths = [[] for _ in range(slots)]
    active = list(range(slots))
    schedule = (8,) if arm == "fixed8" else (2, 4, 8, 16)
    for t, count in enumerate(schedule):
        for slot in active:
            for offset in range(0, count, block_width):
                size = min(block_width, count - offset)
                accounting.reserve(slot, str(t), size, cap)
                block = collect(slot, t, offset, size)
                if len(block.lengths) != size or any(
                    type(n) is not int or not 1 <= n <= cap for n in block.lengths
                ):
                    raise ValueError("Invalid generation lengths")
                accounting.settle(block.lengths)
                if (
                    len(block.rewards) != size
                    or len(block.completions) != size
                    or any(r not in (0, 1) for r in block.rewards)
                ):
                    raise ValueError("Malformed scored block")
                prompts[slot] = block.prompt
                completions[slot].extend(block.completions)
                rewards[slot].extend(block.rewards)
                lengths[slot].extend(block.lengths)
        if t + 1 < len(schedule):
            variance = {i: pvariance(rewards[i]) for i in active}
            costs = estimated_lengths(lengths)
            score = {
                i: variance[i] / (costs[i] if arm == "ca_vigor" else 1) for i in active
            }
            order = active.copy()
            if rng is not None:
                rng.shuffle(order)
            if arm != "random_progressive":
                order.sort(key=lambda i: -score[i])
            kept = order[:len(active) // 2]
            record(
                dict(
                    round=t,
                    active=active,
                    retained=kept,
                    variance=variance,
                    costs=costs,
                    score=score,
                )
            )
            active = sorted(kept)
    return [
        (p, c, group_advantages(r, group_size=len(r)))
        for p, c, r in zip(prompts, completions, rewards, strict=True)
    ]
