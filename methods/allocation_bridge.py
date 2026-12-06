"""DEV-017 coordinator using trainer-owned generation, scoring and accounting.

No model, optimizer, scorer, evaluator or checkpoint implementation lives here.
The accounting hooks must durably reserve before collection and debit every
sampled token. A raised collection call deliberately leaves its reservation open.
"""
from dataclasses import dataclass
from typing import Any, Protocol

from fixed8 import group_advantages
from methods.rollout_allocation import ARMS, AllocationContext, decide


class Accounting(Protocol):
    def admit_update(self, count: int, cap: int) -> None:
        """Require clean ledger and worst-case count*cap available before probes."""

    def reserve(self, slot: int, phase: str, count: int, cap: int) -> None:
        """Persist an outstanding dispatch; generation has not started."""

    def settle(self, lengths: tuple[int, ...]) -> None:
        """Debit actual lengths including EOS; clear only the completed dispatch."""


@dataclass(frozen=True)
class ObservedBlock:
    prompt: Any
    completions: tuple
    rewards: tuple
    lengths: tuple


@dataclass(frozen=True)
class CollectedUpdate:
    plan: Any
    groups: tuple
    rewards: tuple
    generated_tokens: int


def collect_update(arm, slots, coins, collect, accounting, on_decision, *, cap, history=()):
    """Collect a probe-reusing update without exposing completion objects to decide.

    collect(slot, phase, block_index, count) returns an ObservedBlock. Each call
    has at most four responses, including CoBA's partial final blocks. The
    trainer supplies unchanged policy/scorer, cap and old log probabilities.
    on_decision must persist the plan before the first extension dispatch.
    """
    if (arm not in ARMS or type(slots) is not int or slots < 2 or slots % 2
            or type(cap) is not int or cap < 1):
        raise ValueError("Positive cap and an even number of prompt slots required")
    # Validate all non-probe inputs before touching the sampler or ledger.
    supplied = AllocationContext(((0,) * 4,) * slots, coins, history)
    coins, history = supplied.coins, supplied.history
    accounting.admit_update(8 * slots, cap)
    spent = 0

    def acquire(slot, phase, block, count):
        nonlocal spent
        accounting.reserve(slot, phase, count, cap)
        result = collect(slot, phase, block, count)
        if (not isinstance(result, ObservedBlock) or len(result.lengths) != count
                or any(type(n) is not int or not 1 <= n <= cap for n in result.lengths)):
            raise ValueError("Invalid sampled lengths; retain outstanding reservation")
        accounting.settle(tuple(result.lengths))
        spent += sum(result.lengths)
        if len(result.completions) != count or len(result.rewards) != count or any(
            type(r) is not int or r not in (0, 1) for r in result.rewards
        ):
            raise ValueError("Invalid scored block; generated cost remains charged")
        return ObservedBlock(result.prompt, tuple(result.completions), tuple(result.rewards), tuple(result.lengths))

    probes = [acquire(slot, "probe", 0, 4) for slot in range(slots)]
    context = AllocationContext(tuple(p.rewards for p in probes), coins, history)
    plan = decide(arm, context)
    on_decision(context, plan)
    groups, labels = [], []
    for slot, probe in enumerate(probes):
        retained, rewards = list(probe.completions), list(probe.rewards)
        for block, start in enumerate(range(0, plan.extra_counts[slot], 4)):
            extra = acquire(slot, "extension", block, min(4, plan.extra_counts[slot] - start))
            retained.extend(extra.completions)
            rewards.extend(extra.rewards)
        advantages = group_advantages(rewards, group_size=len(rewards))
        groups.append((probe.prompt, retained, advantages))
        labels.append(tuple(rewards))
    return CollectedUpdate(plan, tuple(groups), tuple(labels), spent)
