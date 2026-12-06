"""Reward-only DEV-017 allocation decisions; no generation or learner dependencies.

CoBA's decision kernel follows the author implementation pinned in the design.
Current four-response probes replace its revisitation history: this is an
explicit adaptation, not a reproduction of the complete CoBA training recipe.
"""
from dataclasses import dataclass
import heapq
from math import exp, isfinite, lgamma, log
from random import Random


ARMS = ("fixed8", "uniform", "mixed", "random", "coba")


def _rewards(rows, *, probe=False):
    rows = tuple(tuple(row) for row in rows)
    if not rows or any(len(r) != 4 if probe else len(r) < 2 for r in rows):
        raise ValueError("Expected complete observed reward groups")
    if any(type(r) is not int or r not in (0, 1) for row in rows for r in row):
        raise ValueError("Only observed binary training rewards are allowed")
    return rows


@dataclass(frozen=True)
class AllocationContext:
    probes: tuple
    coins: tuple
    # Completed PREVIOUS updates only; each update contains finalized reward groups.
    # Keep at most three to match the default official capability window.
    history: tuple = ()

    def __post_init__(self):
        probes = _rewards(self.probes, probe=True)
        coins = tuple(self.coins)
        if len(probes) % 2 or len(coins) != len(probes) // 2 or any(
            type(c) is not int or c not in (0, 1) for c in coins
        ):
            raise ValueError("An even number of slots and one bit per pair are required")
        if len(self.history) > 3:
            raise ValueError("Supply only the last three completed training updates")
        object.__setattr__(self, "probes", probes)
        object.__setattr__(self, "coins", coins)
        object.__setattr__(self, "history", tuple(_rewards(step) for step in self.history))


@dataclass(frozen=True)
class AllocationPlan:
    arm: str
    extra_counts: tuple

    @property
    def final_counts(self):
        return tuple(4 + n for n in self.extra_counts)


def random_bits(seed, step, pairs):
    """Local deterministic stream; checkpoint seed/step, not process-global RNG."""
    if any(type(v) is not int or v < 0 for v in (seed, step, pairs)):
        raise ValueError("Nonnegative integer seed coordinates are required")
    rng = Random(f"dev017:{seed}:{step}")
    return tuple(rng.randrange(2) for _ in range(pairs))


def capability_parameters(history):
    """Official default K=7, window=3; equal prompt and then equal step means."""
    if not history:
        return 5.0, 2.0
    history = tuple(_rewards(step) for step in history)
    failure = 1 - sum(sum(sum(r) / len(r) for r in step) / len(step)
                      for step in history[-3:]) / min(3, len(history))
    if failure <= .5:
        failure = 1 / (1 + exp(-10 * (failure - .5)))
    alpha = max(1.0, min(6.0, 1 + 5 * failure))
    return alpha, 7 - alpha


def coba_tau(rates):
    clipped = [min(.99, max(.01, p)) for p in rates]
    center = sum(clipped) / len(clipped)
    variance = sum((p - center) ** 2 for p in clipped) / len(clipped)
    return 3 + 9 * min(1.0, max(0.0, variance / .1667))


def coba_value(p, n, tau, alpha, beta):
    """Official utility, including smoothing and arithmetic for parity."""
    p = min(.99, max(.01, p))
    log_beta = lgamma(alpha) + lgamma(beta) - lgamma(alpha + beta)
    density = exp((alpha - 1) * log(p) + (beta - 1) * log(1 - p) - log_beta)
    return (1 - exp(-n / tau * p * (1 - p))) * density


def coba_allocate(rates, total, *, alpha=5.0, beta=2.0, low=4, high=12):
    """Port of official public allocate(), including exploration/fallback.

    Inputs are frozen observed rate estimates. Unit costs are response counts.
    This intentionally retains the official ordered weighted fallback, whose
    sequential remaining-budget rounding is order dependent.
    """
    rates = tuple(rates)
    k = len(rates)
    if (not k or any(not isinstance(p, (int, float)) or not isfinite(p) or not 0 <= p <= 1
                     for p in rates)
            or any(type(v) is not int for v in (total, low, high))
            or not 2 <= low <= high or not k * low <= total <= k * high
            or not all(isfinite(v) and v > 0 for v in (alpha, beta))):
        raise ValueError("Invalid CoBA rates, feasible count budget or parameters")
    counts = [low] * k
    remaining = total - k * low
    exploration = [i for i, p in enumerate(rates) if .05 <= p <= .99]
    hard = [i for i, p in enumerate(rates) if p < .05]
    easy = [i for i, p in enumerate(rates) if p > .99]
    ratio = .8 if len(exploration) > k / 2 else .6 + (.8 - .6) * (len(exploration) / k * 2)
    exploratory = int(remaining * ratio)
    if exploration and exploratory:
        tau = coba_tau([rates[i] for i in exploration])
        heap = []

        def push(i):
            if counts[i] < high:
                gain = (coba_value(rates[i], counts[i] + 1, tau, alpha, beta)
                        - coba_value(rates[i], counts[i], tau, alpha, beta))
                heapq.heappush(heap, (-gain, i))

        for i in exploration:
            push(i)
        while exploratory and heap:
            _, i = heapq.heappop(heap)
            counts[i] += 1
            remaining -= 1
            exploratory -= 1
            push(i)
    for indices in (hard, exploration, easy):
        if not remaining:
            break
        weights = [(i, 1 - min(1 - 1e-6, max(1e-6, rates[i])))
                   for i in indices if counts[i] < high]
        weight_sum = sum(w for _, w in weights)
        for i, weight in weights:
            count = min(int(remaining * weight / weight_sum), high - counts[i])
            counts[i] += count
            remaining -= count
        available = [i for i, _ in weights if counts[i] < high]
        if remaining and available:
            base, remainder = divmod(remaining, len(available))
            for j, i in enumerate(available):
                count = min(base + (j < remainder), high - counts[i])
                counts[i] += count
                remaining -= count
    # The upstream one-pass fallback can underfill at some arbitrary budgets.
    # Do not silently change that mechanism or label an underfilled run matched.
    if remaining:
        raise ValueError("Official CoBA fallback underfilled this budget")
    return tuple(counts)


def decide(arm, context):
    """Freeze extra counts before any future completion is visible."""
    if arm not in ARMS or not isinstance(context, AllocationContext):
        raise ValueError("Unknown allocator or invalid context")
    if arm == "coba":
        rates = tuple(sum(row) / 4 for row in context.probes)
        alpha, beta = capability_parameters(context.history)
        counts = coba_allocate(rates, 8 * len(rates), alpha=alpha, beta=beta)
        extra = tuple(n - 4 for n in counts)
    else:
        extra = []
        for pair, coin in zip(range(0, len(context.probes), 2), context.coins, strict=True):
            uniform = [len(set(r)) == 1 for r in context.probes[pair:pair + 2]]
            if arm == "fixed8" or uniform[0] == uniform[1]:
                extra.extend((4, 4))
            else:
                recipient = coin if arm == "random" else uniform.index(arm == "uniform")
                extra.extend((8, 0) if recipient == 0 else (0, 8))
        extra = tuple(extra)
    if sum(extra) != 4 * len(context.probes) or any(not 0 <= n <= 8 for n in extra):
        raise AssertionError("Allocator violated the registered count contract")
    return AllocationPlan(arm, extra)
