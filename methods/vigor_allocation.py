"""CPU VIGOR coordinator: half-selection, doubled rounds, retained prefixes.

This implements Algorithm 1's default schedule, not the paper's full trainer or
wall-time experiment. Generation/scoring, a frozen policy, durable accounting,
and optimization belong to the caller. Existing DEV-017 arms stay separate.
"""
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from fixed8 import group_advantages
from methods.allocation_bridge import ObservedBlock


MODES = ("vigor", "rescue_uniform", "random_selection")


@dataclass(frozen=True)
class VigorSchedule:
    initial_draws: int = 2
    rounds: int = 4

    def __post_init__(self):
        if (type(self.initial_draws) is not int or self.initial_draws < 2
                or type(self.rounds) is not int or self.rounds < 1):
            raise ValueError("At least two initial draws and one round required")

    def shape(self, slots):
        divisor = 2 ** (self.rounds - 1)
        if type(slots) is not int or slots < divisor or slots % divisor:
            raise ValueError("Batch must divide exactly across all half-selections")
        return tuple((slots // 2 ** r, self.initial_draws * 2 ** r)
                     for r in range(self.rounds))

    def response_budget(self, slots):
        return sum(active * draws for active, draws in self.shape(slots))


@dataclass(frozen=True)
class Selection:
    active: tuple
    next_active: tuple
    # Exact binary population variances, in active-slot order.
    variances: tuple
    rescued: int | None = None
    displaced: int | None = None

    def as_dict(self):
        return dict(active=self.active, next_active=self.next_active,
                    variances=tuple((v.numerator, v.denominator) for v in self.variances),
                    rescued=self.rescued, displaced=self.displaced)


def _coordinates(mode, seed, step, round_index):
    if mode not in MODES or any(type(n) is not int or n < 0
                               for n in (seed, step, round_index)):
        raise ValueError("Known mode and nonnegative integer coordinates required")


def select_next(rewards, active, *, mode="vigor", seed=0, step=0, round_index=0):
    """Rank only observed merged prefixes; receives no future/answer payloads.

    Stable ties use original batch slot. Rescue is a deliberately small ablation:
    at the first pruning only, if EVERY variance-selected survivor is mixed,
    replace its lowest-ranked survivor with one seeded random discarded uniform
    prefix. Otherwise follow VIGOR. It does not add a survivor or a rollout.
    """
    _coordinates(mode, seed, step, round_index)
    rewards = tuple(tuple(row) for row in rewards)
    active = tuple(active)
    if (len(active) < 2 or len(active) % 2 or len(set(active)) != len(active)
            or any(type(i) is not int or not 0 <= i < len(rewards) for i in active)
            or any(len(row) < 2 or any(type(r) is not int or r not in (0, 1)
                                      for r in row) for row in rewards)
            or len({len(rewards[i]) for i in active}) != 1):
        raise ValueError("Distinct active slots with equal observed prefix sizes required")
    variance = {i: Fraction(sum(rewards[i]) * (len(rewards[i]) - sum(rewards[i])),
                            len(rewards[i]) ** 2) for i in active}
    ranking = sorted(active, key=lambda i: (-variance[i], i))
    keep = len(active) // 2
    rng = Random(f"vigor:{seed}:{step}:{round_index}")
    selected = ranking[:keep]
    rescued = displaced = None
    if mode == "random_selection":
        selected = rng.sample(sorted(active), keep)
    elif (mode == "rescue_uniform" and round_index == 0
          and all(variance[i] > 0 for i in selected)):
        candidates = sorted(i for i in ranking[keep:] if variance[i] == 0)
        if candidates:
            rescued, displaced = rng.choice(candidates), selected[-1]
            selected = selected[:-1] + [rescued]
    return Selection(active, tuple(sorted(selected)),
                     tuple(variance[i] for i in active), rescued, displaced)


def select_next_unequal(rewards, active, *, seed=0, step=0, round_index=0):
    """Modified-policy selection on all observed responses, including 2/3 probes.

    This is a separately specified extension, not a change to select_next's
    equal-prefix contract. Rank exact empirical population variance; ties retain
    the lower original slot. No sample-size correction or unseen reward is used.
    """
    _coordinates("vigor", seed, step, round_index)
    rewards = tuple(tuple(row) for row in rewards)
    active = tuple(active)
    if (len(active) < 2 or len(active) % 2 or len(set(active)) != len(active)
            or any(type(i) is not int or not 0 <= i < len(rewards) for i in active)
            or any(len(row) < 2 or any(type(r) is not int or r not in (0, 1)
                                      for r in row) for row in rewards)):
        raise ValueError("Distinct active slots and observed binary prefixes required")
    variance = {i: Fraction(sum(rewards[i]) * (len(rewards[i]) - sum(rewards[i])),
                            len(rewards[i]) ** 2) for i in active}
    ranking = sorted(active, key=lambda i: (-variance[i], i))
    return Selection(active, tuple(sorted(ranking[:len(active) // 2])),
                     tuple(variance[i] for i in active))


@dataclass(frozen=True)
class RoundPlan:
    index: int
    active: tuple
    draws_per_prompt: int
    observed_rewards: tuple
    previous_selection: Selection | None

    def as_dict(self):
        """JSON-safe log payload; exact variances are numerator/denominator pairs."""
        return dict(index=self.index, active=self.active, draws_per_prompt=self.draws_per_prompt,
                    observed_rewards=self.observed_rewards,
                    previous_selection=self.previous_selection.as_dict() if self.previous_selection else None)


@dataclass(frozen=True)
class ThirdProbePlan:
    """Persist the extra observation and its compensating budget before drawing."""
    active: tuple
    observed_rewards: tuple
    final_expansion_draws: int
    index: int = 0
    draws_per_prompt: int = 1

    def as_dict(self):
        return dict(kind="selective_third_probe", index=self.index, active=self.active,
                    draws_per_prompt=self.draws_per_prompt,
                    observed_rewards=self.observed_rewards,
                    final_expansion_draws=self.final_expansion_draws)


@dataclass(frozen=True)
class VigorUpdate:
    groups: tuple
    rewards: tuple
    generated_tokens: int
    rounds: tuple
    selections: tuple
    third_probe_slots: tuple = ()

    @property
    def final_counts(self):
        return tuple(len(row) for row in self.rewards)


def collect_vigor_update(slots, collect, accounting, on_round, *, cap,
                         mode="vigor", seed=0, step=0, schedule=VigorSchedule()):
    """Use existing Accounting/ObservedBlock hooks, with <=4 draws per dispatch.

    on_round persists the active set and observed prefixes BEFORE generation.
    Phase strings are ``vigor-round-1`` etc.; block indices restart per round.
    The caller must keep the policy/scorer fixed for this entire update and
    return a stable prompt identity for each slot. Serial callbacks are an
    integration reference; multi-token throughput needs round-batched generation.
    """
    _coordinates(mode, seed, step, 0)
    if not isinstance(schedule, VigorSchedule) or type(cap) is not int or cap < 1:
        raise ValueError("A VIGOR schedule and positive response cap required")
    shape = schedule.shape(slots)
    accounting.admit_update(schedule.response_budget(slots), cap)
    sentinel = object()
    prompts = [sentinel] * slots
    answers, labels = [[] for _ in range(slots)], [[] for _ in range(slots)]
    active = tuple(range(slots))
    plans, selections = [], []
    spent = 0
    for round_index, (expected_active, draws) in enumerate(shape):
        if len(active) != expected_active:
            raise AssertionError("Selection changed the registered round size")
        plan = RoundPlan(round_index, active, draws, tuple(map(tuple, labels)),
                         selections[-1] if selections else None)
        on_round(plan)
        plans.append(plan)
        for slot in active:
            for block, start in enumerate(range(0, draws, 4)):
                count = min(4, draws - start)
                phase = f"vigor-round-{round_index + 1}"
                accounting.reserve(slot, phase, count, cap)
                result = collect(slot, phase, block, count)
                if (not isinstance(result, ObservedBlock) or len(result.lengths) != count
                        or any(type(n) is not int or not 1 <= n <= cap for n in result.lengths)):
                    raise ValueError("Invalid sampled lengths; reservation stays open")
                accounting.settle(tuple(result.lengths))
                spent += sum(result.lengths)
                if (len(result.completions) != count or len(result.rewards) != count
                        or any(type(r) is not int or r not in (0, 1) for r in result.rewards)):
                    raise ValueError("Invalid scored block; generated tokens remain charged")
                if prompts[slot] is sentinel:
                    prompts[slot] = result.prompt
                elif result.prompt is not prompts[slot] and result.prompt != prompts[slot]:
                    raise ValueError("Collector changed prompt identity within a slot")
                answers[slot].extend(result.completions)
                labels[slot].extend(result.rewards)
        if round_index + 1 < len(shape):
            selection = select_next(labels, active, mode=mode, seed=seed, step=step,
                                    round_index=round_index)
            selections.append(selection)
            active = selection.next_active
    groups = tuple((prompt, tuple(responses),
                    group_advantages(rewards, group_size=len(rewards)))
                   for prompt, responses, rewards in zip(prompts, answers, labels, strict=True))
    if sum(map(len, labels)) != schedule.response_budget(slots):
        raise AssertionError("Collected response budget changed")
    return VigorUpdate(groups, tuple(map(tuple, labels)), spent, tuple(plans), tuple(selections))


def collect_selective_third_update(slots, collect, accounting, on_round, *, cap,
                                  seed=0, step=0, schedule=VigorSchedule()):
    """Budget-preserving selective-third-probe extension for the eight-slot study.

    Draw two responses at every prompt, then exactly one more for each initially
    uniform prefix. If z prompts receive that extra observation, the last single
    survivor receives 16-z new draws instead of 16. All acquired responses,
    including pruned prefixes, enter the finalized per-prompt groups.

    The callback/accounting contract is identical to collect_vigor_update. Its
    four RoundPlans are accompanied by one ThirdProbePlan (also logged if z=0).
    All modified selections permit unequal prefix sizes and use only observed
    population variance. This collector intentionally accepts only B=8 and the
    default 2/4/8/16 schedule; a larger batch needs its own budget rule.
    """
    _coordinates("vigor", seed, step, 0)
    if (type(slots) is not int or slots != 8
            or not isinstance(schedule, VigorSchedule)
            or schedule.initial_draws != 2 or schedule.rounds != 4
            or type(cap) is not int or cap < 1):
        raise ValueError("Selective third probe requires eight slots, default schedule and positive cap")
    shape = schedule.shape(slots)
    budget = schedule.response_budget(slots)
    accounting.admit_update(budget, cap)
    sentinel = object()
    prompts = [sentinel] * slots
    answers, labels = [[] for _ in range(slots)], [[] for _ in range(slots)]
    active = tuple(range(slots))
    plans, selections = [], []
    third_slots = ()
    spent = 0

    def acquire(slot, phase, block, count):
        nonlocal spent
        # A failed callback leaves the exact dispatch reservation outstanding.
        accounting.reserve(slot, phase, count, cap)
        result = collect(slot, phase, block, count)
        if (not isinstance(result, ObservedBlock) or len(result.lengths) != count
                or any(type(n) is not int or not 1 <= n <= cap for n in result.lengths)):
            raise ValueError("Invalid sampled lengths; reservation stays open")
        accounting.settle(tuple(result.lengths))
        spent += sum(result.lengths)
        if (len(result.completions) != count or len(result.rewards) != count
                or any(type(r) is not int or r not in (0, 1) for r in result.rewards)):
            raise ValueError("Invalid scored block; generated tokens remain charged")
        if prompts[slot] is sentinel:
            prompts[slot] = result.prompt
        elif result.prompt is not prompts[slot] and result.prompt != prompts[slot]:
            raise ValueError("Collector changed prompt identity within a slot")
        answers[slot].extend(result.completions)
        labels[slot].extend(result.rewards)

    for round_index, (expected_active, scheduled_draws) in enumerate(shape):
        if len(active) != expected_active:
            raise AssertionError("Selection changed the registered round size")
        draws = scheduled_draws - len(third_slots) if round_index == 3 else scheduled_draws
        if draws < 1:
            raise AssertionError("Compensated final expansion must remain positive")
        plan = RoundPlan(round_index, active, draws, tuple(map(tuple, labels)),
                         selections[-1] if selections else None)
        on_round(plan)
        plans.append(plan)
        for slot in active:
            for block, start in enumerate(range(0, draws, 4)):
                acquire(slot, f"vigor-round-{round_index + 1}", block, min(4, draws - start))

        if round_index == 0:
            third_slots = tuple(i for i in active if len(set(labels[i])) == 1)
            probe = ThirdProbePlan(third_slots, tuple(map(tuple, labels)), 16 - len(third_slots))
            on_round(probe)
            plans.append(probe)
            for slot in third_slots:
                acquire(slot, "vigor-third-probe", 0, 1)

        if round_index + 1 < len(shape):
            selection = select_next_unequal(labels, active, seed=seed, step=step,
                                            round_index=round_index)
            selections.append(selection)
            active = selection.next_active

    groups = tuple((prompt, tuple(responses),
                    group_advantages(rewards, group_size=len(rewards)))
                   for prompt, responses, rewards in zip(prompts, answers, labels, strict=True))
    if sum(map(len, labels)) != budget:
        raise AssertionError("Selective third probe changed the registered response budget")
    return VigorUpdate(groups, tuple(map(tuple, labels)), spent, tuple(plans),
                       tuple(selections), third_slots)
