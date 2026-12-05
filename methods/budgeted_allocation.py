"""Finite-budget renewal model and full-eight development replay controls."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import ceil


ARMS = ("full8_filter", "sara_step2", "budget_lookahead", "lookahead_global_cost")
GROUP = 8
PAIR = 2
BIN = 64
TOLERANCE = 1e-12


def outcome(n, s):
    return "all_fail" if s == 0 else "all_correct" if s == n else "mixed"


def pair_probabilities(n, s):
    """Beta-binomial probabilities of 0/1/2 successes with Beta(1,1)."""
    if type(n) is not int or type(s) is not int or n < 0 or not 0 <= s <= n:
        raise ValueError("Invalid observed counts")
    a, b = s + 1, n - s + 1
    denominator = (a + b) * (a + b + 1)
    return (b * (b + 1) / denominator, 2 * a * b / denominator,
            a * (a + 1) / denominator)


@dataclass(frozen=True)
class CostModel:
    cells: dict
    global_mean: Fraction
    fitting_ids: tuple

    def bins(self, n, s, global_cost=False):
        mean = self.global_mean if global_cost else self.cells[(n, s)]["mean"]
        return max(1, ceil(mean / BIN))

    def record(self):
        return dict(fitting_ids=list(self.fitting_ids), global_mean=float(self.global_mean),
                    cells={f"{n}:{s}": dict(mean=float(v["mean"]), pool=v["pool"],
                                             questions=v["questions"], observations=v["observations"])
                           for (n, s), v in self.cells.items()})


def fit_costs(cache, minimum=6):
    """Only the explicitly supplied fitting questions may be inspected."""
    if type(minimum) is not int or minimum < 1:
        raise ValueError("Support must count distinct questions")
    pools = defaultdict(list)
    global_values = []
    for pid in sorted(cache):
        rows = cache[pid][:GROUP]
        if len(rows) != GROUP or any(type(t) is not int or not 1 <= t <= 384
                                     or type(r) is not int or r not in (0, 1) for t, r in rows):
            raise ValueError("Eight fitting answers are required")
        pair_costs = []
        for n in (0, 2, 4, 6):
            s = sum(reward for _, reward in rows[:n])
            cost = sum(tokens for tokens, _ in rows[n:n + PAIR])
            pair_costs.append(cost)
            if n == 0:
                pools["fresh"].append((pid, cost))
            else:
                for key in ((n, s), (n, outcome(n, s)), n, "continuations"):
                    pools[key].append((pid, cost))
        global_values.append(Fraction(sum(pair_costs), 4))

    def estimate(keys):
        for key in keys:
            values = pools[key]
            questions = len({pid for pid, _ in values})
            if questions >= minimum:
                return dict(mean=Fraction(sum(cost for _, cost in values), len(values)),
                            pool=str(key), questions=questions, observations=len(values))
        raise ValueError("Insufficient distinct fitting-question support")

    cells = {(0, 0): estimate(["fresh"])}
    for n in (2, 4, 6):
        for s in range(n + 1):
            cells[n, s] = estimate([(n, s), (n, outcome(n, s)), n, "continuations"])
    return CostModel(cells, sum(global_values, Fraction()) / len(global_values), tuple(sorted(cache)))


def sara_action(n, s, fresh):
    if n == 0:
        return "fresh" if fresh else "stop"
    if not 0 <= s <= n or n not in (2, 4, 6):
        raise ValueError("Invalid active group")
    if 0 < s < n or Fraction(GROUP - n, GROUP + 1) >= Fraction(9, 20):
        return "continue"
    return "fresh" if fresh else "stop"


class Lookahead:
    """Probability-first, modeled-cost-second planning in a restricted model.

    The planner sees counts and remaining resources, never a response cache.
    Values contain attainment probability and expected remaining cost in bins.
    """

    def __init__(self, costs, *, global_cost=False, cap=384):
        self.costs = costs
        self.global_cost = global_cost
        self.reserve_bins = ceil(PAIR * cap / BIN)
        if any(costs.bins(n, s, global_cost) > self.reserve_bins for n, s in costs.cells):
            raise ValueError("Modeled cost exceeds its action reservation")
        self.value = lru_cache(maxsize=None)(self._value)

    def options(self, b, k, g, n=0, s=0):
        if g <= 0 or g > k + bool(n) or b < self.reserve_bins:
            return {}
        options = {}
        if k and (n == 0 or s in (0, n)):
            cost = self.costs.bins(0, 0, self.global_cost)
            children = [self.value(b - cost, k - 1, g, PAIR, successes) for successes in range(3)]
            options["fresh"] = (sum(v[0] for v in children) / 3,
                                cost + sum(v[1] for v in children) / 3)
        if n:
            cost = self.costs.bins(n, s, self.global_cost)
            children = [self.value(b - cost, k, g, n + PAIR, s + successes) for successes in range(3)]
            probabilities = pair_probabilities(n, s)
            options["continue"] = (sum(p * v[0] for p, v in zip(probabilities, children)),
                                   cost + sum(p * v[1] for p, v in zip(probabilities, children)))
        return options

    @staticmethod
    def best(options):
        action, value = "stop", (0.0, 0.0)
        for name in ("fresh", "continue"):
            if name not in options:
                continue
            proposed = options[name]
            if proposed[0] <= 0:
                continue
            if (proposed[0] > value[0] + TOLERANCE
                    or (abs(proposed[0] - value[0]) <= TOLERANCE and
                        (action == "stop" or proposed[1] <= value[1] + TOLERANCE))):
                action, value = name, proposed
        return action, value

    def _value(self, b, k, g, n=0, s=0):
        if g <= 0:
            return 1.0, 0.0
        if n == GROUP:
            return self.value(b, k, g - int(0 < s < GROUP))
        return self.best(self.options(b, k, g, n, s))[1]

    def decide(self, remaining, fresh, needed, n=0, s=0):
        return self.best(self.options(remaining // BIN, fresh, needed, n, s))[0]


def simulate(order, reveal, arm, ceiling, *, planner=None, target=4, cap=384, event=None):
    """Reserve before each cache callback; only observed pairs enter decisions."""
    if arm not in ARMS or ceiling < 1 or target < 1 or cap < 1 or len(set(order)) != len(order):
        raise ValueError("Invalid replay settings")
    if arm.startswith(("budget_", "lookahead_")) and planner is None:
        raise ValueError("The lookahead arm requires a planner")
    emit = event or (lambda record: None)
    spent, next_fresh, retained = 0, 0, 0
    active, prefix = None, []
    actions, groups, decisions = [], [], []

    def close(reason):
        nonlocal active, prefix
        if active is not None:
            group = dict(prompt_id=active, rollouts=len(prefix), correct=sum(r for _, r in prefix),
                         tokens=sum(t for t, _ in prefix), reason=reason)
            groups.append(group)
            emit(dict(event="group", **group))
        active, prefix = None, []

    while retained < target:
        n, s = len(prefix), sum(reward for _, reward in prefix)
        k, remaining = len(order) - next_fresh, ceiling - spent
        if arm == "full8_filter":
            choice = "fresh" if k else "stop"
        elif arm == "sara_step2":
            choice = sara_action(n, s, k)
        else:
            choice = planner.decide(remaining, k, target - retained, n, s)
        if n and s in (0, n):
            decisions.append(dict(n=n, s=s, remaining_tokens=remaining, fresh=k, needed=target-retained,
                                  chosen=choice, sara=sara_action(n, s, k)))
        if choice == "stop":
            stop = "stream_exhausted" if not k else "policy_stop"
            break
        if (choice not in ("fresh", "continue") or (choice == "fresh" and not k)
                or (choice == "continue" and active is None)
                or (choice == "fresh" and n and 0 < s < n)):
            raise ValueError("Policy returned an invalid action")
        count = GROUP if arm == "full8_filter" else PAIR
        reservation = count * cap
        if remaining < reservation:
            stop = "reservation"
            break
        if choice == "fresh":
            close("abandoned_uniform")
            active = order[next_fresh]
            next_fresh += 1
        record = dict(prompt_id=active, start=len(prefix), count=count,
                      tokens_before=spent, reserved_tokens=reservation)
        emit(dict(event="reserved", **record))
        following = tuple(reveal(active, len(prefix), count))
        if len(following) != count or any(type(t) is not int or not 1 <= t <= cap
                                        or type(r) is not int or r not in (0, 1) for t, r in following):
            raise ValueError("Invalid revealed action; preserve its outstanding reservation")
        debit = sum(tokens for tokens, _ in following)
        spent += debit
        prefix.extend(following)
        record.update(tokens=debit, rewards=[r for _, r in following], tokens_after=spent)
        actions.append(record)
        emit(dict(event="completed", **record))
        if len(prefix) == GROUP:
            mixed = 0 < sum(r for _, r in prefix) < GROUP
            retained += mixed
            close("mixed" if mixed else "uniform_eight")
    else:
        stop = "target_reached"
    close("unfinished_" + stop)
    if spent != sum(g["tokens"] for g in groups) or spent > ceiling:
        raise AssertionError("Group/action token accounting mismatch")
    return dict(arm=arm, generated_tokens=spent, unused_tokens=ceiling-spent,
                mixed_groups=retained, target_reached=retained == target, stop_reason=stop,
                actions=actions, groups=groups, decisions=decisions)
