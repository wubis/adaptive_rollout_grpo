"""Next-chunk contrast acquisition using observed verifier categories only.

This predicts a parser-status proxy, not mathematical truth or learning value.
Collapsing incorrect/unparseable exactly recovers a Beta(1, 1) binary prior.
"""
from dataclasses import dataclass
from fractions import Fraction

from replay_feasibility import CHUNK, dispatch

PRIOR = (Fraction(1), Fraction(1, 2), Fraction(1, 2))
STATUSES = ('correct', 'incorrect', 'unparseable')
ARMS = ('pooled_cost', 'binary_posterior', 'status_aware', 'defer_unparseable', 4, 8, 12, 16)


def rising(value, count):
    result = Fraction(1)
    for offset in range(count):
        result *= value + offset
    return result


@dataclass(frozen=True)
class CategoryCounts:
    correct: int = 0
    incorrect: int = 0
    unparseable: int = 0

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in self.values):
            raise ValueError('Category counts must be nonnegative integers')

    @property
    def values(self):
        return (self.correct, self.incorrect, self.unparseable)

    @property
    def count(self):
        return sum(self.values)

    def add(self, statuses):
        values = list(self.values)
        for status in statuses:
            if status not in STATUSES:
                raise ValueError('Unknown verifier category')
            values[STATUSES.index(status)] += 1
        return CategoryCounts(*values)


def contrast_probability(observed, *, binary=False, chunk=CHUNK):
    """Exact Dirichlet-multinomial inclusion/exclusion for two required classes."""
    if type(chunk) is not int or chunk < 1:
        raise ValueError('Chunk must be positive')
    counts = observed.values
    alpha = tuple(p + n for p, n in zip(PRIOR, counts))
    if binary:
        counts = (counts[0], counts[1] + counts[2])
        alpha = (alpha[0], alpha[1] + alpha[2])
    total = sum(alpha)
    missing = [alpha[i] for i in (0, 1) if counts[i] == 0]
    denominator = rising(total, chunk)
    result = Fraction(1)
    for mass in missing:
        result -= rising(total - mass, chunk) / denominator
    if len(missing) == 2:
        result += rising(total - sum(missing), chunk) / denominator
    if not 0 <= result <= 1:
        raise ArithmeticError('Invalid predictive probability')
    return result


def choose(actions, observed, estimates, arm, slots):
    """No cache, future rows, audit judgments, gold answers or RNG is accepted."""
    if arm not in ARMS or type(slots) is not int or slots < 1:
        raise ValueError('Invalid selector settings')
    eligible = [a for a in actions if a.key in estimates]
    if arm == 'pooled_cost' or type(arm) is int:
        return dispatch(eligible, estimates, arm, slots)

    def priority(action):
        counts = observed.get(action.position, CategoryCounts())
        if counts.count != action.count:
            raise ValueError('Observed metadata do not match offered prefix')
        estimate = estimates[action.key]
        cost = Fraction(estimate['next_tokens'], estimate['observations'])
        if cost <= 0:
            raise ValueError('Nonpositive pooled cost')
        q = contrast_probability(counts, binary=arm != 'status_aware')
        # Deferral is a simple priority rule, not an extra stopping condition.
        defer = arm == 'defer_unparseable' and action.count > 0 and counts.unparseable > 0
        return (defer, -q / cost, action.position)

    return sorted(eligible, key=priority)[:slots]
