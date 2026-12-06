"""Frozen-policy DEV-013 predictor. Only historical training observations enter it."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import comb, sqrt
from statistics import fmean

from fixed8 import ADVANTAGE_EPSILON, group_advantages


@dataclass(frozen=True)
class Draw:
    token: int  # first generated token, including EOS if the response is empty text
    length: int
    reward: int

    def __post_init__(self):
        if self.token < 0 or not 1 <= self.length <= 384 or self.reward not in (0, 1):
            raise ValueError('Invalid cached decision observation')


def reward_direction(groups):
    """Unbiased within-prompt sample covariance of reward and first-token one-hot."""
    h = Counter()
    for group in groups:
        center = fmean(d.reward for d in group)
        for d in group:
            h[d.token] += (d.reward - center) / ((len(group) - 1) * len(groups))
    return dict(h)


def group_gradient(rows, center_tokens):
    """Derivative of the original response-mean group objective in the restricted head."""
    if not center_tokens:
        raise ValueError('Independent centering draws are required')
    advantages = group_advantages([d.reward for d in rows], group_size=len(rows))
    g = Counter()
    for d, advantage in zip(rows, advantages, strict=True):
        g[d.token] += advantage / (len(rows) * d.length)
    correction = sum(g.values()) / len(center_tokens)
    for t in center_tokens:
        g[t] -= correction
    return dict(g)


def dot(a, b):
    return sum(x * b.get(t, 0.) for t, x in a.items())


def class_scores(rows, h):
    baseline = fmean(h.get(d.token, 0.) for d in rows)
    return [(d.reward, (h.get(d.token, 0.) - baseline) / d.length) for d in rows]


@lru_cache(maxsize=5)
def coefficient_change(successes):
    if successes not in range(5):
        raise ValueError('Expected four historical binary outcomes')
    a, b = 1 + successes, 5 - successes

    def expectation(n):
        value = 0.
        for k in range(1, n):
            probability = comb(k+a-1, k) * comb(n-k+b-1, n-k) / comb(n+a+b-1, n)
            variance = (k/n) * (1-k/n)
            value += probability * variance / (sqrt(variance) + ADVANTAGE_EPSILON)
        return value

    return expectation(8) - expectation(4)


@dataclass(frozen=True)
class Predictor:
    h: dict
    prior: tuple

    @classmethod
    def fit(cls, groups):
        direction = reward_direction(groups)
        by_class = [[], []]
        for group in groups:
            for reward, score in class_scores(group, direction):
                by_class[reward].append(score)
        return cls(direction, tuple(fmean(values) for values in by_class))

    def predict(self, history):
        if len(history) != 4:
            raise ValueError('Supply exactly four prior responses')
        sums = list(self.prior)
        counts = [1, 1]
        for r, score in class_scores(history, self.h):
            sums[r] += score
            counts[r] += 1
        gap = sums[1]/counts[1] - sums[0]/counts[0]
        cost = sum(d.length for d in history)
        unsigned = coefficient_change(counts[1]-1) / cost
        return {'candidate': gap * unsigned, 'coefficient': unsigned, 'cost_only': 1/cost}
