"""Beta-Bernoulli uncertainty allocation, not a GRPO gradient-variance estimate.

Selectors receive immutable observed counts and development-only pooled costs.
The Beta(1, 1) prior and four-answer action size are fixed for this prototype.
"""
from dataclasses import dataclass
from fractions import Fraction

CHUNK = 4
ARMS = ('uncertainty', 'uncertainty_no_cost', 'round_robin', 'random', 'fixed8_reference')


@dataclass(frozen=True)
class ObservedGroup:
    prompt_id: str
    position: int
    count: int
    successes: int
    tokens: int

    def __post_init__(self):
        if (type(self.count) is not int or self.count < CHUNK or self.count % CHUNK
                or type(self.successes) is not int or not 0 <= self.successes <= self.count
                or type(self.tokens) is not int or self.tokens < self.count):
            raise ValueError('Invalid observed group')

    @property
    def mean(self):
        return Fraction(self.successes + 1, self.count + 2)

    @property
    def variance(self):
        a, b, s = self.successes + 1, self.count - self.successes + 1, self.count + 2
        return Fraction(a * b, s * s * (s + 1))

    @property
    def expected_reduction(self):
        return self.variance * Fraction(CHUNK, self.count + 2 + CHUNK)


def select(groups, costs, arm, rng):
    """Select one eligible observed group; the caller enforces caps/reservations."""
    if arm not in ARMS or not groups:
        raise ValueError('Unknown arm or empty offer')
    if arm == 'random':
        return rng.choice(groups)
    if arm in ('round_robin', 'fixed8_reference'):
        return min(groups, key=lambda g: (g.count, g.position))

    def score(group):
        cost = costs[str(group.count)]
        expected_tokens = Fraction(cost['tokens'], cost['observations'])
        if expected_tokens <= 0:
            raise ValueError('Expected cost must be positive')
        return (group.expected_reduction / expected_tokens
                if arm == 'uncertainty' else group.expected_reduction)

    return min(groups, key=lambda g: (-score(g), g.position))
