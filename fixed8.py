from collections.abc import Sequence
from statistics import mean, pstdev


GROUP_SIZE = 8
ADVANTAGE_EPSILON = 1e-6
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}


def group_advantages(rewards: Sequence[int], *, group_size: int = GROUP_SIZE) -> list[float]:
    """Return one GRPO advantage per reward, in rollout order.

    Accept the requested number of binary rewards (eight by default). Use the population
    standard deviation plus 1e-6 and return zero advantages for a uniform group.
    Raise ValueError for a wrong group size or a nonbinary reward.
    """
    if type(group_size) is not int or group_size < 2:
        raise ValueError("A training group needs at least two answers")
    if len(rewards) != group_size:
        raise ValueError(f"Expected {group_size} rewards from one prompt")
    if any(reward not in (0, 1) for reward in rewards):
        raise ValueError("Rewards must be binary")

    center = mean(rewards)
    scale = pstdev(rewards) + ADVANTAGE_EPSILON
    return [(reward - center) / scale for reward in rewards]
