"""A history-only estimate of gradient variability; the reference is evaluation only."""
import torch
from fixed8 import group_advantages


def combine(scores, rewards):
    """Group-specific standardized gradient from token-mean response scores."""
    if len(scores) != len(rewards):
        raise ValueError('Response scores and rewards must match')
    advantages = group_advantages(rewards, group_size=len(rewards))
    result = torch.zeros_like(scores[0])
    for score, advantage in zip(scores, advantages, strict=True):
        result.add_(score, alpha=advantage / len(scores))
    return result


def priority(first_pair, second_pair, history_tokens):
    if history_tokens <= 0:
        raise ValueError('History cost must be positive')
    diff = (first_pair-second_pair).double()
    return diff.dot(diff).item() / (2*history_tokens)


def mse_reduction(g4, g8, reference):
    # Higher precision on CPU avoids subtracting two large, nearly equal norms.
    delta = (g8.double()-g4.double())
    return delta.dot(2*reference.double()-g4.double()-g8.double()).item()
