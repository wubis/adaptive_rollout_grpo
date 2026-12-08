"""Robust online plug-in estimate of the cost of an additional rollout."""

from statistics import median


def estimated_lengths(lengths):
    """Shrink each observed group median towards the batch median of medians.

    Two pseudo-observations give a two-response probe half the weight. Taking
    one statistic per prompt prevents expanded groups dominating the center.
    """
    medians = [median(group) for group in lengths]
    center = median(medians)
    return [
        (len(g) * m + 2 * center) / (len(g) + 2)
        for g, m in zip(lengths, medians, strict=True)
    ]
