"""Question-paired decision rule for a single held-out, four-draw trajectory."""

import random
from statistics import mean


def qualify(checkpoints, seed=959, resamples=10000):
    required = (0, 16, 32, 48, 64)
    if set(checkpoints) != set(required):
        raise ValueError("The full registered validation trajectory is required")
    keys = sorted(checkpoints[0])
    if len(keys) != 64:
        raise ValueError("Expected exactly 64 held-out questions")
    for checkpoint in checkpoints.values():
        if set(checkpoint) != set(keys):
            raise ValueError("Question pairing differs across checkpoints")
        if any(
            len(g) != 4 or any(a not in (0, 1) for a in g) for g in checkpoint.values()
        ):
            raise ValueError("Expected four binary draws per question")
    gains = {
        step: [mean(checkpoints[step][k]) - mean(checkpoints[0][k]) for k in keys]
        for step in required
    }
    rng = random.Random(seed)
    boot = sorted(mean(rng.choices(gains[64], k=len(keys))) for _ in range(resamples))
    ci = [
        boot[int(0.025 * resamples)],
        boot[min(resamples - 1, int(0.975 * resamples))],
    ]
    return dict(
        mean_gain={step: mean(delta) for step, delta in gains.items()},
        terminal_interval=ci,
        qualifies=mean(gains[48]) > 0 and mean(gains[64]) > 0 and ci[0] > 0,
    )
