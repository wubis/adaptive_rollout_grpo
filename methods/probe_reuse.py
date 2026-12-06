"""DEV-015 allocates two additional blocks of four using only the two probes."""
from fixed8 import group_advantages


def extensions(arm, probe_rewards, coin):
    if len(probe_rewards) != 2 or any(
        len(row) != 4 or any(r not in (0, 1) for r in row) for row in probe_rewards
    ):
        raise ValueError("Expected two four-response binary probes")
    if arm not in ("fixed8", "adaptive", "random") or coin not in (0, 1):
        raise ValueError("Unknown arm or invalid random bit")
    uniform = [len(set(row)) == 1 for row in probe_rewards]
    if arm == "fixed8" or uniform[0] == uniform[1]:
        return 4, 4
    recipient = uniform.index(True) if arm == "adaptive" else coin
    return (8, 0) if recipient == 0 else (0, 8)


def collect_groups(arm, coin, collect, on_decision):
    """collect(slot, phase, block) returns the tokenized prompt, four draws and rewards."""
    probes = [collect(slot, "probe", 0) for slot in (0, 1)]
    rewards = [list(block[2]) for block in probes]
    sizes = extensions(arm, rewards, coin)
    on_decision(tuple(tuple(r) for r in rewards), sizes)
    groups = []
    for slot, (prompt, answers, _) in enumerate(probes):
        retained = list(answers)
        for block in range(sizes[slot] // 4):
            _, extra, labels = collect(slot, "extension", block)
            if len(extra) != 4 or len(labels) != 4:
                raise ValueError("Incomplete extension")
            retained.extend(extra)
            rewards[slot].extend(labels)
        if len(retained) != 4 + sizes[slot]:
            raise ValueError("Incomplete probe or extension")
        groups.append((prompt, retained, group_advantages(rewards[slot], group_size=len(retained))))
    return groups, rewards


def step_cap(spent, target, cap=384):
    """Reserve all 16 answers at a common cap. Stop inside 0.5% below the target."""
    if not 0 <= spent <= target or target < 3200 or cap < 1:
        raise ValueError("Invalid token target")
    remaining = target - spent
    return 0 if remaining <= target // 200 else min(cap, remaining // 16)
