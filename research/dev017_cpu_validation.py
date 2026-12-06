"""CPU-only correctness diagnostics. Never loads a model or starts a GPU job."""
import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import itertools
import json
from math import comb, sqrt
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
import tracemalloc

from fixed8 import ADVANTAGE_EPSILON
from methods.allocation_bridge import ObservedBlock, collect_update
from methods.rollout_allocation import (
    ARMS, AllocationContext, capability_parameters, coba_allocate, coba_value,
    decide, random_bits,
)


OFFICIAL_SHA256 = "6336fdf22fd59faa8971c13c1a221f5387dec85bbefb9db5894cd23233b799f5"


def mixed_probability(p, n):
    if not 0 <= p <= 1 or type(n) is not int or n < 1:
        raise ValueError("Expected a probability and positive group size")
    return 1 - p ** n - (1 - p) ** n


def expected_pair_gradient(arm, *, mode="standard", p=.5):
    """Exact enumeration of Bernoulli logit scores, not a performance screen."""
    if arm not in ARMS[:4] or mode not in ("standard", "rloo") or not 0 <= p <= 1:
        raise ValueError("Unsupported exact-enumeration settings")

    def group(n, k):
        variance = k / n * (1 - k / n)
        return (variance * n / (n - 1) if mode == "rloo"
                else variance / (sqrt(variance) + ADVANTAGE_EPSILON))

    def extension(k, extra):
        return sum(comb(extra, j) * p ** j * (1 - p) ** (extra - j)
                   * group(4 + extra, k + j) for j in range(extra + 1))

    total = 0.0
    for a, b in itertools.product(range(5), repeat=2):
        probability = comb(4, a) * comb(4, b) * p ** (a + b) * (1 - p) ** (8 - a - b)
        probes = tuple(tuple([1] * k + [0] * (4 - k)) for k in (a, b))
        # Integration over the fair independent recipient bit, including ties.
        for coin in (0, 1):
            extras = decide(arm, AllocationContext(probes, (coin,))).extra_counts
            total += probability / 4 * (extension(a, extras[0]) + extension(b, extras[1]))
    return total


@dataclass
class DiagnosticLedger:
    """Synthetic/replay accounting fixture, not a replacement for trainer ledgers."""
    limit: int
    generated: int = 0
    pending: tuple | None = None
    admitted: int = 0

    def admit_update(self, count, cap):
        if self.pending or self.admitted or self.generated + count * cap > self.limit:
            raise ValueError("Whole-update reservation cannot fit or ledger is dirty")
        self.admitted = count

    def reserve(self, slot, phase, count, cap):
        if self.pending or not 0 < count <= self.admitted or self.generated + count * cap > self.limit:
            raise ValueError("Invalid dispatch reservation")
        self.pending = (count, cap)

    def settle(self, lengths):
        count, cap = self.pending
        if len(lengths) != count or any(not 1 <= n <= cap for n in lengths):
            raise ValueError("Reservation settlement mismatch")
        self.generated += sum(lengths)
        self.admitted -= count
        self.pending = None


def synthetic_replay(seed=17017, updates=24):
    """Indexed synthetic bank is private to reveal(); allocator gets prefixes only.

    Bernoulli rates and lengths are fixture parameters, never allocator inputs.
    Replay is an implementation diagnostic, not new independent efficacy data.
    """
    report = {}
    for arm in ARMS:
        ledger = DiagnosticLedger(updates * 64 * 32)
        history, rows = [], []
        for step in range(updates):
            positions = [0] * 8

            def collect(slot, phase, block, count):
                labels, lengths, responses = [], [], []
                for index in range(positions[slot], positions[slot] + count):
                    rng = Random(f"fixture:{seed}:{step}:{slot}:{index}")
                    p = (0, .05, .25, .5, .5, .75, .95, 1)[slot]
                    labels.append(int(rng.random() < p))
                    lengths.append(rng.randint(1, 32))
                    responses.append((step, slot, index))
                positions[slot] += count
                return ObservedBlock(slot, tuple(responses), tuple(labels), tuple(lengths))

            update = collect_update(arm, 8, random_bits(seed, step, 4), collect, ledger,
                                    lambda context, plan: None, cap=32, history=tuple(history[-3:]))
            history.append(update.rewards)
            rows.append(dict(counts=update.plan.final_counts, tokens=update.generated_tokens))
        assert ledger.pending is None and ledger.admitted == 0
        assert ledger.generated == sum(r["tokens"] for r in rows)
        report[arm] = dict(generated_training_tokens=ledger.generated,
                           acquired_responses=updates * 64, updates=rows)
    return report


def development_cache_replay(path):
    """Previously inspected development inputs only; no new efficacy inference.

    Projected views are (recorded reward, generated length). Answer strings,
    gold, token IDs and verifier metadata never reach the decision interface.
    """
    root = Path(__file__).resolve().parents[1]
    allowed = {root / "artifacts/inputs" / source / "rollouts.jsonl"
               for source in ("historical-a100", "colab-l4")}
    if path.resolve() not in allowed:
        raise ValueError("Only the two named, already-inspected development caches are allowed")
    raw = path.read_bytes()
    bank = {}
    for line in raw.splitlines():
        row = json.loads(line)
        pid, index = row["prompt_id"], row["completion_index"]
        tokens, reward = row["generated_tokens"], row["reward"]
        if (type(index) is not int or not 0 <= index < 16
                or type(tokens) is not int or not 1 <= tokens <= 384
                or type(reward) is not int or reward not in (0, 1)
                or index in bank.setdefault(pid, {})):
            raise ValueError("Invalid or duplicate development response")
        bank[pid][index] = (reward, tokens)
    ids = sorted(bank)
    if len(ids) != 60 or any(set(bank[p]) != set(range(16)) for p in ids):
        raise ValueError("Expected the existing complete 60-by-16 development cache")
    report = {}
    for arm in ARMS:
        ledger = DiagnosticLedger(len(ids) * 8 * 384)
        history, sizes = [], []
        for step in range(len(ids) // 2):
            pair = ids[2 * step:2 * step + 2]
            positions = [0, 0]
            def collect(slot, phase, block, count):
                start = positions[slot]; positions[slot] += count
                indices = range(start, start + count)
                rows = [bank[pair[slot]][i] for i in indices]
                return ObservedBlock(pair[slot], tuple((pair[slot], i) for i in indices),
                                     tuple(r for r, _ in rows), tuple(t for _, t in rows))
            update = collect_update(arm, 2, random_bits(17017, step, 1), collect, ledger,
                                    lambda c, p: None, cap=384, history=tuple(history[-3:]))
            history.append(update.rewards)
            sizes.append(update.plan.final_counts)
        assert ledger.admitted == 0 and ledger.pending is None
        report[arm] = dict(replayed_training_tokens=ledger.generated, acquired_responses=480,
                           final_counts=sizes)
    return dict(scope="Previously inspected fixed-policy development replay; not new generation or efficacy",
                source_sha256=hashlib.sha256(raw).hexdigest(), prompts=len(ids), arms=report)


def official_parity(path):
    """Execute only the SHA-verified, separately inspected official source."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != OFFICIAL_SHA256:
        raise ValueError("Unrecognized official allocator source")
    import numpy as np
    spec = importlib.util.spec_from_file_location("dev017_official_coba", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rate_sets = list(itertools.product((0., .25, .5, .75, 1.), repeat=2))
    rng = Random(17017)
    rate_sets += [tuple(rng.choice((0., .25, .5, .75, 1.)) for _ in range(8)) for _ in range(100)]
    histories = [(), (((0, 0, 0, 0), (0, 1, 0, 1)),),
                 (((1, 1, 1, 1), (1, 1, 1, 0)),),
                 (((0, 1, 1, 0), (1, 0, 0, 0)), ((1, 1, 1, 1), (1, 1, 0, 0)),
                  ((0, 0, 1, 0), (1, 1, 0, 0)))]
    checked, values = 0, 0
    for history in histories:
        with redirect_stdout(io.StringIO()):
            official = module.BetaAllocator(n_low=4, n_up=12)
            for step in history:
                indices, rewards = [], []
                for i, row in enumerate(step):
                    indices.extend([i] * len(row)); rewards.extend(row)
                official.update_stats(np.array(indices), np.array(rewards))
                official.commit_step_stats()
        alpha, beta = capability_parameters(history)
        assert abs(official.beta_alpha - alpha) < 1e-13
        assert abs(official.beta_beta - beta) < 1e-13
        for rates in rate_sets:
            # Set only already-observed task estimates, independently of global history.
            for i, p in enumerate(rates):
                official.task_stats[i]["success_rate"] = p
            with redirect_stdout(io.StringIO()):
                expected = tuple(official.allocate(np.arange(len(rates)), 8 * len(rates)).tolist())
            actual = coba_allocate(rates, 8 * len(rates), alpha=alpha, beta=beta)
            if actual != expected:
                raise AssertionError((rates, history, actual, expected))
            checked += 1
        for p, n, tau in itertools.product((0., .1, .5, .9, 1.), (4, 8, 12), (3., 7., 12.)):
            expected = official._compute_value(p, n, tau)
            actual = coba_value(p, n, tau, alpha, beta)
            if abs(actual - expected) > 1e-12:
                raise AssertionError((p, n, tau, actual, expected))
            values += 1
    return dict(source_sha256=OFFICIAL_SHA256, allocation_cases=checked, utility_cases=values,
                capability_histories=len(histories), status="passed")


def overhead():
    contexts = {slots: AllocationContext(tuple((0, 0, 1, 1) for _ in range(slots)),
                                        (0,) * (slots // 2)) for slots in (2, 8, 64)}
    report = {}
    for arm in ARMS:
        for slots, context in contexts.items():
            samples = []
            for repeat in range(5):
                start = perf_counter()
                for _ in range(200):
                    decide(arm, context)
                samples.append((perf_counter() - start) / 200)
            tracemalloc.start()
            decide(arm, context)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            report[f"{arm}/{slots}"] = dict(median_seconds=median(samples), peak_python_bytes=peak)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--official-source", type=Path)
    parser.add_argument("--development-cache", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if not output.is_relative_to(root / "artifacts"):
        raise ValueError("Diagnostics must stay in ignored artifacts/")
    if output.exists():
        raise FileExistsError("Use a fresh output to preserve earlier diagnostics")
    replay = synthetic_replay()
    if replay != synthetic_replay():
        raise AssertionError("Synthetic replay is not deterministic")
    report = dict(scope="CPU correctness only; no training efficacy measured", synthetic=replay,
                  development_replay={p.parent.name: development_cache_replay(p) for p in args.development_cache},
                  expected_standard_gradient={a: expected_pair_gradient(a) for a in ARMS[:4]},
                  expected_rloo_gradient={a: expected_pair_gradient(a, mode="rloo") for a in ARMS[:4]},
                  overhead=overhead(),
                  official=official_parity(args.official_source) if args.official_source else {"status": "not_run"})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "synthetic"}, indent=2))


if __name__ == "__main__":
    main()
