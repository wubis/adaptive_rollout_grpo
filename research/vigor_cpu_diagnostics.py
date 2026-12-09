"""Small constructed VIGOR diagnostics; no model, GPU, or efficacy experiment."""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from methods.allocation_bridge import ObservedBlock
from methods.vigor_allocation import MODES, collect_vigor_update, select_next
from research.dev017_cpu_validation import DiagnosticLedger


def uniform_then_mixed_probability(p, initial, horizon):
    if not 0 <= p <= 1 or type(initial) is not int or type(horizon) is not int or not 1 <= initial <= horizon:
        raise ValueError("Probability and an ordered positive sample horizon required")
    return p ** initial + (1 - p) ** initial - p ** horizon - (1 - p) ** horizon


def fixture_collector(*, recover=True, cap=1):
    """Same prefixes in both fixtures; uniform groups later mix or stay uniform.

    All discarded uniform candidates have the same continuation construction,
    so the positive example is not selected after looking at a rescue coin.
    The allocator sees only responses requested through collect().
    """
    cursors = [0] * 8
    rows = [tuple([0, 1] * 15) if slot < 4 else
            tuple([0, 0] + ([0, 1] * 14 if recover else [0] * 28)) for slot in range(8)]

    def collect(slot, phase, block, count):
        start = cursors[slot]
        cursors[slot] += count
        rewards = rows[slot][start:start + count]
        lengths = tuple(1 + (slot + i) % cap for i in range(start, start + count))
        return ObservedBlock(slot, tuple((slot, i) for i in range(start, start + count)), rewards, lengths)
    return collect


def audit_reward_batches(batches):
    """Hindsight prefix diagnostics, never information supplied to an allocator.

    Top-half-by-eight is our explicit diagnostic, with slot-order ties. It is
    not the paper's unspecified frontier-region criterion or a VIGOR replay.
    """
    total = uniform2 = mix3 = mix4 = mix8 = pruned = missed = positive_missed = recovered = gates = batch_count = 0
    reprobe_changed = 0
    for batch in batches:
        if len(batch) != 8 or any(len(row) != 8 or any(type(r) is not int or r not in (0, 1)
                                                      for r in row) for row in batch):
            raise ValueError("Audit needs complete fixed-eight batches of eight prompts")
        first = select_next(tuple(row[:2] for row in batch), tuple(range(8)))
        rescue = select_next(tuple(row[:2] for row in batch), tuple(range(8)), mode="rescue_uniform")
        hindsight = select_next(batch, tuple(range(8)))
        batch_count += 1
        gates += rescue.rescued is not None
        discarded = set(range(8)) - set(first.next_active)
        # Candidate first-cut diagnostic only: reveal one additional response
        # for uniform prefixes, retaining two-response mixed prefixes as-is.
        # A future collector must charge these draws and shorten final expansion.
        checked = tuple(row[:3] if len(set(row[:2])) == 1 else row[:2] for row in batch)
        variance = lambda row: Fraction(sum(row) * (len(row) - sum(row)), len(row) ** 2)
        reprobe_survivors = tuple(sorted(sorted(range(8), key=lambda i: (-variance(checked[i]), i))[:4]))
        reprobe_changed += reprobe_survivors != first.next_active
        pruned += len(discarded)
        missed += len(discarded & set(hindsight.next_active))
        positive_missed += sum(len(set(batch[i])) == 2 for i in discarded & set(hindsight.next_active))
        recovered += sum(len(set(batch[i][:2])) == 1 and len(set(batch[i])) == 2 for i in discarded)
        for row in batch:
            total += 1
            if len(set(row[:2])) == 1:
                uniform2 += 1
                mix3 += len(set(row[:3])) == 2
                mix4 += len(set(row[:4])) == 2
                mix8 += len(set(row)) == 2
    return dict(batches=batch_count, rescue_gate_batches=gates,
                candidate_uniform_third_probe_changed_first_cut_batches=reprobe_changed,
                prompt_groups=total, initial_two_uniform=uniform2,
                initial_uniform_mixed_by_three=mix3,
                initial_uniform_mixed_by_four=mix4, initial_uniform_mixed_by_eight=mix8,
                first_pruned=pruned, pruned_in_our_hindsight_top_half=missed,
                pruned_in_positive_variance_hindsight_top_half=positive_missed,
                pruned_initial_uniform_mixed_by_eight=recovered,
                hindsight_top_half_fraction=missed / pruned if pruned else None)


def audit_fixed8_archives(paths):
    report = {}
    for path in paths:
        if not path.stem.endswith("-fixed8"):
            raise ValueError("Use previously completed fixed-eight development trajectories only")
        grouped, phases = defaultdict(list), defaultdict(list)
        with ZipFile(path) as archive:
            for line in archive.read("draws.jsonl").splitlines():
                row = json.loads(line)
                if row.get("role") == "training":
                    key = (row['step'], row['slot'])
                    grouped[key].extend(row['rewards'])
                    phases[key].append(row['phase'])
        if any(p != ['probe', 'extension'] for p in phases.values()):
            raise ValueError("Unexpected fixed-eight response ordering")
        steps = sorted({step for step, _ in grouped})
        if set(grouped) != {(step, slot) for step in steps for slot in range(8)}:
            raise ValueError("Incomplete fixed-eight batch")
        report[path.stem] = audit_reward_batches([tuple(tuple(grouped[step, slot]) for slot in range(8))
                                                 for step in steps])
    return dict(scope="post-hoc diagnosis of already inspected training logs, not independent validation",
                frontier_definition="top four of each eight-prompt batch at n=8; ties by slot",
                not_measured="No full VIGOR rollout replay, gradient benefit, or learning efficacy",
                trajectories=report)


def run_diagnostics():
    cases = {}
    for recover in (True, False):
        arms = {}
        for mode in MODES:
            ledger = DiagnosticLedger(64)
            update = collect_vigor_update(8, fixture_collector(recover=recover), ledger,
                                          lambda plan: None, cap=1, mode=mode, seed=17017)
            arms[mode] = dict(final_counts=update.final_counts, generated_tokens=update.generated_tokens,
                              mixed_groups=sum(len(set(row)) == 2 for row in update.rewards),
                              first_survivors=update.selections[0].next_active,
                              rescued=update.selections[0].rescued,
                              displaced=update.selections[0].displaced)
        cases["uniform_later_mixes" if recover else "uniform_stays_uniform"] = arms
    rank_checks = 0
    for n in (2, 6, 14):
        for alpha in (Fraction(1, 2), Fraction(1)):
            empirical = [Fraction(k * (n - k), n * n) for k in range(n + 1)]
            means = [(k + alpha) / (n + 2 * alpha) for k in range(n + 1)]
            smoothed = [p * (1 - p) for p in means]
            for a in range(n + 1):
                for b in range(n + 1):
                    assert ((empirical[a] > empirical[b]) - (empirical[a] < empirical[b])
                            == (smoothed[a] > smoothed[b]) - (smoothed[a] < smoothed[b]))
                    rank_checks += 1
    timings = []
    rows = ((0, 1),) * 4 + ((0, 0),) * 4
    for _ in range(1000):
        start = perf_counter()
        select_next(rows, tuple(range(8)))
        timings.append((perf_counter() - start) * 1e6)
    return dict(
        scope="constructed CPU diagnostics; not a held-out learning result",
        paper_schedule=dict(active_prompts=[8, 4, 2, 1], new_draws=[2, 4, 8, 16],
                            total_responses=64, final_size_multiset=[2, 2, 2, 2, 6, 6, 14, 30]),
        cases=cases, symmetric_smoothing=dict(pairwise_rank_checks=rank_checks, changed=0),
        initial_uniform_mixed_by_8=dict(p=.5, initial=2, horizon=8,
                                        unconditional=uniform_then_mixed_probability(.5, 2, 8),
                                        conditional_on_uniform=uniform_then_mixed_probability(.5, 2, 8) / .5,
                                        note="Not VIGOR Appendix E.2's hindsight frontier metric"),
        cpu_selection_median_microseconds=median(timings),
        limitations=["Curated fixtures do not estimate real-world prevalence or learning efficacy",
                     "More mixed groups do not establish a better gradient or held-out accuracy",
                     "Count equality means token equality only for these one-token fixtures",
                     "No verified author-code parity or paper wall-time reproduction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixed8-archives", type=Path, nargs="+")
    args = parser.parse_args()
    report = run_diagnostics()
    if args.fixed8_archives:
        report['existing_fixed8_prefix_audit'] = audit_fixed8_archives(args.fixed8_archives)
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        root = Path(__file__).resolve().parents[1]
        output = args.output.resolve()
        if not output.is_relative_to(root / "artifacts"):
            parser.error("Generated diagnostics belong under ignored artifacts/")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
