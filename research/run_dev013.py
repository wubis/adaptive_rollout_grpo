"""Run the sealed DEV-013 analysis on locally retained, hash-checked development data."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from methods.first_token_value import Draw, Predictor, dot, group_gradient, reward_direction
from research.dev013_inputs import ROOT, PROTOCOL, digest, load
from research.audit_learning_scores import write_new

TOKENIZER_SHA = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
SOURCES = ('research/dev013_design.md', 'research/dev013_protocol.json', 'research/dev013_inputs.py',
           'research/dev013_audit.py', 'methods/first_token_value.py', 'research/run_dev013.py',
           'research/audit_learning_scores.py', 'fixed8.py', 'verifier.py', 'verifier_v2.py')


def ranks(values):
    values = np.asarray(values)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts-1)/2)[inverse]


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    a -= a.mean(); b -= b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / scale) if scale else None


def correlation(x, y, spec):
    rng = np.random.default_rng(spec['bootstrap_seed'])
    samples = []
    for indices in rng.integers(len(x), size=(spec['bootstrap_repeats'], len(x))):
        value = spearman(np.asarray(x)[indices], np.asarray(y)[indices])
        if value is not None:
            samples.append(value)
    return dict(rho=spearman(x, y), interval=np.quantile(samples, [.025, .975]).tolist() if samples else None,
                defined_bootstraps=len(samples))


def projected_gain(group, center, h):
    return dot(group_gradient(group, center), h)


def finite_reward(gradient, reference):
    changes = []
    for rows in reference:
        w = [math.exp(32 * gradient.get(d.token, 0.)) for d in rows]
        changes.append(sum(x*d.reward for x,d in zip(w,rows))/sum(w) - fmean(d.reward for d in rows))
    return fmean(changes)


def operational(arm, ids, draws, prompt_lengths, predictor, reference, spec):
    """Reveal/cache-debit only admitted actions. Reference data are accessed after dispatch."""
    cap, limit = spec['max_answer_tokens'], spec['replay_budget']
    spent = inputs = history_cost = 0
    retained, priorities = {}, {}
    ledger = []

    def acquire(pid, start, count, phase):
        nonlocal spent, inputs
        reservation = count * cap
        if spent + reservation > limit:
            return None
        rows = draws[pid][start:start + count]
        cost = sum(d.length for d in rows)
        if len(rows) != count or not count <= cost <= reservation:
            raise ValueError('Incomplete or over-cap action')
        spent += cost
        inputs += count * prompt_lengths[pid]
        ledger.append(dict(prompt_id=pid, phase=phase, start=start, count=count, reserved=reservation,
                           actual=cost, cumulative=spent))
        return rows

    has_history = arm in ('candidate', 'coefficient', 'cost_only')
    if has_history:
        for pid in ids:
            history = acquire(pid, 0, 4, 'history')
            if history is None:
                break
            priorities[pid] = predictor.predict(history)[arm]
        history_cost = spent
    for pid in (priorities if has_history else ids):
        rows = acquire(pid, 4, 8 if arm == 'fixed8' else 4, 'initial')
        if rows is None:
            break
        retained[pid] = rows
    if arm != 'fixed8':
        order = list(retained)
        if has_history:
            order.sort(key=priorities.get, reverse=True)
        if arm == 'random':
            Random(spec['random_seed']).shuffle(order)
        for pid in order:
            extra = acquire(pid, 8, 4, 'extension')
            if extra is None:
                break
            retained[pid] = retained[pid] + extra
    if not retained:
        raise ValueError('Budget did not admit a complete group')
    gradient = Counter()
    for pid, rows in retained.items():
        # Evaluation instrument only. No action is taken below this line.
        g = group_gradient(rows, [d.token for d in draws[pid][12:16]])
        for t, v in g.items():
            gradient[t] += v/len(retained)
    depths = Counter(map(len, retained.values()))
    mixed = sum(len({d.reward for d in rows}) == 2 for rows in retained.values())
    return dict(charged=spent, input_tokens=inputs, unused=limit-spent, history_tokens=history_cost,
                eligible_loss_tokens=spent-history_cost, prompts=len(retained), sizes=dict(depths), mixed=mixed,
                mixed_per_1000_tokens=1000*mixed/spent, skipped_extensions=(0 if arm=='fixed8' else depths[4]),
                reference_sampled_reward_change=finite_reward(gradient, reference)), ledger


def run(cache, tokenizer_path, audit, output):
    start = perf_counter()
    spec, prompts, groups, (fit_ids, ref_ids, ids) = load(cache)
    receipt = json.loads((audit/'summary.json').read_text())
    literals = audit/'sealed/literal-events.json'
    if (receipt['protocol_sha256'] != digest(PROTOCOL) or receipt['cache_sha256'] != digest(cache)
            or receipt['counts']['reproduced'] != 960 or receipt['literal_events_sha256'] != digest(literals)
            or digest(tokenizer_path) != TOKENIZER_SHA):
        raise ValueError('Audit or tokenizer identity mismatch')
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    inputs = {p: len(tokenizer.encode('Solve the problem and put the final answer in \\boxed{}.\n\n'
                    + f'Problem: {prompts[p]["problem"]}\nSolution:').ids) for p in groups}
    draws = {p: [Draw(r['token_ids'][0], r['generated_tokens'], r['reward']) for r in rows]
             for p, rows in groups.items()}
    fit = [draws[p] for p in fit_ids]
    reference = [draws[p] for p in ref_ids]
    t0 = perf_counter()
    predictor = Predictor.fit(fit)
    fit_seconds = perf_counter() - t0
    t0 = perf_counter()
    pred = [predictor.predict(draws[p][:4]) for p in ids]
    prediction_ms = 1000*(perf_counter()-t0)/len(ids)
    href = reward_direction(reference)
    events = json.loads(literals.read_text())
    literal_ref = [[replace(d, reward=y) for d, y in zip(draws[p], events[p], strict=True)]
                   for p in ref_ids if p in events]
    hliteral = reward_direction(literal_ref)
    costs, gains, sensitivity = [], [], []
    for p in ids:
        group = draws[p][4:12]
        center = [d.token for d in draws[p][12:16]]
        costs.append(sum(d.length for d in group[4:]))
        for h, result in [(href, gains), (hliteral, sensitivity)]:
            result.append(projected_gain(group, center, h) - projected_gain(group[:4], center, h))
    scores = [s['candidate'] for s in pred]
    target = np.divide(gains, costs)
    primary = correlation(scores, target, spec)
    selections = {'round_robin':list(range(0, len(ids), 2))}
    for arm in pred[0]:
        selections[arm] = [max((j, j+1), key=lambda i: pred[i][arm]) for j in range(0, len(ids), 2)]
    def utility(indices):
        return sum(gains[i] for i in indices)/sum(costs[i] for i in indices)
    paired = {arm:utility(chosen) for arm,chosen in selections.items()}
    paired['random_expectation'] = utility(range(len(ids)))
    changes = sum(i!=j for i,j in zip(selections['candidate'],selections['round_robin']))
    gates = dict(rank=primary['rho'] is not None and primary['rho'] >= spec['minimum_rank_correlation'],
                 interval=bool(primary['interval'] and primary['interval'][0] > 0),
                 random=paired['candidate'] > paired['random_expectation'],
                 round_robin=paired['candidate'] > paired['round_robin'],
                 changed=changes >= spec['minimum_pair_disagreements'],
                 overhead=prediction_ms < spec['maximum_decision_ms_per_prompt'])
    arms, ledgers = {}, {}
    for arm in ('fixed8', 'candidate', 'random', 'round_robin', 'coefficient', 'cost_only'):
        arms[arm], ledgers[arm] = operational(arm, ids, draws, inputs, predictor, reference, spec)
    def tokens(pids, indices):
        return sum(draws[p][i].length for p in pids for i in indices)
    partitions = dict(fit=tokens(fit_ids,range(16)), reference=tokens(ref_ids,range(16)),
                      history=tokens(ids,range(4)), fresh=tokens(ids,range(4,12)), center=tokens(ids,range(12,16)))
    result = dict(study='DEV-013', protocol_sha256=digest(PROTOCOL), cache_sha256=digest(cache),
                  tokenizer_sha256=TOKENIZER_SHA, source_sha256={p:digest(ROOT/p) for p in SOURCES},
                  split_ids=dict(fit=fit_ids, reference=ref_ids, decisions=ids), tokens=partitions,
                  cache_logical_input_tokens=16*sum(inputs.values()), new_generated_tokens=0,
                  new_optimized_tokens=0, new_evaluation_tokens=0, primary=primary, gates=gates,
                  decision='advance' if all(gates.values()) else 'stop', changed_pairs=changes,
                  fit_ref_cosine=dot(href,predictor.h)/math.sqrt(dot(href,href)*dot(predictor.h,predictor.h)),
                  literal_reference_prompts=len(literal_ref),
                  literal_sensitivity=correlation(scores,np.divide(sensitivity,costs),spec),
                  paired_gain_per_token=paired, arms=arms, audit=receipt,
                  fit_seconds=fit_seconds, mean_prediction_ms=prediction_ms, analysis_seconds=perf_counter()-start,
                  points=[dict(predicted=x,observed=float(y)) for x,y in zip(scores,target)])
    output.mkdir(parents=True,exist_ok=False)
    write_new(output/'ledger.json',ledgers)
    write_new(output/'result.json',result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('cache','tokenizer','audit','output'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    print(run(args.cache,args.tokenizer,args.audit,args.output)['decision'])
