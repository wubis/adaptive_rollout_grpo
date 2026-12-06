"""Prespecified multiplication controls with disjoint unordered operand pairs."""
import json
import random
from pathlib import Path

from research.dev016_task import DEMOS, TEMPLATE, reference, splits

PRODUCT_SPEC = json.loads(Path('research/dev016_product_protocol.json').read_text())
SUM = 'units-digit-v1'
PRODUCT_TEMPLATES = {
    'product-units-v1': 'Write just the units digit of the product.\n23 * 48 -> 4\n56 * 27 -> 2\n{a} * {b} -> ',
    'product-tens-v1': 'Write just the tens digit of the product.\n23 * 48 -> 0\n56 * 27 -> 1\n{a} * {b} -> ',
}


def prompt(row, task):
    template = TEMPLATE if task == SUM else PRODUCT_TEMPLATES[task]
    return template.format(a=row[0], b=row[1])


def gold_token(row, digits, task):
    if task == SUM:
        return reference(row,digits)
    if task not in PRODUCT_TEMPLATES:
        raise ValueError('Unknown arithmetic task')
    value = row[0]*row[1]
    return digits[(value if task=='product-units-v1' else value//10)%10]


def product_populations(config):
    excluded = DEMOS | {tuple(sorted(pair)) for rows in splits(config).values() for pair in rows}
    rng = random.Random(PRODUCT_SPEC['split_seed'])
    pool = [(a,b) for a in range(10,100) for b in range(a+1,100) if (a,b) not in excluded]
    rng.shuffle(pool)
    result = {}
    for task in PRODUCT_SPEC['candidates_in_order']:
        result[task] = {}
        for role in ('train','screen','replication','preflight'):
            rows = [pool.pop() for _ in range(config[role+'_questions'])]
            result[task][role] = [pair if rng.randrange(2) else pair[::-1] for pair in rows]
    return result
