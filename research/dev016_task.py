"""Frozen one-action arithmetic control. Only canonical digit tokens earn credit."""
import random

TEMPLATE = ("Write just the units digit of the sum.\n"
            "23 + 48 -> 1\n56 + 27 -> 3\n{a} + {b} -> ")
DEMOS = {(23, 48), (27, 56)}


def splits(spec):
    rng = random.Random(spec['split_seed'])
    pairs = [(a,b) for a in range(10,100) for b in range(a+1,100) if (a,b) not in DEMOS]
    rng.shuffle(pairs)
    result = {}
    cursor = 0
    for role in ('train', 'screen', 'replication', 'preflight'):
        rows = []
        count = spec[role+'_questions']
        for a,b in pairs[cursor:cursor+count]:
            if rng.randrange(2):
                a,b = b,a
            rows.append((a,b))
        if len(rows) != count:
            raise ValueError('Insufficient distinct operand pairs')
        result[role] = rows
        cursor += count
    return result


def digit_tokens(tokenizer):
    digits = []
    for value in range(10):
        ids = tokenizer.encode(str(value), add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids) != str(value):
            raise ValueError('Expected one canonical token per digit')
        digits.append(ids[0])
    return digits


def reference(row, digits):
    a,b = row
    return digits[(a+b)%10]
