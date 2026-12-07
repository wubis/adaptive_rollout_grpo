"""MATH algebra development population and boxed symbolic grading."""

import hashlib
import re
from functools import lru_cache

DATA = "EleutherAI/hendrycks_math"
REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"
MODEL_REV = "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"


def final_box(text):
    starts = list(re.finditer(r"\\boxed\s*\{", text))
    if starts:
        start = starts[-1].end()
        depth = 1
        for i in range(start, len(text)):
            if i and text[i - 1] == "\\":
                continue
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return text[start:i]


@lru_cache(maxsize=4096)
def parse_box(box):
    from math_verify import LatexExtractionConfig, parse

    return (
        parse(
            "$" + box + "$",
            extraction_config=[LatexExtractionConfig()],
            fallback_mode="no_fallback",
        )
        if box
        else []
    )


def grade(gold, text):
    from math_verify import verify

    target = parse_box(gold)
    if not target:
        raise ValueError(f"Unparseable MATH reference {gold!r}")
    prediction = parse_box(final_box(text))
    return int(bool(prediction and verify(target, prediction))), not prediction


def population(revision=REV):
    import pandas as pd

    url = f"https://huggingface.co/datasets/{DATA}/resolve/{revision}/algebra/train-00000-of-00001.parquet"
    unique = {}
    for row in pd.read_parquet(url).itertuples():
        if row.level not in ("Level 4", "Level 5"):
            continue
        q = " ".join(row.problem.split())
        key = hashlib.sha256(q.encode()).hexdigest()
        gold = final_box(row.solution)
        if not parse_box(gold):
            continue
        if key in unique and unique[key][2] != gold:
            raise ValueError("Conflicting references")
        unique[key] = (key, q, gold, row.solution)
    return [unique[k] for k in sorted(unique)]
