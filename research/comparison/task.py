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


GSM = "openai/grade-school-math"
GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
GENERAL = "Qwen/Qwen2.5-1.5B-Instruct"
GENERAL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def population(revision=REV, dataset=DATA):
    if dataset == GSM:
        import json
        from pathlib import Path
        from urllib.request import urlopen

        root = Path(__file__).resolve().parents[1] / "requalification"
        excluded = set()
        for filename in ("hard_panel.json", "validation_split.json"):
            manifest = json.loads((root / filename).read_text())
            for field in ("training", "excluded", "validation"):
                excluded.update(manifest.get(field, []))
        url = f"https://raw.githubusercontent.com/openai/grade-school-math/{revision}/grade_school_math/data/train.jsonl"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if (
            hashlib.sha256(data).hexdigest()
            != "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
        ):
            raise ValueError("GSM8K data identity mismatch")
        unique = {}
        for line in data.splitlines():
            row = json.loads(line)
            q = " ".join(row["question"].split())
            key = hashlib.sha256(q.encode()).hexdigest()
            if key in excluded or row["answer"].count("<<") < 4:
                continue
            gold = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            if key in unique and unique[key][2] != gold:
                raise ValueError("Conflicting GSM8K reference")
            unique[key] = (key, q, gold, row["answer"])
        return [unique[k] for k in sorted(unique)]
    if dataset != DATA:
        raise ValueError("Unknown population")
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


def grade_gsm(gold, text):
    """Grade a boxed submission or a single scalar in the closing statement."""
    from research.final_project.scorer import NUMBER, numeric

    if r"\boxed" in text:
        return grade(gold, text)
    lines = text.strip().splitlines()
    if not lines:
        return 0, True
    conclusion = re.split(r"(?i)\b(?:final answer|answer is)\s*:?\s*", lines[-1])[-1]
    rhs = conclusion.rsplit("=", 1)[-1]
    values = re.findall(rf"{NUMBER}(?:\s*/\s*{NUMBER})?", rhs)
    if len(values) != 1:
        return 0, True
    value = numeric(values[0])
    return int(value is not None and value == numeric(gold)), value is None
