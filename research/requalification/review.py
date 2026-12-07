"""Compare locked semantic readings to both registered and default extraction."""

import argparse
import json
from pathlib import Path

from math_verify import parse, verify

from research.requalification.caps import read_log


def compare(rows, caps, readings):
    matched = []
    for r in rows:
        if r["draw"] > 1:
            continue
        key = r["key"]
        answer = readings[key[:6]][r["draw"]]
        gold = int(r["gold"].replace(",", ""))
        semantic = answer == gold
        labels = next(
            x["question_rewards"][key]
            for x in caps
            if x["cap"] == 1024 and x["sampled"] == bool(r["draw"])
        )
        first = labels[0]
        default = verify(
            parse(str(gold)), parse(r["prefixes"]["1024"], fallback_mode="no_fallback")
        )
        matched.append(
            dict(
                key=key,
                draw=r["draw"],
                gold=gold,
                read_answer=answer,
                semantic=semantic,
                registered=first,
                default_math_verify=bool(default),
            )
        )
    return matched


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("caps", type=Path)
    p.add_argument("condition", choices=["base", "instruct"])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    obs = json.loads(Path(__file__).with_name("review.json").read_text())[a.condition]
    result = compare(read_log(a.log), json.loads(a.caps.read_text()), obs)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
