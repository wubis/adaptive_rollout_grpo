"""GSM8K exact numerical final-answer scorer. No expression evaluation."""
import re
from fractions import Fraction

MARKER = re.compile(r"\\boxed\s*\{|####\s*|(?:final answer|answer is)\s*[:=]?\s*", re.I)
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"


def numeric(text):
    text = text.strip().strip("$").strip().replace("−", "-")
    latex = re.fullmatch(r"([+-]?)\\(?:d?frac|tfrac)\s*\{([+-]?\d+)\}\s*\{(\d+)\}", text)
    if latex:
        sign, top, bottom = latex.groups()
        text = f"{int(top) * (-1 if sign == '-' else 1)}/{bottom}"
    if len(text) > 128 or not re.fullmatch(rf"{NUMBER}(?:\s*/\s*{NUMBER})?", text):
        return None
    try:
        parts = [Fraction(v.strip().replace(",", "")) for v in text.split("/")]
        return parts[0] if len(parts) == 1 else parts[0] / parts[1]
    except (ValueError, ZeroDivisionError):
        return None


def extract(response, truncated=False):
    markers = list(MARKER.finditer(response))
    if not markers:
        return None
    last = markers[-1]
    tail = response[last.end():]
    if last.group().startswith("\\"):
        depth = 1
        for i, ch in enumerate(tail):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                return numeric(tail[:i])
        return None
    if truncated and "\n" not in tail and not tail.endswith((".", "!")):
        return None
    lines = tail.splitlines()
    return numeric(lines[0].strip().removesuffix(".") if lines else "")


def reward(text, gold, truncated=False):
    answer = numeric(gold)
    if answer is None:
        raise ValueError("Invalid numerical gold")
    return int(extract(text, truncated) == answer)
