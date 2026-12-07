"""GSM8K exact numerical final-answer scorer. No expression evaluation."""

import re
from fractions import Fraction

MARKER = re.compile(
    r"\\boxed\s*\{|####\s*|(?:final answer(?:\s+is)?|answer is)\s*[:=]?\s*", re.I
)
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"


def numeric(text):
    text = text.replace(r"\,", "").strip().strip("$").strip().replace("−", "-")
    latex = re.fullmatch(
        r"([+-]?)\\(?:d?frac|tfrac)\s*\{([+-]?\d+)\}\s*\{(\d+)\}", text
    )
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


def boxed_number(value, problem):
    direct = numeric(value)
    if direct is not None:
        return direct
    # Accept an explicit physical or counting unit only when the question
    # uses that unit. Aliases are dimension-specific and never rescale values.
    match = re.fullmatch(
        rf"\s*({NUMBER})\s*(?:\\text\{{([^{{}}]+)\}}|([a-zA-Z]+))\s*", value
    )
    if not match:
        return None
    unit = (match[2] or match[3]).strip().lower()
    families = (
        {"feet", "foot", "ft"},
        {"minutes", "minute", "min"},
        {"dollars", "dollar"},
        {"hours", "hour", "hr"},
    )
    aliases = next((group for group in families if unit in group), {unit})
    if any(re.search(rf"\b{re.escape(word)}\b", problem, re.I) for word in aliases):
        return numeric(match[1])
    return None


def extract(response, truncated=False, problem=""):
    boundary = re.search(
        r"(?im)^\s*(?:problem|question|exercise|human|user)\s*:", response
    )
    # Base models sometimes start a new word problem without a heading.
    # Only a new paragraph posing its own question can end the solution here.
    prompt_switch = re.search(
        r"\n[ \t]*\n(?=[^\n]{8,600}\?)(?!\s*(?:so|therefore|how do we|what do we)\b)",
        response,
        re.I,
    )
    new_instruction = re.search(
        r"\n\s*\n(?:translate|simplify|evaluate|solve|find|prove|construct)\b[^\n]*(?:\.|:|\?)",
        response,
        re.I,
    )
    if new_instruction and (
        boundary is None or new_instruction.start() < boundary.start()
    ):
        boundary = new_instruction
    if prompt_switch and (boundary is None or prompt_switch.start() < boundary.start()):
        boundary = prompt_switch
    if boundary:
        response = response[: boundary.start()]
        truncated = False
    response = re.split(r"(?i)solve the problem and put the final answer", response)[0]
    markers = list(MARKER.finditer(response))
    if not markers:
        # Accept a completed terminal equality. Require an explicit right-hand
        # side and exclude alternatives or unfinished arithmetic after the value.
        tail = response.strip().replace(r"\)", "").replace(r"\]", "")
        if truncated and not tail.endswith((".", "!")):
            return None
        match = re.search(
            rf"=\s*({NUMBER})\s*(?:[A-Za-z]+(?: [A-Za-z]+){{0,8}})?[.!]?$", tail
        )
        if match and not re.search(
            r"\b(?:or|if|unless|minus|plus|times|divided)\b", match[0], re.I
        ):
            return numeric(match[1])
        # A conclusion may repeat the requested scalar in prose after an equation.
        # Require exactly one numerical candidate and a conclusion cue.
        conclusion = re.search(
            r"(?:^|[.!?]\s+|\n)\s*(?:so,|therefore,|thus,|hence,)\s*([^\n!?]+)[.!]\s*$",
            tail,
            re.I,
        )
        if conclusion:
            sentence = conclusion[1]
            values = re.findall(NUMBER, sentence)
            if len(values) == 1 and not re.search(
                r"\b(?:if|or|about|at least|at most)\b", sentence, re.I
            ):
                return numeric(values[0])
        return None
    last = markers[-1]
    tail = response[last.end() :]
    if last.group().startswith("\\"):
        depth = 1
        for i, ch in enumerate(tail):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                return boxed_number(tail[:i], problem)
        return None
    if truncated and "\n" not in tail and not tail.endswith((".", "!")):
        return None
    lines = tail.splitlines()
    return numeric(lines[0].strip().removesuffix(".") if lines else "")


def reward(text, gold, truncated=False, problem=""):
    answer = numeric(gold)
    if answer is None:
        raise ValueError("Invalid numerical gold")
    return int(extract(text, truncated, problem) == answer)
