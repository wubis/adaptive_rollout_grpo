"""Experimental original-task extraction; historical scorers stay unchanged."""

import re

from verifier import (
    BOX, BOX_PLACEHOLDER, NEW_PROBLEM, POLYNOMIAL, SCALAR,
    Grade, _box_contents, _grade, parse_answer,
)
from verifier_v2 import CONCLUSION, TASK, complete_value, explicit_candidates
from verifier_v2 import requested_variable as v2_requested_variable


VERSION = "final-answer-v3"
MATH = re.compile(
    r"\$\$(?P<display>[^$]+)\$\$|\$(?P<inline>[^$\n]+)\$"
    r"|\\\((?P<parens>[^\n]+?)\\\)|\\\[(?P<brackets>[\s\S]+?)\\\]",
)
HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+(?:Problem|Question|Exercise)[ \t]*(?:\d+)?[ \t]*:?\s*$", re.I | re.M)
TARGET = re.compile(
    r"(?:\bat what|\bfind (?:all )?values? of)\s+"
    r"(?:\$(?P<dollar>[a-zA-Z])\$|\\\((?P<parens>[a-zA-Z])\\\))", re.I,
)
PARAGRAPH = re.compile(r"\n[ \t]*\n(?P<body>[^\n]+)")
GIVEN = re.compile(r"^(?:Given|Suppose|Consider|Let)\b", re.I)
REQUEST = re.compile(r"\b(?:find|compute|calculate|determine|prove|what|which|how many|I need to)\b", re.I)
ANSWER_CONTEXT = re.compile(
    r"\b(?:therefore|thus|hence|so|finally|answer|which is|we (?:choose|consider)|smaller value|first time)\b", re.I,
)
RETRACTION = re.compile(
    r"\b(?:(?:previous|earlier|that|this) (?:answer|result) (?:is|was) "
    r"(?:wrong|incorrect|not (?:correct|final))|I retract|we must reconsider)\b", re.I,
)
ALTERNATIVE = re.compile(r"^\s*(?:[,;]?\s*or\b|(?:[,;]?\s*)?(?:is )?not (?:correct|final)\b)", re.I)


def requested_variable(problem):
    matches = list(TARGET.finditer(problem))
    return (matches[-1]["dollar"] or matches[-1]["parens"]) if matches else v2_requested_variable(problem)


def _plain_math(text):
    return re.sub(r"\$|\\[()[\]]", "", text)


def _clause_prefix(text, position):
    # Keep decimal points out of the sentence-boundary decision.
    starts = [m.end() for m in re.finditer(r"\n|[.!?](?!\d)", text[:position])]
    return text[starts[-1] if starts else 0:position]


def _candidates(solution, problem, truncated):
    candidates = explicit_candidates(solution, problem, truncated)
    spans = list(MATH.finditer(solution))
    variable = requested_variable(problem)
    for match in spans:
        payload = match[match.lastgroup].strip()
        suffix = solution[match.end():].strip()
        prefix = _clause_prefix(solution, match.start())
        relation = r"(?:=|\\approx)" if re.search(r"\b(?:round|rounded|decimal)\b", problem, re.I) else "="
        assignment = re.fullmatch(rf"{re.escape(variable)}\s*{relation}\s*(.+)", payload) if variable else None
        answer = complete_value(assignment[1]) if assignment else None
        terminal = suffix in ("", ".", "!")
        if answer and not re.search(r"\bor\s*$", prefix, re.I) and (
            terminal or ANSWER_CONTEXT.search(prefix)
        ):
            candidates.append((match.start(), answer, "assignment"))

    # Explicit labels can have a connecting adverb or a comma before commentary.
    label = re.compile(rf"\b(?:the|our|my) (?:final )?answer is\s+(?:therefore\s+)?(?P<value>{SCALAR})(?=\s*[,;.!](?!\d))", re.I)
    for match in label.finditer(solution):
        candidates.append((match.start("value"), match["value"], "explicit"))

    # Unit prose is accepted only for the quantity explicitly requested.
    unit = re.search(r"\bhow many\s+(minutes?|seconds?|hours?|miles?|feet|inches|meters?)\b", problem, re.I)
    if unit:
        word = unit[1].rstrip("s") if unit[1].lower() != "feet" else "feet"
        quantity = re.compile(rf"(?P<value>{SCALAR})\s+{re.escape(word)}s?\b", re.I)
        for match in quantity.finditer(solution):
            prefix = _clause_prefix(solution, match.start())
            if CONCLUSION.search(prefix) and not re.search(r"\b(?:if|assuming|suppose|or)\b", prefix, re.I):
                candidates.append((match.start(), match["value"], "unit_quantity"))

    if re.search(r"\barea\b", problem, re.I):
        area = re.compile(rf"\b(?:the\s+)?(?:(?:maximal|maximum|optimal|total)\s+)?area\s+is\s+(?P<value>{SCALAR})\s+square\s+(?:feet|inches|meters?)\b", re.I)
        for match in area.finditer(solution):
            if CONCLUSION.search(_clause_prefix(solution, match.start())):
                candidates.append((match.start("value"), match["value"], "area_quantity"))

    if re.search(r"\bhow many\s+[xy]-intercepts?\b", _plain_math(problem), re.I):
        axis = re.search(r"\bhow many\s+([xy])-", _plain_math(problem), re.I)[1]
        no_intercepts = re.compile(rf"\b(?:has|have|with|there (?:is|are))\s+no\s+{axis}-intercepts?\b", re.I)
        # Offsets must remain relative to the original string, so normalize only the match surface.
        surface = re.compile(rf"\b(?:has|have|with|there (?:is|are))\s+no\s+(?:\$|\\\()?{axis}(?:\$|\\\))?-intercepts?\b", re.I)
        for match in surface.finditer(solution):
            prefix = _clause_prefix(solution, match.start())
            if no_intercepts.fullmatch(_plain_math(match[0])) and not re.search(r"\b(?:if|when|assuming|suppose)\b", prefix, re.I):
                candidates.append((match.start(), "0", "zero_quantity"))

    if re.match(r"\s*(?:simplify|expand)\b", problem, re.I) and spans:
        match = spans[-1]
        if solution[match.end():].strip() in ("", ".", "!"):
            answer = match[match.lastgroup].rsplit("=", 1)[-1].strip()
            variables = set(re.findall(r"[a-zA-Z]", answer))
            original_variables = set("".join(
                re.sub(r"\\[a-zA-Z]+", "", m[m.lastgroup]) for m in MATH.finditer(problem)
            )) & set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
            if POLYNOMIAL.fullmatch(answer) and variables and variables <= original_variables:
                candidates.append((match.start(), answer, "simplified_expression"))

    for box in BOX.finditer(solution):
        answer = _box_contents(solution, box.end())
        if answer and not BOX_PLACEHOLDER.fullmatch(answer) and parse_answer(answer):
            candidates.append((box.start(), answer, "boxed"))

    filtered = []
    for position, answer, source in candidates:
        # Locate the whole closed candidate before checking adjacent alternatives.
        span = next((m for m in spans if m.start() <= position < m.end()), None)
        end = span.end() if span else position + len(answer)
        if source == "boxed":
            box = BOX.match(solution, position)
            end = box.end() + len(answer) + 1
            if span and (re.search(r"\d\s*$", solution[span.start():position]) or re.match(r"\s*\d", solution[end:span.end()])):
                continue
        assignment_prefix = rf"(?:{re.escape(variable)}\s*=\s*)?" if variable else ""
        if truncated and span is None and source in ("assignment", "explicit") and re.fullmatch(
            rf"{assignment_prefix}{re.escape(answer)}\s*", solution[position:]
        ):
            continue
        prefix = _clause_prefix(solution, position)
        conditional = source != "boxed" and re.search(r"\b(?:if|assuming|suppose)\b", prefix, re.I)
        if not conditional and not re.search(r"\bor\s*$", prefix, re.I) and not ALTERNATIVE.match(solution[end:]):
            filtered.append((position, answer, source))
    return filtered


def _original_solution(text, problem, truncated):
    boundaries = [m for m in (NEW_PROBLEM.search(text), HEADING.search(text)) if m]
    boundary = min(boundaries, key=lambda m: m.start()) if boundaries else None
    solution = text[:boundary.start()] if boundary else text
    cut_off = truncated and boundary is None
    # New commands are ambiguous until an original answer has been completed.
    for paragraph in PARAGRAPH.finditer(solution):
        body = paragraph["body"].strip()
        command = TASK.match(solution, paragraph.start())
        outline = re.match(r"\d+[.)]", body) and not re.search(r"\$|\\\(|=|\banother\b", body)
        new_question = "?" in body and not re.match(r"(?:Let's|Let us|To |Since |If |Now )", body)
        given_task = (GIVEN.match(body) and REQUEST.search(body) and
                      not re.search(r"\b(?:same|check|verify|substitution)\b", body, re.I))
        if not (command or new_question or given_task) or (body.endswith(":") and not given_task) or outline:
            continue
        if _candidates(solution[:paragraph.start()], problem, False):
            return solution[:paragraph.start()], False
    return solution, cut_off


def extract_answer(text, problem, *, truncated=False):
    solution, cut_off = _original_solution(text, problem, truncated)
    candidates = _candidates(solution, problem, cut_off)
    if not candidates:
        return None, None
    position, answer, source = max(candidates, key=lambda item: item[0])
    if RETRACTION.search(solution[position:]):
        return None, None
    return answer, source


def grade_answer(text, problem, gold, *, truncated=False):
    answer, source = extract_answer(text, problem, truncated=truncated)
    return _grade(answer, source, parse_answer(answer), gold) if answer else Grade(0, "unparseable")
