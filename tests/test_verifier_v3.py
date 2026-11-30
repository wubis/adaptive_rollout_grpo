"""Synthetic extraction contracts, not copied model responses or efficacy data."""

import inspect
import unittest

from verifier import parse_answer
from verifier_v3 import extract_answer, grade_answer


class OriginalTaskExtractionTests(unittest.TestCase):
    def check(self, problem, text, answer, truncated=False):
        self.assertEqual(extract_answer(text, problem, truncated=truncated)[0], answer)

    def test_explicit_requested_assignments(self):
        self.check("At what $t$ is the ball first at 20 feet?",
                   r"We choose the smaller value, which is $t = \frac{1}{4} = 0.25$ seconds.", "0.25", True)
        self.check("Find all values of $r$.", r"Thus $r=2$.", "2")
        self.check("Find $b$.", r"The answer is $b=2$. Thus $b=3$.", "3")
        self.check("Find the number.", "The answer is therefore 21, after combining the terms.", "21", True)
        self.check("At what $t$? Round to the nearest tenth.",
                   r"The first time is at $t \approx 0.3$ seconds.", "0.3")

    def test_units_match_requested_quantity(self):
        self.check("How many minutes does the trip take?",
                   "The first leg takes 3 minutes. Therefore, it takes 18 minutes to arrive.", "18")
        self.check("How many hours does the trip take?", "Therefore, it takes 18 minutes.", None)
        self.check("How many minutes does the trip take?", "The starting rate is 3 minutes per mile.", None)
        self.check("How many minutes does the trip take?", "Therefore, if the rate doubled it would take 9 minutes.", None)

    def test_requested_zero_is_explicit_not_derived(self):
        self.check("How many $y$-intercepts are there?", r"The graph has no $y$-intercepts. Rechecking: $D=-9", "0", True)
        self.check("How many $y$-intercepts are there?", r"The graph has no $x$-intercepts.", None)
        self.check("How many $y$-intercepts are there?", "If the graph has no y-intercepts, stop.", None)
        self.check("How many $y$-intercepts are there?", r"The discriminant is $-9$.", None)

    def test_final_simplification_not_component(self):
        self.check(r"Simplify $(2z)(3z^2)$.", r"Combining the factors: \[6\times z^3=6z^3\]", "6z^3", True)
        self.check(r"Simplify $(2z)(3z^2)$.", r"The coefficient is $6$. Next multiply", None, True)
        self.check(r"Simplify $(2z)(3z^2)$.", r"\[6w^3\]", None)
        self.check(r"Simplify $(2z)(3z^2)$.", "Combining:\n\\[\n6z^3\n\\]\n", "6z^3", True)

    def test_unmarked_foreign_task_after_conclusion(self):
        self.check("Find the least integer.", r"The answer is \boxed{-4}." +
                   "\n\nGiven a matrix $M$, I need to:\nFind its determinant.\n" + r"\boxed{99}", "-4", True)
        self.check("How many minutes does the trip take?", "Therefore, it takes 18 minutes.\n\n" +
                   "Rectangle R has width 3. What is its area?\n" + r"\boxed{21}", "18")

    def test_no_reentry_after_explicit_new_task(self):
        self.check("Find $b$.", r"\boxed{}" + "\nProblem: Find $c$.\nAssistant: " + r"Thus $b=3$.", None)
        self.check("Find $b$.", "## Problem\nFind $c$.\nAssistant: Thus $b=3$.", None)

    def test_verification_outline_and_correction_remain_in_scope(self):
        for continuation in (
            "\n\nLet's verify the answer. Therefore $b=4$.",
            "\n\n1. Simplify the expression:\nTherefore $b=4$.",
            "\n\nGiven the same equation, we check by substitution. Therefore $b=4$.",
            "\n\nGiven the same equation, find the value by substitution. Therefore $b=4$.",
        ):
            with self.subTest(continuation=continuation):
                self.check("Find $b$.", r"\boxed{3}." + continuation, "4")

    def test_completed_answer_survives_incomplete_derivation(self):
        self.check("Find $b$.", r"\boxed{3}. Rechecking: $b=", "3", True)
        self.check("Find $b$.", r"\boxed{3}. The previous answer is wrong. Rechecking: $b=", None, True)
        self.check("Find $b$.", r"\boxed{3}. The previous answer is wrong. Thus $b=4$.", "4")

    def test_no_unselected_roots_or_conflicting_alternatives(self):
        for text in (r"$t_1=0.25$, $t_2=2.75$. Choose the smaller value.",
                     r"Thus $t=0.25$ or $t=2.75$.", r"Thus \boxed{0.25} or \boxed{2.75}."):
            with self.subTest(text=text):
                self.check("At what $t$ is the ball first at 20 feet?", text, None, True)
        self.check("Find the total number of pieces.", r"A diagram: $1\boxed{3}2$, $2\boxed{5}3$.", None)
        self.check("Find $b$.", r"Thus if $b=3$", None, True)

    def test_incomplete_payloads_and_bare_tails(self):
        for text in (r"Thus $b=3", r"Thus \(b=3", "Thus b=3", r"\boxed{\frac{3}{", r"Thus $b=3."):
            with self.subTest(text=text):
                self.check("Find $b$.", text, None, True)
        self.check("Find $b$.", r"$$\boxed{3}", "3", True)

    def test_gold_cannot_change_extraction(self):
        self.assertNotIn("gold", inspect.signature(extract_answer).parameters)
        text = r"Thus $b=3$."
        a = grade_answer(text, "Find $b$.", parse_answer("3"))
        b = grade_answer(text, "Find $b$.", parse_answer("8"))
        self.assertEqual((a.answer, b.answer), ("3", "3"))
        self.assertEqual((a.reward, b.reward), (1, 0))


if __name__ == "__main__":
    unittest.main()
