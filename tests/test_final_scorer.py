import unittest

from research.final_project.scorer import reward


class ScorerTests(unittest.TestCase):
    def test_equivalent(self):
        for text in (r"\boxed{ -1,250 }", r"\boxed{\frac{-2500}{2}}", "#### −1.25e3", "Answer is -1250.00."):
            with self.subTest(text=text):
                self.assertEqual(reward(text, "-1250"), 1)

    def test_boundary(self):
        for text in (r"\boxed{12", r"\boxed{120}", r"\boxed{1/0}", "12", "#### 12 or 20", r"\boxed{12} then \boxed{3}"):
            self.assertEqual(reward(text, "12"), 0)
        self.assertEqual(reward("#### 12", "12", True), 0)
        self.assertEqual(reward(r"\boxed{12}", "12", True), 1)

    def test_terminal_equations_and_prompt_boundary(self):
        self.assertEqual(reward("Solving gives x = 128 / 16 = 8 crayons.", "8"), 1)
        self.assertEqual(reward(r"Total \(1000 + 1000 + 150 + 25 = 2175\) buildings in total for the project.", "2175"), 1)
        self.assertEqual(reward("x = 8 or 9.", "8"), 0)
        self.assertEqual(reward("x = 8 times two.", "8"), 0)
        self.assertEqual(reward("No answer.\nProblem: another exercise\n" + r"\boxed{8}", "8"), 0)
        self.assertEqual(reward("Final answer is 8.", "8"), 1)
