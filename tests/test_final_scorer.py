import unittest

from research.final_project.scorer import reward


class ScorerTests(unittest.TestCase):
    def test_equivalent(self):
        for text in (
            r"\boxed{ -1,250 }",
            r"\boxed{\frac{-2500}{2}}",
            "#### −1.25e3",
            "Answer is -1250.00.",
        ):
            with self.subTest(text=text):
                self.assertEqual(reward(text, "-1250"), 1)

    def test_boundary(self):
        for text in (
            r"\boxed{12",
            r"\boxed{120}",
            r"\boxed{1/0}",
            "12",
            "#### 12 or 20",
            r"\boxed{12} then \boxed{3}",
        ):
            self.assertEqual(reward(text, "12"), 0)
        self.assertEqual(reward("#### 12", "12", True), 0)
        self.assertEqual(reward(r"\boxed{12}", "12", True), 1)

    def test_terminal_equations_and_prompt_boundary(self):
        self.assertEqual(reward("Solving gives x = 128 / 16 = 8 crayons.", "8"), 1)
        self.assertEqual(
            reward(
                r"Total \(1000 + 1000 + 150 + 25 = 2175\) buildings in total for the project.",
                "2175",
            ),
            1,
        )
        self.assertEqual(reward("x = 8 or 9.", "8"), 0)
        self.assertEqual(reward("x = 8 times two.", "8"), 0)
        self.assertEqual(
            reward("No answer.\nProblem: another exercise\n" + r"\boxed{8}", "8"), 0
        )
        self.assertEqual(reward("Final answer is 8.", "8"), 1)

    def test_new_unmarked_problem_and_prose(self):
        self.assertEqual(
            reward(
                "She will have 160 - 140 = 20 quarters left.\n\nTim has coins. How many of each?\n18 nickels",
                "20",
                True,
            ),
            1,
        )
        self.assertEqual(
            reward(
                "So, the second person read on average 180 pages each day of break.\n\nProblem: A new question",
                "180",
                True,
            ),
            1,
        )
        self.assertEqual(reward("Therefore, there are 3 or 5 animals.", "5"), 0)

    def test_explicit_dimension_and_followup_instruction(self):
        for box in (r"\boxed{42 feet}", r"\boxed{42ft}", r"\boxed{42\text{ feet}}"):
            self.assertEqual(
                reward(box, "42", problem="Matt climbs 6 feet per minute."), 1
            )
        self.assertEqual(
            reward(
                r"\boxed{42 meters}", "42", problem="Matt climbs 6 feet per minute."
            ),
            0,
        )
        self.assertEqual(
            reward(
                "Total = 256 units.\n\nTranslate the given phrase into an equation.\n52",
                "256",
            ),
            1,
        )
