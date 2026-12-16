"""Offline regression checks for strict and final-answer reward extraction."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from rewards import compute_score, extract_answer

CASES = [
    ('Therefore, the total amount of money that they spend at the restaurant is **$108**.', '108', 1),
    ('Given that the tank is one third full initially and then adds 16 more gallons,', '24', 0),
    ('Thus, the number of apples Tom has is:\n\\[ \\boxed{18} \\]', '18', 1),
    ('Thus, the total number of animals John has is \\boxed{114}.', '114', 1),
    ('So, it took Ana 79 minutes to charge both her tablet and phone.', '66', 0),
    ('So, the total amount Darla pays is $1350.', '1350', 1),
    ('Therefore, the final answer is:\n\\[\n\\boxed{1350}\n\\]', '1350', 1),
    ('So, the total length of the tape is 40 minutes.', '40', 1),
    ('#### 1,350', '1350', 1),
    ('So, 3 + 5 = 8.', '8', 0),
    ('The text says 42 is an intermediate number.', '42', 0),
    ('\\boxed{42} more details and another value 3', '42', 0),
    ('The answer is 42.', '42', 1),
]
class RewardRegressionTests(unittest.TestCase):
    def test_final_answers(self):
        for out, gold, expected in CASES:
            with self.subTest(output=out):
                self.assertEqual(compute_score('openai/gsm8k', out, gold), expected)
