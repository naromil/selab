import unittest

from setree import porter
from setree.locomo_score import f1_multi, f1_score, normalize_answer, score_generation


class LocomoScoreTest(unittest.TestCase):
    def test_stemmer_matches_nltk_vectors(self):
        self.assertTrue(porter.self_test())

    def test_normalize(self):
        self.assertEqual(normalize_answer("Hello, World!"), "hello world")
        self.assertEqual(normalize_answer("The cat and the dog."), "cat dog")

    def test_f1(self):
        self.assertEqual(f1_score("cats", "cat"), 1.0)
        self.assertEqual(f1_score("totally different", "cat"), 0.0)
        self.assertGreater(f1_multi("a, b", "a; b"), 0.99)

    def test_score_by_category(self):
        refusal = "I'm sorry, but there is no information available"
        self.assertEqual(score_generation({"category": 5, "answer": None}, refusal)["score"], 1.0)
        self.assertEqual(score_generation({"category": 5, "answer": None}, "self-care")["score"], 0.0)
        self.assertAlmostEqual(score_generation({"category": 2, "answer": "Paris"}, "She went to Paris")["f1"], 0.4)
        self.assertEqual(score_generation({"category": 3, "answer": "Paris; because"}, "Paris")["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
