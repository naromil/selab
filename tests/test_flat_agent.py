"""Model-free tests: flat retrieval and the agent loop, with a scripted LLM."""

import unittest

import numpy as np

from setree.agent import parse_action, run_episode
from setree.flat import estimate_tokens, flat_topk, pack
from setree.locomo import Conversation

ITEMS = ["a" * 40, "b" * 40, "c" * 40]  # 10 tokens each
EMBS = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])


class ScriptedLlm:
    def __init__(self, *replies: str):
        self.replies = list(replies)

    def complete(self, prompt: str, max_tokens: int) -> str:
        return self.replies.pop(0)


class FixedEmbedder:
    def embed_one(self, text: str) -> np.ndarray:
        return np.array([0.0, 1.0])


class FlatTest(unittest.TestCase):
    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 1)
        self.assertEqual(estimate_tokens("a" * 40), 10)

    def test_topk_orders_by_similarity_within_budget(self):
        self.assertEqual(flat_topk(EMBS, ITEMS, np.array([1.0, 0.0]), 20), [0, 1])

    def test_pack_skips_what_does_not_fit(self):
        self.assertEqual(pack(["a" * 400, "b" * 40], [0, 1], 20), [1])


class AgentTest(unittest.TestCase):
    def test_parse_action(self):
        self.assertEqual(parse_action("thinking\nSEARCH: red car"), ("SEARCH", "red car"))
        self.assertEqual(parse_action("ANSWER: Paris"), ("ANSWER", "Paris"))
        self.assertEqual(parse_action("just Paris"), ("ANSWER", "just Paris"))

    def _episode(self, *replies: str, steps: int = 3) -> dict:
        conv = Conversation("c", ITEMS, {"D1:1": 2}, [])
        qa = {"question": "q?", "answer": "Paris", "category": 4, "evidence": ["D1:1"]}
        ctx = {
            "llm": ScriptedLlm(*replies),
            "embedder": FixedEmbedder(),
            "budget": 10,
            "steps": steps,
            "item_embs": EMBS,
        }
        return run_episode(conv, qa, np.array([1.0, 0.0]), ctx)

    def test_search_reveals_evidence_then_answer_scores(self):
        row = self._episode("SEARCH c", "ANSWER: Paris")
        self.assertEqual(row["score"], 1.0)
        self.assertEqual(row["followups"], 1)
        self.assertTrue(row["evidence_seen"])
        self.assertEqual(row["tokens"], 2 * estimate_tokens("[id=0] " + "a" * 40))

    def test_out_of_steps_uses_the_raw_reply(self):
        row = self._episode("SEARCH Paris", steps=0)
        self.assertEqual(row["answer"], "SEARCH Paris")


if __name__ == "__main__":
    unittest.main()
