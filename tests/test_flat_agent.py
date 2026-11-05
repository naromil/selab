"""Model-free tests: flat retrieval and the agent loop, with a scripted LLM."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from selab.agent import run_episode
from selab.flat import estimate_tokens, flat_topk, pack
from selab.locomo import Conversation
from selab.replies import parse_action

ITEMS = ["a" * 40, "b" * 40, "c" * 40]  # 10 tokens each
EMBS = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])


class ScriptedLlm:
    def __init__(self, *replies: str):
        self.replies = list(replies)

    def complete(self, prompt: str, max_tokens: int) -> str:
        return self.replies.pop(0)


class KeywordEmbedder:
    """Lines and queries about Paris point one way, everything else the other."""

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] if "paris" in t.lower() else [0.0, 1.0] for t in texts])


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
        self.assertEqual(parse_action("thinking\nSEARCH: red car"), ("SEARCH", "red car", True))
        self.assertEqual(parse_action("ANSWER: Paris"), ("ANSWER", "Paris", True))
        self.assertEqual(parse_action("just Paris"), ("ANSWER", "just Paris", False))

    def _episode(self, *replies: str, steps: int = 3) -> dict:
        conv = Conversation("c", ["Ann moved to Paris"], {"D1:1": 0}, [])
        qa = {"question": "Where did Ann go?", "answer": "Paris", "category": 4, "evidence": ["D1:1"]}
        with tempfile.TemporaryDirectory() as memory:
            (Path(memory) / "notes.txt").write_text("Ann moved to Paris\nBob likes tea\n")
            ctx = {
                "llm": ScriptedLlm(*replies),
                "embedder": KeywordEmbedder(),
                "budget": 10,
                "steps": steps,
                "memory_dir": Path(memory),
            }
            return run_episode(conv, qa, ctx)

    def test_search_reads_the_agents_memory_then_answer_scores(self):
        row = self._episode("SEARCH paris", "ANSWER: Paris")
        self.assertEqual(row["score"], 1.0)
        self.assertEqual(row["followups"], 1)
        self.assertTrue(row["evidence_seen"])

    def test_out_of_steps_uses_the_raw_reply(self):
        row = self._episode("SEARCH Paris", steps=0)
        self.assertEqual(row["answer"], "SEARCH Paris")


if __name__ == "__main__":
    unittest.main()
