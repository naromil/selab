"""Model-free tests of the tool set: parsing, the bash tools in the real sandbox, and the ledger."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from selab import ledger
from selab.agent import parse_action, run_episode
from selab.locomo import Conversation
from selab.tools import TOOLS, resolve, tool_set_name

HAS_BWRAP = shutil.which("bwrap") is not None
ITEMS = ["[1 May, 2023] Ann: I moved to Paris last spring.", "[1 May, 2023] Bob: Nice, I love the Seine."]


class ScriptedLlm:
    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str, max_tokens: int) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


class ParseTest(unittest.TestCase):
    def test_verbs_follow_the_tool_set(self):
        tools = resolve("grep,read")
        self.assertEqual(parse_action("GREP: paris", tools), ("GREP", "paris"))
        self.assertEqual(parse_action("`READ turns.txt 1 5`", tools), ("READ", "turns.txt 1 5"))
        self.assertEqual(parse_action("SEARCH paris", tools), ("ANSWER", "SEARCH paris"))  # not in the set

    def test_multiline_arguments_keep_their_lines(self):
        tools = resolve("write,bash")
        verb, arg = parse_action("WRITE notes.txt\nAnn: Paris\nANSWER: not yet", tools)
        self.assertEqual((verb, arg), ("WRITE", "notes.txt\nAnn: Paris\nANSWER: not yet"))
        self.assertEqual(
            parse_action("BASH\n```\nwc -l /memory/turns.txt\n```", tools)[1], "```\nwc -l /memory/turns.txt"
        )

    def test_resolve(self):
        self.assertEqual(tool_set_name(resolve("search, grep")), "search+grep")
        with self.assertRaises(ValueError):
            resolve("search,teleport")


@unittest.skipUnless(HAS_BWRAP, "needs bubblewrap")
class BashToolsTest(unittest.TestCase):
    def episode(self, tools: str, *replies: str, steps: int = 3):
        conv = Conversation("c", ITEMS, {"D1:1": 0}, [])
        qa = {"question": "Where did Ann move?", "answer": "Paris", "category": 4, "evidence": ["D1:1"]}
        llm = ScriptedLlm(*replies)
        ctx = {"llm": llm, "budget": 256, "steps": steps, "tools": resolve(tools)}
        return run_episode(conv, qa, np.zeros(2), ctx), llm

    def test_grep_finds_evidence_then_answer_scores(self):
        row, llm = self.episode("grep,read", "GREP moved", "ANSWER: Paris")
        self.assertEqual(row["score"], 1.0)
        self.assertTrue(row["evidence_seen"])
        self.assertEqual(row["tools_used"], ["GREP"])
        self.assertIn("turns.txt", llm.prompts[0])  # starts from the memory listing
        self.assertIn("1:[1 May, 2023] Ann: I moved", llm.prompts[1])

    def test_memory_is_writable_and_private_to_the_episode(self):
        _row, llm = self.episode(
            "write,read,bash",
            "WRITE notes/ann.txt\nAnn lives in Paris",
            "BASH cat /memory/notes/ann.txt; sed -i 1d /memory/turns.txt; wc -l < /memory/turns.txt",
            "ANSWER: Paris",
        )
        self.assertIn("Ann lives in Paris\n1", llm.prompts[2])
        _again, llm = self.episode("bash", "BASH ls -R /memory; wc -l < /memory/turns.txt", "ANSWER: Paris")
        self.assertNotIn("notes", llm.prompts[1].split("--- BASH")[1])
        self.assertIn("\n2\n", llm.prompts[1])

    def test_output_counts_against_the_budget(self):
        row, llm = self.episode("bash", "BASH yes | head -c 100000", "ANSWER: y")
        self.assertIn("output truncated", llm.prompts[1])
        self.assertLess(row["tokens"], 2 * 256 + 100)

    def test_read_rejects_bad_line_numbers(self):
        _row, llm = self.episode("read", "READ turns.txt one", "ANSWER: ?")
        self.assertIn("usage: READ", llm.prompts[1])

    def test_all_tools_are_registered_with_usage(self):
        for name, tool in TOOLS.items():
            self.assertEqual(name, tool.name.lower())
            self.assertTrue(tool.usage.startswith(tool.name))


class LedgerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, value in (
            ("EXPERIMENTS", root),
            ("LEDGER", root / "ledger.jsonl"),
            ("RUNS", root / "runs"),
        ):
            patcher = mock.patch.object(ledger, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def rows(self, scores):
        return [
            {
                "conv": "c",
                "question": f"q{i}",
                "category": 4,
                "score": s,
                "tokens": 10,
                "followups": 1,
                "evidence_seen": True,
                "tools_used": ["GREP"],
            }
            for i, s in enumerate(scores)
        ]

    def test_record_and_paired_compare(self):
        config = {
            "conv": None,
            "per_category": 4,
            "budget": 1024,
            "steps": 3,
            "seed": 0,
            "max_reply_tokens": 400,
        }
        a = ledger.record(self.rows([0, 0, 1, 1]), ["search"], "m", config, "baseline")
        b = ledger.record(self.rows([1, 1, 1, 1]), ["search", "grep"], "m", config)
        self.assertEqual([e["id"] for e in ledger.entries()], [a, b])
        self.assertEqual(ledger.entries()[0]["metrics"]["tool_use_rate"], {"grep": 1.0})
        result = ledger.paired([a], [b])
        self.assertEqual((result["diff"], result["b_better"], result["a_better"]), (0.5, 2, 0))
        self.assertEqual(ledger.check_comparable(ledger.entries()), [])
        self.assertTrue(json.loads((ledger.RUNS / f"{a}.json").read_text()))


if __name__ == "__main__":
    unittest.main()
