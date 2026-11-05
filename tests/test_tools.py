"""Model-free tests of the tool set: parsing, the bash tools in the real sandbox, and the ledger."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from selab import build, ledger, locomo
from selab.agent import answer_tools, run_episode
from selab.llm import Reply
from selab.locomo import Conversation, export_memory
from selab.replies import parse_action
from selab.tools import TOOLS, memory_lines, resolve, tool_set_name

HAS_BWRAP = shutil.which("bwrap") is not None
ITEMS = ["[1 May, 2023] Ann: I moved to Paris last spring.", "[1 May, 2023] Bob: Nice, I love the Seine."]


class ScriptedLlm:
    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.model = "scripted"

    def complete(self, prompt: str, max_tokens: int) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


class ParseTest(unittest.TestCase):
    def test_verbs_follow_the_tool_set(self):
        tools = resolve("grep,read")
        self.assertEqual(parse_action("GREP: paris", tools), ("GREP", "paris", True))
        self.assertEqual(parse_action("`READ turns.txt 1 5`", tools), ("READ", "turns.txt 1 5", True))
        self.assertEqual(parse_action("SEARCH paris", tools), ("ANSWER", "SEARCH paris", False))  # not in the set

    def test_multiline_arguments_keep_their_lines(self):
        tools = resolve("write,bash")
        verb, arg, _ = parse_action("WRITE notes.txt\nAnn: Paris\nANSWER: not yet", tools)
        self.assertEqual((verb, arg), ("WRITE", "notes.txt\nAnn: Paris\nANSWER: not yet"))
        self.assertEqual(
            parse_action("BASH\n```\nwc -l /memory/turns.txt\n```", tools)[1], "```\nwc -l /memory/turns.txt"
        )

    def test_tool_call_tags(self):
        tools = resolve("read")
        self.assertEqual(parse_action("I'll look.<tool_call>READ a.md</tool_call>", tools), ("READ", "a.md", True))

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
        with tempfile.TemporaryDirectory() as memory:
            export_memory(conv, memory)
            ctx = {"llm": llm, "budget": 256, "steps": steps, "tools": resolve(tools), "memory_dir": Path(memory)}
            return run_episode(conv, qa, ctx), llm

    def test_grep_finds_evidence_then_answer_scores(self):
        row, llm = self.episode("grep,read", "GREP moved", "ANSWER: Paris")
        self.assertEqual(row["score"], 1.0)
        self.assertTrue(row["evidence_seen"])
        self.assertEqual(row["tools_used"], ["GREP"])
        self.assertIn("turns.txt", llm.prompts[0])  # starts from the memory listing
        self.assertIn("1:[1 May, 2023] Ann: I moved", llm.prompts[1])

    def test_memory_is_read_only_while_answering(self):
        _row, llm = self.episode("bash", "BASH touch /memory/x; ls /memory", "ANSWER: ?")
        self.assertIn("Read-only file system", llm.prompts[1])
        self.assertNotIn("\nx\n", llm.prompts[1])

    def test_write_is_not_offered_while_answering(self):
        self.assertEqual([t.name for t in answer_tools(resolve("grep,write,bash"))], ["GREP", "BASH"])
        _row, llm = self.episode("grep,write", "ANSWER: Paris")
        self.assertNotIn("WRITE", llm.prompts[0])

    def test_a_reply_without_a_call_gets_another_try(self):
        row, llm = self.episode("grep", "let me check", "ANSWER: Paris")
        self.assertEqual((row["answer"], row["unparsed_replies"]), ("Paris", 1))
        self.assertIn("no tool call", llm.prompts[1])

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


class SearchTest(unittest.TestCase):
    def test_reads_only_regular_files_of_the_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = root / "memory"
            (memory / "people").mkdir(parents=True)
            (memory / "people" / "ann.txt").write_text("Ann: Paris\n\nAnn: tea\n")
            (root / "gold.json").write_text("the gold answer")
            (memory / "link").symlink_to(root / "gold.json")
            os.mkfifo(memory / "pipe")
            self.assertEqual(memory_lines(memory), ["people/ann.txt:1: Ann: Paris", "people/ann.txt:3: Ann: tea"])


class SessionsTest(unittest.TestCase):
    def test_loader_keeps_the_sessions_in_order(self):
        turn = lambda i: {"speaker": "Ann", "dia_id": f"D{i}", "text": f"line {i}"}  # noqa: E731
        raw = [
            {
                "sample_id": "c",
                "conversation": {
                    "session_1": [turn(1), turn(2)],
                    "session_1_date_time": "1pm on 1 May, 2023",
                    "session_2": [turn(3)],
                    "session_2_date_time": "1pm on 2 May, 2023",
                },
                "qa": [],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "locomo.json"
            path.write_text(json.dumps(raw))
            with mock.patch.object(locomo, "DATASET", path):
                conv = locomo.load_conversations()[0]
        self.assertEqual(conv.sessions, [[0, 1], [2]])
        self.assertEqual(conv.items[2], "[2 May, 2023] Ann: line 3")


class TempExperiments(unittest.TestCase):
    """Keeps the ledger, the usage log and built memories out of the real experiments/."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for module, name, value in (
            (ledger, "EXPERIMENTS", root),
            (ledger, "LEDGER", root / "ledger.jsonl"),
            (ledger, "RUNS", root / "runs"),
            (ledger, "USAGE", root / "usage.jsonl"),
            (build, "MEMORIES", root / "memories"),
        ):
            patcher = mock.patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


@unittest.skipUnless(HAS_BWRAP, "needs bubblewrap")
class BuildTest(TempExperiments):
    CONV = Conversation(
        "c",
        ["[1 May, 2023] Ann: I moved to Paris.", "[2 May, 2023] Bob: I love tea."],
        {"D1:1": 0, "D2:1": 1},
        [{"question": "SECRET QUESTION?", "answer": "SECRET ANSWER", "category": 4, "evidence": ["D1:1"]}],
        [[0], [1]],
    )

    def build(self, *replies: str, tools: str = "write,read", steps: int = 3):
        llm = ScriptedLlm(*replies)
        settings = build.BuildSettings(resolve(tools), 256, steps, 2000)
        return build.build_memories([self.CONV], llm, None, settings), llm

    def test_agent_builds_session_by_session_from_an_empty_folder(self):
        manifest, llm = self.build(
            "WRITE people/ann.txt\nAnn lives in Paris",
            "DONE",
            "READ people/ann.txt",
            "DONE",
        )
        memory = build.memory_path(manifest["id"], "c")
        self.assertEqual((memory / "people" / "ann.txt").read_text(), "Ann lives in Paris\n")
        self.assertEqual(sorted(p.name for p in memory.iterdir()), ["people"])  # no prepared turns.txt
        self.assertIn("I moved to Paris", llm.prompts[0])
        self.assertNotIn("I love tea", llm.prompts[0])
        self.assertIn("session (2 of 2)", llm.prompts[2])
        self.assertIn("people", llm.prompts[2])  # what the first session left behind
        self.assertIn("Ann lives in Paris", llm.prompts[3])

    def test_the_build_sees_no_questions_or_answers(self):
        _manifest, llm = self.build("DONE", "DONE")
        self.assertFalse([p for p in llm.prompts if "SECRET" in p])

    def test_build_tokens_are_tracked_apart_from_questions(self):
        manifest, _llm = self.build("WRITE a.txt\nnote", "DONE", "DONE")
        stats = manifest["convs"]["c"]
        self.assertEqual((stats["llm_calls"], stats["files"], stats["empty_replies"]), (3, 1, 0))
        self.assertEqual(manifest["tokens"], stats["tokens_in"] + stats["tokens_out"])
        today = ledger.usage_today()
        self.assertEqual((today["questions"], today["build_tokens"]), (0, manifest["tokens"]))
        self.assertEqual(build.load_manifest(manifest["id"])["build_tools"], ["write", "read"])

    def test_a_reply_without_a_call_does_not_end_the_session(self):
        manifest, llm = self.build("", "cat notes.txt", "WRITE a.txt\nnote", "DONE", "DONE")
        stats = manifest["convs"]["c"]
        self.assertEqual((stats["empty_replies"], stats["unparsed_replies"]), (1, 1))
        self.assertTrue((build.memory_path(manifest["id"], "c") / "a.txt").exists())
        self.assertIn("no tool call", llm.prompts[1])
        self.assertIn("session (1 of 2)", llm.prompts[2])

    def test_sessions_that_change_nothing_are_counted(self):
        manifest, _llm = self.build("WRITE a.txt\nnote", "DONE", "DONE")
        self.assertEqual(manifest["convs"]["c"]["sessions_unchanged"], 1)
        transcript = json.loads((build.MEMORIES / manifest["id"] / "c.transcript.json").read_text())
        self.assertEqual([s["changed_memory"] for s in transcript], [True, False])

    def test_cut_off_replies_are_counted(self):
        cut = Reply("WRITE a.txt\nthe start of a lo")
        cut.finish_reason = "length"
        manifest, _llm = self.build(cut, "DONE", "DONE")
        self.assertEqual(manifest["convs"]["c"]["cut_off_replies"], 1)

    def test_steps_limit_each_session(self):
        manifest, _llm = self.build("WRITE a\n1", "WRITE b\n2", steps=1)
        self.assertEqual(manifest["convs"]["c"]["llm_calls"], 2)

    def test_reused_memory_answers_a_question(self):
        manifest, _llm = self.build("WRITE a.txt\nAnn: Paris", "DONE", "DONE")
        qa = self.CONV.qas[0]
        ctx = {
            "llm": ScriptedLlm("GREP Paris", "ANSWER: nope"),
            "budget": 256,
            "steps": 3,
            "tools": resolve("grep"),
            "memory_dir": build.memory_path(manifest["id"], "c"),
        }
        row = run_episode(self.CONV, qa, ctx)
        self.assertIn("Ann: Paris", ctx["llm"].prompts[1])
        self.assertEqual(row["tools_used"], ["GREP"])

    def test_can_build_needs_a_writing_tool(self):
        self.assertTrue(build.can_build(resolve("grep,write")))
        self.assertTrue(build.can_build(resolve("bash")))
        self.assertFalse(build.can_build(resolve("search,grep,read")))
        with self.assertRaises(ValueError):
            build.load_manifest("no-such-memory")


class BudgetTest(TempExperiments):
    def test_daily_limit(self):
        self.assertIsNone(ledger.over_daily_limit(198))
        self.assertIn("199", ledger.over_daily_limit(199))
        ledger.charge_questions(150)
        self.assertIsNone(ledger.over_daily_limit(48))
        self.assertIn("over the daily limit", ledger.over_daily_limit(49))

    def test_only_today_counts(self):
        ledger.USAGE.write_text(json.dumps({"date": "2000-01-01", "questions": 198}) + "\n")
        self.assertIsNone(ledger.over_daily_limit(198))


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

    def test_prepared_and_built_runs_are_not_comparable(self):
        self.assertEqual(ledger.check_comparable([{"memory": "x"}, {"memory": "y"}]), [])  # build tools may differ
        self.assertEqual(ledger.check_comparable([{"memory": "x"}, {}]), ["memory (agent-built or prepared)"])


if __name__ == "__main__":
    unittest.main()
