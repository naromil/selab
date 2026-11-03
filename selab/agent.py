"""The agent loop on LoCoMo: an LLM agent answers each question through a chosen tool set.

Tools live in tools.py (`--tools search,grep,read`). With `search` the agent starts from the flat
top-k turns for the question (the baseline); with bash tools only, it starts from a listing of
/memory, its own writable copy of the conversation. Each call returns at most --budget tokens.

Scored with the official LoCoMo metrics (locomo_score.py): F1 for categories 1-4; for category 5
(adversarial: the asked-about thing is NOT in the conversation) a point for answering "not
mentioned". Also recorded: context tokens read, follow-ups used, tools used, and whether any gold
evidence turn was ever shown. `--record` adds the run to experiments/ (see ledger.py).

    python -m selab.agent --llm-config chat.config.json [--tools search] [--record --note "..."]
                           [--conv ...] [--per-category 4] [--budget 1024] [--steps 3] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import ledger
from .embed import Embedder
from .flat import estimate_tokens
from .llm import Llm, add_llm_args, llm_from_args
from .locomo import Conversation, export_memory, load_conversations
from .locomo_score import score_generation
from .paths import OUT
from .sandbox import Sandbox
from .tools import TOOLS, Env, Observation, Tool, budget_bytes, resolve, tool_set_name

# Labels checked against the data (246/321 category-2 questions start with "When").
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

PROMPT = """You are answering a question about a long, multi-session conversation between two people.
You cannot read the conversation directly, only through your tools.
{memory}
Tools, one call per reply:
{tools}

Question: {question}

{history}

You have {left} tool call(s) left. Reply with exactly one tool call{or_tool}, or
ANSWER: <short phrase, using exact words from the retrieved text where possible>
If you are confident the conversation does not contain the answer, reply: ANSWER: Not mentioned in the conversation."""

MEMORY = """/memory holds the conversation as turns.txt, one turn per line: `[date] speaker: text`. It is your
own copy for this question: you may add notes, indexes or reorganized files there.
"""


@dataclass
class Episode:
    shown: set[int] = field(default_factory=set)  # item ids shown verbatim
    tokens: int = 0
    history: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)

    def add(self, label: str, text: str, items: set[int]) -> None:
        self.history.append(f"--- {label} ---\n{text or '(nothing new)'}")
        self.tokens += estimate_tokens(text)
        self.shown |= items


def parse_action(reply: str, tools: list[Tool] | None = None) -> tuple[str, str]:
    """The last `VERB[:] arg` in the reply. The argument may continue on later lines: joined into one
    line, except for multiline tools (file contents, scripts), whose text is kept as written."""
    tools = tools if tools is not None else [TOOLS["search"]]
    verbs = ["ANSWER", *(t.name for t in tools)]
    action_re = re.compile(rf"^[ \t`]*({'|'.join(verbs)})\b[ \t]*:?", re.IGNORECASE | re.MULTILINE)
    matches = list(action_re.finditer(reply))
    multiline = {t.name for t in tools if t.multiline}
    # the first multiline call wins: its text may itself contain lines that look like calls
    for m in matches:
        if m.group(1).upper() in multiline:
            return m.group(1).upper(), _strip_fence(reply[m.end() :])
    if not matches:
        return "ANSWER", reply.strip()
    m = matches[-1]
    return m.group(1).upper(), " ".join(reply[m.end() :].split()).strip("`").strip()


def _strip_fence(text: str) -> str:
    text = text.strip("\n").rstrip()
    lines = text.split("\n")
    if len(lines) > 1 and lines[-1].strip() == "```":
        lines = lines[:-1]
    text = "\n".join(lines)
    return text[1:-1] if text.startswith("`") and text.endswith("`") and "\n" not in text else text


def initial(tools: list[Tool], env: Env) -> tuple[str, Observation]:
    """What the agent sees before its first call: a search for the question, else the memory listing."""
    names = {t.name for t in tools}
    if "SEARCH" in names:
        return "SEARCH(question)", TOOLS["search"].run("", env)
    if env.sandbox is not None:
        return "LS /memory", TOOLS["ls"].run("", env)
    return "start", Observation("")


def run_episode(conv: Conversation, qa: dict, q: np.ndarray, ctx: dict) -> dict:
    tools: list[Tool] = ctx.get("tools") or [TOOLS["search"]]
    if any(t.sandboxed for t in tools):
        with tempfile.TemporaryDirectory(prefix="memory-") as memory:
            export_memory(conv, memory)
            with Sandbox(memory, max_output_bytes=budget_bytes(ctx["budget"]), memory_writable=True) as box:
                return _episode(conv, qa, {**ctx, "q": q}, tools, box)
    return _episode(conv, qa, {**ctx, "q": q}, tools, None)


def _episode(conv: Conversation, qa: dict, ctx: dict, tools: list[Tool], box: Sandbox | None) -> dict:
    llm: Llm = ctx["llm"]
    steps = ctx["steps"]
    by_name = {t.name: t for t in tools}
    env = Env(conv, qa["question"], ctx["budget"], ctx.get("item_embs"), ctx.get("embedder"), box, q=ctx.get("q"))
    ep = Episode()

    def observe(label: str, obs: Observation) -> None:
        ep.add(label, obs.text, obs.items)
        env.shown = ep.shown

    observe(*initial(tools, env))
    tool_lines = "\n".join(f"  {t.usage}: {t.description}" for t in tools)
    answer = ""
    for left in range(steps, -1, -1):
        reply = llm.complete(
            PROMPT.format(
                memory=MEMORY if box is not None else "",
                tools=tool_lines,
                question=qa["question"],
                history="\n\n".join(ep.history),
                left=left,
                or_tool=f" ({', '.join(t.name for t in tools)})" if left else " (none left: answer now)",
            ),
            max_tokens=ctx.get("max_reply_tokens", 400),
        )
        verb, arg = parse_action(reply, tools)
        ep.actions.append(f"{verb} {arg}")
        if verb == "ANSWER" or left == 0:
            answer = arg if verb == "ANSWER" else reply
            break
        label = f"{verb} {arg}" if "\n" not in arg else f"{verb} {arg.splitlines()[0]} ..."
        observe(label[:200], by_name[verb].run(arg, env))

    gold = {conv.turn_index[e] for e in qa["evidence"]}
    return {
        "conv": conv.id,
        "category": qa["category"],
        "question": qa["question"],
        "gold": qa["answer"],
        "answer": answer,
        "score": score_generation(qa, answer)["score"],
        "tokens": ep.tokens,
        "followups": len(ep.actions) - 1,
        "evidence_seen": bool(gold & ep.shown) if gold else None,
        "tools_used": sorted({a.split(" ", 1)[0] for a in ep.actions[:-1]} - {"ANSWER"}),
        "actions": ep.actions,
    }


def sample(conv: Conversation, per_category: int, rng: random.Random) -> list[dict]:
    out = []
    for cat in CATEGORIES:
        pool = [q for q in conv.qas if q["category"] == cat]
        out += rng.sample(pool, min(per_category, len(pool)))
    return out


def report(rows: list[dict], name: str = "flat") -> str:
    def mean(xs: list) -> str:
        xs = [x for x in xs if x is not None]
        return f"{statistics.mean(xs):.3f}" if xs else "-"

    lines = [f"| metric | {name} |", "|---|---|"]
    for cat, label in CATEGORIES.items():
        lines.append(f"| score: {label} | {mean([r['score'] for r in rows if r['category'] == cat])} |")
    for key, label in (
        ("score", "score: all"),
        ("evidence_seen", "evidence ever shown"),
        ("tokens", "context tokens read"),
        ("followups", "follow-ups used"),
    ):
        lines.append(f"| {label} | {mean([r[key] for r in rows])} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conv", nargs="*")
    ap.add_argument("--per-category", type=int, default=4, help="questions per category per conversation")
    ap.add_argument("--budget", type=int, default=1024, help="token budget per tool call")
    ap.add_argument("--steps", type=int, default=3, help="max follow-up tool calls")
    ap.add_argument("--tools", default="search", help=f"comma-separated tool set from: {','.join(TOOLS)}")
    ap.add_argument("--seed", type=int, default=0, help="question sample; keep it fixed to compare runs")
    ap.add_argument("--max-reply-tokens", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--record", action="store_true", help="add the run to experiments/ (ledger + rows)")
    ap.add_argument("--note", default="", help="why this run was made, for the ledger")
    add_llm_args(ap)
    args = ap.parse_args()
    llm = llm_from_args(args)
    if llm is None:
        ap.error("an LLM is required (--llm-config or --llm-base-url/--llm-model)")
    try:
        tools = resolve(args.tools)
    except ValueError as e:
        ap.error(str(e))

    embedder = Embedder()
    rng = random.Random(args.seed)
    jobs = []
    for conv in load_conversations(args.conv):
        qas = sample(conv, args.per_category, rng)
        ctx = {
            "llm": llm,
            "embedder": embedder,
            "budget": args.budget,
            "steps": args.steps,
            "tools": tools,
            "max_reply_tokens": args.max_reply_tokens,
            "item_embs": embedder.embed(conv.items),
        }
        jobs += [(conv, qa, q, ctx) for qa, q in zip(qas, embedder.embed([qa["question"] for qa in qas]))]

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda j: run_episode(*j), jobs))

    name = tool_set_name(tools)
    tag = f"{name}.{llm.model.replace('/', '_')}.b{args.budget}.s{args.steps}"
    table = report(rows, name)
    OUT.mkdir(exist_ok=True)
    (OUT / f"agent.{tag}.json").write_text(json.dumps(rows, indent=1))
    (OUT / f"agent.{tag}.md").write_text(table + "\n")
    print(table)
    if args.record:
        config = {k: getattr(args, k) for k in ("conv", "per_category", "budget", "steps", "seed", "max_reply_tokens")}
        run_id = ledger.record(rows, [t.name.lower() for t in tools], llm.model, config, args.note)
        print(f"recorded as {run_id}")


if __name__ == "__main__":
    main()
