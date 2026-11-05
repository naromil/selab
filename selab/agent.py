"""The test on LoCoMo: an LLM agent builds its own memory, then answers each question from it.

Build (build.py): the agent gets the conversation one session at a time, starting from an empty
/memory. `--memory <id>` reuses an earlier build instead, for when the build tools are not what is being
tested. Answer: each question gets a new episode over the same memory, mounted read-only, so answers
cannot affect each other. Tools live in tools.py (`--tools search,grep,read`). `--build-tools` sets the
build's tools when they differ from `--tools`. Each call returns at most --budget tokens.

Scored with the official LoCoMo metrics (locomo_score.py): F1 for categories 1-4; for category 5
(adversarial: the asked-about thing is NOT in the conversation) a point for answering "not
mentioned". Also recorded: context tokens read, follow-ups used, tools used, and whether any gold
evidence turn was ever shown verbatim (notes that reword a turn do not count, so this undercounts).
Build tokens are recorded separately. `--record` adds the run to experiments/ (see ledger.py).

Questions count against the daily limit in experiments/PROTOCOL.md. Only `--release` may go over it.

    python -m selab.agent --llm-config chat.config.json --tools search,write [--record --note "..."]
                           [--memory <id>] [--build-tools ...] [--build-steps 8]
                           [--conv ...] [--per-category 1] [--budget 1024] [--steps 3] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import build, ledger
from .embed import Embedder
from .flat import estimate_tokens
from .llm import Llm, add_llm_args, llm_from_args
from .locomo import Conversation, load_conversations
from .locomo_score import score_generation
from .paths import OUT
from .sandbox import Sandbox
from .tools import TOOLS, Env, Observation, Tool, budget_bytes, resolve, tool_set_name
from .replies import parse_action

# Labels checked against the data (246/321 category-2 questions start with "When").
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

PROMPT = """You are answering a question about a long, multi-session conversation between two people.
The conversation is gone. /memory is the folder you built while it went on, and it is now read-only.
Your tools are the only way to read it.

Tools, one call per reply:
{tools}

Question: {question}

{history}

You have {left} tool call(s) left. Reply with exactly one tool call{or_tool} as plain text starting
with the tool's name, or
ANSWER: <short phrase, using exact words from the retrieved text where possible>
If you are confident the conversation does not contain the answer, reply: ANSWER: Not mentioned in the conversation."""

NO_CALL = "It had no tool call or ANSWER:, so nothing happened. Reply with one tool call as plain text, or ANSWER: ..."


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


def initial(tools: list[Tool], env: Env) -> tuple[str, Observation]:
    """What the agent sees before its first call: a search for the question, else the memory listing."""
    names = {t.name for t in tools}
    if "SEARCH" in names:
        return "SEARCH(question)", TOOLS["search"].run("", env)
    if env.sandbox is not None:
        return "LS /memory", TOOLS["ls"].run("", env)
    return "start", Observation("")


def answer_tools(tools: list[Tool]) -> list[Tool]:
    return [t for t in tools if not t.build_only]


def run_episode(conv: Conversation, qa: dict, ctx: dict) -> dict:
    """Answer one question from the memory in ctx["memory_dir"], which the agent cannot change."""
    tools = answer_tools(ctx.get("tools") or [TOOLS["search"]])
    if any(t.sandboxed for t in tools):
        with Sandbox(ctx["memory_dir"], max_output_bytes=budget_bytes(ctx["budget"])) as box:
            return _episode(conv, qa, ctx, tools, box)
    return _episode(conv, qa, ctx, tools, None)


def _episode(conv: Conversation, qa: dict, ctx: dict, tools: list[Tool], box: Sandbox | None) -> dict:
    llm: Llm = ctx["llm"]
    steps = ctx["steps"]
    by_name = {t.name: t for t in tools}
    env = Env(
        conv, qa["question"], ctx["budget"], ctx.get("embedder"), box, ctx["memory_dir"],
        embeddings=ctx.setdefault("embeddings", {}),
    )  # fmt: skip
    ep = Episode()

    def observe(label: str, obs: Observation) -> None:
        ep.add(label, obs.text, obs.items)
        env.shown = ep.shown

    observe(*initial(tools, env))
    tool_lines = "\n".join(f"  {t.usage}: {t.description}" for t in tools)
    answer = ""
    cut_off = 0
    unparsed = 0
    for left in range(steps, -1, -1):
        reply = llm.complete(
            PROMPT.format(
                tools=tool_lines,
                question=qa["question"],
                history="\n\n".join(ep.history),
                left=left,
                or_tool=f" ({', '.join(t.name for t in tools)})" if left else " (none left: answer now)",
            ),
            max_tokens=ctx.get("max_reply_tokens", 8000),
        )
        cut_off += getattr(reply, "finish_reason", None) == "length"
        verb, arg, parsed = parse_action(reply, tools)
        ep.actions.append(f"{verb} {arg}")
        if not parsed and left:  # usually a call in some other form, so let the agent try again
            unparsed += 1
            ep.history.append(f"--- your last reply ---\n{NO_CALL}")
            continue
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
        "cut_off_replies": cut_off,
        "unparsed_replies": unparsed,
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
    ap.add_argument("--per-category", type=int, default=1, help="questions per category per conversation")
    ap.add_argument("--budget", type=int, default=1024, help="token budget per tool call")
    ap.add_argument("--steps", type=int, default=3, help="max follow-up tool calls")
    ap.add_argument("--tools", default="search", help=f"comma-separated tool set from: {','.join(TOOLS)}")
    ap.add_argument("--seed", type=int, default=0, help="question sample; keep it fixed to compare runs")
    ap.add_argument("--max-reply-tokens", type=int, default=8000, help="reasoning counts against this")
    ap.add_argument("--memory", help="reuse this built memory (see experiments/memories/) instead of building")
    ap.add_argument("--build-tools", help="tools for the build, if not the same as --tools")
    ap.add_argument("--build-steps", type=int, default=8, help="max tool calls per session while building")
    ap.add_argument("--build-reply-tokens", type=int, default=8000, help="reply limit while building")
    ap.add_argument("--release", action="store_true", help="a release's full-set run: may pass the daily limit")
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

    try:
        build_tools = resolve(args.build_tools or args.tools)
        manifest = build.load_manifest(args.memory) if args.memory else None
    except ValueError as e:
        ap.error(str(e))
    if not answer_tools(tools):
        ap.error("--tools needs a tool that can read the memory when answering")
    if not manifest and not build.can_build(build_tools):
        ap.error("the build needs a tool that can write (write, bash): add one, or set --build-tools or --memory")

    convs = load_conversations(args.conv)
    rng = random.Random(args.seed)
    samples = [(conv, sample(conv, args.per_category, rng)) for conv in convs]
    questions = sum(len(qas) for _, qas in samples)
    if not args.release and (why := ledger.over_daily_limit(questions)):
        ap.error(f"{why}. Use a smaller sample, wait until tomorrow (UTC), or pass --release for a release's full-set run.")

    embedder = Embedder()
    if manifest:
        missing = [conv.id for conv in convs if conv.id not in manifest["convs"]]
        if missing:
            ap.error(f"memory {args.memory} has no build of {missing}")
    else:
        settings = build.BuildSettings(build_tools, args.budget, args.build_steps, args.build_reply_tokens)
        manifest = build.build_memories(convs, llm, embedder, settings, args.workers)
        print(f"built memory {manifest['id']}: {manifest['tokens']} estimated tokens")

    ledger.charge_questions(questions, args.note)
    jobs = []
    for conv, qas in samples:
        memory_dir = build.memory_path(manifest["id"], conv.id)
        memory_dir.mkdir(parents=True, exist_ok=True)  # git does not keep a folder the agent left empty
        ctx = {
            "llm": llm,
            "embedder": embedder,
            "budget": args.budget,
            "steps": args.steps,
            "tools": tools,
            "max_reply_tokens": args.max_reply_tokens,
            "memory_dir": memory_dir,
        }
        jobs += [(conv, qa, ctx) for qa in qas]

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
        config |= {
            "memory": manifest["id"],
            "memory_reused": bool(args.memory),
            "build_tools": manifest["build_tools"],
            "build_tokens": sum(
                s["tokens_in"] + s["tokens_out"] for c, s in manifest["convs"].items() if c in {c.id for c in convs}
            ),
        }
        run_id = ledger.record(rows, [t.name.lower() for t in tools], llm.model, config, args.note)
        print(f"recorded as {run_id}")


if __name__ == "__main__":
    main()
