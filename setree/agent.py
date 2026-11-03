"""Agent-loop eval on LoCoMo: can an LLM agent follow SETree's summaries to the answer?

Two arms, same LLM, same token budget per retrieval call, same number of follow-ups:
  setree  initial tree cover for the question; follow-up `EXPAND <id>` opens a
          summary (the cover of that node's subtree)
  flat    initial top-k for the question; follow-up `SEARCH <query>` returns the
          top-k items for a new query, skipping items already shown

Scored with the official LoCoMo metrics (locomo_score.py): F1 for categories 1-4; for category 5 (adversarial: the
asked-about thing is NOT in the conversation) a point for answering "not
mentioned". Also recorded: context tokens read, follow-ups used, and whether
any gold evidence turn was ever shown.

    python -m setree.agent --llm-config chat.config.json
                           [--conv ...] [--per-category 4] [--budget 1024] [--steps 3] [--beta 1.0]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .embed import Embedder
from .eval import flat_topk
from .llm import Llm, add_llm_args, llm_from_args
from .locomo import Conversation, load_conversations, load_or_build_tree, summarizer_tag
from .locomo_score import score_generation
from .paths import OUT
from .retrieve import Cover, assemble_context, estimate_tokens, select_cover
from .tree import Tree

# Labels checked against the data (246/321 category-2 questions start with "When").
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

TOOLS = {
    "setree": (
        "The retrieved text is a tree: an indented line is a child of the line above it. A line tagged "
        "`covers=N items` is a SUMMARY standing in for N conversation turns that are not shown "
        "individually; every turn of the conversation is covered by some line. To read what is "
        "under a summary, reply `EXPAND <id>`."
    ),
    "flat": (
        "The retrieved text lists the conversation turns most similar to a search query; turns "
        "not shown may still exist. To search again, reply `SEARCH <query>`."
    ),
}

PROMPT = """You are answering a question about a long, multi-session conversation between two people.
You cannot read the conversation directly, only through a retrieval tool.
{tool}

Question: {question}

{history}

You have {left} tool call(s) left. Reply with exactly one line, either a tool call{or_tool} or
ANSWER: <short phrase, using exact words from the retrieved text where possible>
If you are confident the conversation does not contain the answer, reply: ANSWER: Not mentioned in the conversation."""

ACTION_RE = re.compile(r"^\s*(ANSWER|EXPAND|SEARCH)\b\s*:?", re.IGNORECASE | re.MULTILINE)


@dataclass
class Episode:
    shown: set[int] = field(default_factory=set)  # leaf ids shown verbatim
    tokens: int = 0
    history: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)

    def add(self, label: str, text: str, leaves: set[int]) -> None:
        self.history.append(f"--- {label} ---\n{text or '(nothing new)'}")
        self.tokens += estimate_tokens(text)
        self.shown |= leaves


def parse_action(reply: str) -> tuple[str, str]:
    """The last `VERB[:] arg` in the reply; the argument may continue on later lines."""
    matches = list(ACTION_RE.finditer(reply))
    if not matches:
        return "ANSWER", reply.strip()
    m = matches[-1]
    return m.group(1).upper(), " ".join(reply[m.end() :].split())


def cover_leaves(tree: Tree, cover: Cover) -> set[int]:
    return {s.id for s in cover.nodes if tree[s.id].is_leaf}


def flat_text(conv: Conversation, ids: list[int]) -> str:
    return "\n".join(f"[id={i}] {conv.items[i]}" for i in ids)


def run_episode(arm: str, conv: Conversation, tree: Tree, qa: dict, q: np.ndarray, ctx: dict) -> dict:
    llm: Llm = ctx["llm"]
    budget, steps, beta = ctx["budget"], ctx["steps"], ctx["beta"]
    ep = Episode()
    if arm == "setree":
        cover = select_cover(tree, q, budget, beta)
        ep.add("retrieve(question)", assemble_context(tree, cover), cover_leaves(tree, cover))
    else:
        ids = flat_topk(ctx["leaf_embs"], conv.items, q, budget)
        ep.add("search(question)", flat_text(conv, ids), set(ids))

    answer = ""
    for left in range(steps, -1, -1):
        reply = llm.complete(
            PROMPT.format(
                tool=TOOLS[arm],
                question=qa["question"],
                history="\n\n".join(ep.history),
                left=left,
                or_tool=f" (`{'EXPAND <id>' if arm == 'setree' else 'SEARCH <query>'}`)" if left else "",
            ),
            max_tokens=200,
        )
        verb, arg = parse_action(reply)
        ep.actions.append(f"{verb} {arg}")
        if verb == "ANSWER" or left == 0:
            answer = arg if verb == "ANSWER" else reply
            break
        if verb == "EXPAND" and arm == "setree":
            m = re.search(r"\d+", arg)
            node = int(m.group()) if m else -1
            if not 0 <= node < len(tree.nodes) or tree[node].is_leaf:
                ep.history.append(f"--- expand({arg}) ---\n(error: {arg} is not a summary id)")
                continue
            cover = select_cover(tree, q, budget, beta, start=node)
            ep.add(f"expand({node})", assemble_context(tree, cover), cover_leaves(tree, cover))
        elif verb == "SEARCH" and arm == "flat":
            sq = ctx["embedder"].embed_one(arg or qa["question"])
            ids = [i for i in flat_topk(ctx["leaf_embs"], conv.items, sq, budget * 4) if i not in ep.shown]
            ids = _pack(conv, ids, budget)
            ep.add(f"search({arg})", flat_text(conv, ids), set(ids))
        else:
            ep.history.append(f"--- {verb.lower()} ---\n(error: tool not available)")

    gold = {conv.turn_index[e] for e in qa["evidence"]}
    return {
        "arm": arm,
        "conv": conv.id,
        "category": qa["category"],
        "question": qa["question"],
        "gold": qa["answer"],
        "answer": answer,
        "score": score_generation(qa, answer)["score"],
        "tokens": ep.tokens,
        "followups": len(ep.actions) - 1,
        "evidence_seen": bool(gold & ep.shown) if gold else None,
        "actions": ep.actions,
    }


def _pack(conv: Conversation, ids: list[int], budget: int) -> list[int]:
    out, used = [], 0
    for i in ids:
        cost = estimate_tokens(conv.items[i])
        if used + cost <= budget:
            out.append(i)
            used += cost
    return out


def sample(conv: Conversation, per_category: int, rng: random.Random) -> list[dict]:
    out = []
    for cat in CATEGORIES:
        pool = [q for q in conv.qas if q["category"] == cat]
        out += rng.sample(pool, min(per_category, len(pool)))
    return out


def report(rows: list[dict]) -> str:
    def mean(xs: list) -> str:
        xs = [x for x in xs if x is not None]
        return f"{statistics.mean(xs):.3f}" if xs else "-"

    head = "| metric | flat | setree |\n|---|---|---|"
    lines = [head]
    for cat, name in CATEGORIES.items():
        cells = [
            mean([r["score"] for r in rows if r["arm"] == a and r["category"] == cat])
            for a in ("flat", "setree")
        ]
        lines.append(f"| score: {name} | " + " | ".join(cells) + " |")
    for key, label in (
        ("score", "score: all"),
        ("evidence_seen", "evidence ever shown"),
        ("tokens", "context tokens read"),
        ("followups", "follow-ups used"),
    ):
        cells = [mean([r[key] for r in rows if r["arm"] == a]) for a in ("flat", "setree")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conv", nargs="*")
    ap.add_argument("--per-category", type=int, default=4, help="questions per category per conversation")
    ap.add_argument("--budget", type=int, default=1024, help="token budget per retrieval call")
    ap.add_argument("--steps", type=int, default=3, help="max follow-up tool calls")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    add_llm_args(ap)
    args = ap.parse_args()
    llm = llm_from_args(args)
    if llm is None:
        ap.error("an LLM is required (--llm-config or --llm-base-url/--llm-model)")

    embedder = Embedder()
    rng = random.Random(0)
    jobs = []
    for conv in load_conversations(args.conv):
        tree = load_or_build_tree(conv, embedder, llm)
        qas = sample(conv, args.per_category, rng)
        ctx = {
            "llm": llm,
            "embedder": embedder,
            "budget": args.budget,
            "steps": args.steps,
            "beta": args.beta,
            "leaf_embs": np.stack([tree[i].embedding for i in range(len(conv.items))]),
        }
        for qa, q in zip(qas, embedder.embed([qa["question"] for qa in qas])):
            jobs += [(arm, conv, tree, qa, q, ctx) for arm in ("flat", "setree")]

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda j: run_episode(*j), jobs))

    tag = f"{summarizer_tag(llm)}.b{args.budget}.s{args.steps}.beta{args.beta:g}"
    table = report(rows)
    (OUT / f"agent.{tag}.json").write_text(json.dumps(rows, indent=1))
    (OUT / f"agent.{tag}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
