"""Single-shot retrieval eval on LoCoMo: SETree cover vs flat top-k, equal token budget.

Every gold evidence turn of every question (categories 1-4) is classified:
  direct    the turn is in the context verbatim
  pointer   (SETree) not verbatim, but a summary covering <= 10 items covers it:
            a specific "look here" signal an agent can expand
  vague     (SETree) only a broad summary (> 10 items) covers it
  silent    (flat) nothing in the context points to it

    python -m setree.eval [--conv conv-26 ...] [--budgets 256,512,1024,2048]
                          [--beta 1.0] [--llm-config chat.config.json]
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .embed import Embedder
from .llm import add_llm_args, llm_from_args
from .locomo import Conversation, load_conversations, load_or_build_tree, summarizer_tag
from .paths import OUT
from .retrieve import estimate_tokens, select_cover
from .tree import Tree

SPECIFIC_POINTER = 10


def flat_topk(leaf_embs: np.ndarray, items: list[str], q: np.ndarray, budget: int) -> list[int]:
    """Most similar items, greedily packed into `budget` tokens."""
    chosen, used = [], 0
    for i in np.argsort(-(leaf_embs @ q), kind="stable"):
        cost = estimate_tokens(items[i])
        if used + cost <= budget:
            chosen.append(int(i))
            used += cost
    return chosen


def pointer_size(tree: Tree, parents: dict[int, int], cover_ids: set[int], leaf: int) -> int:
    """Items under the deepest cover node above `leaf` (1 = the leaf itself)."""
    node = leaf
    while node not in cover_ids:
        node = parents[node]
    return 1 if node == leaf else len(tree.leaves_under(node))


def classify(size: int) -> str:
    return "direct" if size == 1 else "pointer" if size <= SPECIFIC_POINTER else "vague"


def evaluate_conv(
    conv: Conversation, tree: Tree, embedder: Embedder, budgets: list[int], beta: float
) -> list[dict]:
    qas = [q for q in conv.qas if q["category"] != 5 and q["evidence"]]
    leaf_embs = np.stack([tree[i].embedding for i in range(len(conv.items))])  # leaves come first
    parents = tree.parents()
    rows = []
    for qa, q in zip(qas, embedder.embed([q["question"] for q in qas])):
        gold = [conv.turn_index[e] for e in qa["evidence"]]
        for budget in budgets:
            flat = set(flat_topk(leaf_embs, conv.items, q, budget))
            cover = {s.id for s in select_cover(tree, q, budget, beta).nodes}
            rows.append(
                {
                    "conv": conv.id,
                    "category": qa["category"],
                    "budget": budget,
                    "flat": ["direct" if g in flat else "silent" for g in gold],
                    "setree": [classify(pointer_size(tree, parents, cover, g)) for g in gold],
                }
            )
    return rows


def report(rows: list[dict], budgets: list[int]) -> str:
    lines = [
        "| budget | flat direct | flat silent | setree direct | setree pointer | setree vague |",
        "|---|---|---|---|---|---|",
    ]
    for b in budgets:
        flat = [c for r in rows if r["budget"] == b for c in r["flat"]]
        st = [c for r in rows if r["budget"] == b for c in r["setree"]]

        def pct(xs: list[str], label: str) -> str:
            return f"{100 * xs.count(label) / max(len(xs), 1):.1f}%"

        lines.append(
            f"| {b} | {pct(flat, 'direct')} | {pct(flat, 'silent')} "
            f"| {pct(st, 'direct')} | {pct(st, 'pointer')} | {pct(st, 'vague')} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conv", nargs="*", help="default: every conversation")
    ap.add_argument("--budgets", default="256,512,1024,2048")
    ap.add_argument("--beta", type=float, default=1.0, help="capability loss weight")
    add_llm_args(ap)
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]
    llm = llm_from_args(args)
    embedder = Embedder()
    rows = []
    for conv in load_conversations(args.conv):
        tree = load_or_build_tree(conv, embedder, llm)
        rows += evaluate_conv(conv, tree, embedder, budgets, args.beta)
        print(f"{conv.id}: {len(tree.nodes)} nodes, height {tree[tree.root].depth}", flush=True)

    table = report(rows, budgets)
    tag = f"{summarizer_tag(llm)}.beta{args.beta:g}"
    (OUT / f"eval.{tag}.md").write_text(table + "\n")
    (OUT / f"eval.{tag}.json").write_text(json.dumps(rows))
    print(table)


if __name__ == "__main__":
    main()
