"""Single-shot retrieval baseline on LoCoMo: flat top-k at a range of token budgets.

Every gold evidence turn of every question (categories 1-4) is classified:
  direct    the turn is in the context verbatim
  silent    nothing in the context points to it

    python -m setree.eval [--conv conv-26 ...] [--budgets 256,512,1024,2048]
"""

from __future__ import annotations

import argparse
import json

from .embed import Embedder
from .flat import flat_topk
from .locomo import Conversation, load_conversations
from .paths import OUT


def evaluate_conv(conv: Conversation, embedder: Embedder, budgets: list[int]) -> list[dict]:
    qas = [q for q in conv.qas if q["category"] != 5 and q["evidence"]]
    item_embs = embedder.embed(conv.items)
    rows = []
    for qa, q in zip(qas, embedder.embed([q["question"] for q in qas])):
        gold = [conv.turn_index[e] for e in qa["evidence"]]
        for budget in budgets:
            shown = set(flat_topk(item_embs, conv.items, q, budget))
            rows.append(
                {
                    "conv": conv.id,
                    "category": qa["category"],
                    "budget": budget,
                    "flat": ["direct" if g in shown else "silent" for g in gold],
                }
            )
    return rows


def report(rows: list[dict], budgets: list[int]) -> str:
    lines = ["| budget | direct | silent |", "|---|---|---|"]
    for b in budgets:
        flat = [c for r in rows if r["budget"] == b for c in r["flat"]]

        def pct(label: str) -> str:
            return f"{100 * flat.count(label) / max(len(flat), 1):.1f}%"

        lines.append(f"| {b} | {pct('direct')} | {pct('silent')} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conv", nargs="*", help="default: every conversation")
    ap.add_argument("--budgets", default="256,512,1024,2048")
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]
    embedder = Embedder()
    rows = []
    for conv in load_conversations(args.conv):
        rows += evaluate_conv(conv, embedder, budgets)
        print(f"{conv.id}: {len(conv.items)} items", flush=True)

    table = report(rows, budgets)
    OUT.mkdir(exist_ok=True)
    (OUT / "eval.flat.md").write_text(table + "\n")
    (OUT / "eval.flat.json").write_text(json.dumps(rows))
    print(table)


if __name__ == "__main__":
    main()
