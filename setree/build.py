"""One-shot tree build.

1. Embed every item; each becomes a leaf.
2. Cluster level by level until one node is left:
   - cluster the level's members by the mean of the leaves beneath them;
   - each community of >= 2 gets a new parent;
   - a singleton is carried up unchanged to the next level (no 1-child chains);
   - a carried leaf that ends up next to internal siblings is wrapped in a
     1-child node, so every internal node has all-leaf or all-internal children.
3. Summarize bottom-up (children before parents, one LLM call per parent).
4. Embed the summaries and run the fidelity DP.

No incremental maintenance: when the items change, build again.

    python -m setree.build items.json tree.json [--llm-base-url URL --llm-model M]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .cluster import cluster_level
from .embed import Embedder
from .llm import Llm
from .tree import Tree, compute_fidelity_loss

MAX_LEVELS = 16
Summarizer = Callable[[list[str]], str]

SUMMARY_PROMPT = """You are building one node of a hierarchical index over a knowledge base.
Below are the {n} items directly under this node. Write a summary of at most {words} words that:
- names EVERY distinct topic, person, event or fact type present, so a reader can tell what is (and is not) here;
- is factually correct: generalize, but never state anything the items do not support;
- reads as a map pointing downward, not a story.
Output only the summary.

Items:
{items}"""


def llm_summarizer(llm: Llm) -> Summarizer:
    def summarize(children: list[str]) -> str:
        words = min(120, 25 + 8 * len(children))
        items = "\n".join(f"- {t}" for t in children)
        return llm.complete(SUMMARY_PROMPT.format(n=len(children), words=words, items=items))

    return summarize


def extractive_summarizer(children: list[str]) -> str:
    """LLM-free stand-in for structure testing: the first words of each child."""
    heads = [" ".join(t.split()[:10]) for t in children[:8]]
    more = f" (+{len(children) - 8} more)" if len(children) > 8 else ""
    return "; ".join(heads) + more


def build(
    texts: list[str],
    embedder: Embedder,
    summarize: Summarizer,
    k: int = 32,
    resolution: float = 1.0,
    max_workers: int = 8,
) -> Tree:
    if not texts:
        return Tree()
    tree = Tree()
    for text, emb in zip(texts, embedder.embed(texts)):
        tree.add(text, emb)

    current = list(range(len(texts)))
    for _ in range(MAX_LEVELS):
        if len(current) == 1 and not tree[current[0]].is_leaf:
            break
        centroids = np.stack([_leaf_mean(tree, i) for i in current])
        groups = cluster_level(centroids, k, resolution) if len(current) > 1 else [[0]]
        if all(len(g) == 1 for g in groups):
            groups = [list(range(len(current)))]  # no progress: close with a root
        current = [
            current[g[0]] if len(g) == 1 else _add_parent(tree, [current[i] for i in g]) for g in groups
        ]
    if len(current) > 1 or tree[current[0]].is_leaf:
        current = [_add_parent(tree, current)]
    tree.root = current[0]

    _summarize_bottom_up(tree, summarize, max_workers)
    internal = [n for n in tree.nodes if not n.is_leaf]
    for node, emb in zip(internal, embedder.embed([n.text for n in internal])):
        node.embedding = emb
    compute_fidelity_loss(tree)
    return tree


def _leaf_mean(tree: Tree, node_id: int) -> np.ndarray:
    return np.mean([tree[i].embedding for i in tree.leaves_under(node_id)], axis=0)


def _add_parent(tree: Tree, kids: list[int]) -> int:
    if any(tree[c].is_leaf for c in kids) and not all(tree[c].is_leaf for c in kids):
        # Layer invariant: wrap leaves that sit beside internal siblings.
        kids = [tree.add(tree[c].text, tree[c].embedding, [c]) if tree[c].is_leaf else c for c in kids]
    placeholder = np.mean([tree[c].embedding for c in kids], axis=0)
    return tree.add("", placeholder, kids)


def _summarize_bottom_up(tree: Tree, summarize: Summarizer, max_workers: int) -> None:
    internal = sorted((n for n in tree.nodes if not n.is_leaf), key=lambda n: n.depth)
    with ThreadPoolExecutor(max_workers) as pool:
        for depth in sorted({n.depth for n in internal}):
            level = [n for n in internal if n.depth == depth]
            wrappers = [n for n in level if len(n.children) == 1]
            for n in wrappers:  # 1-child wrapper: copy, no LLM call
                n.text = tree[n.children[0]].text
            rest = [n for n in level if len(n.children) > 1]
            texts = pool.map(lambda n: summarize([tree[c].text for c in n.children]), rest)
            for n, text in zip(rest, texts):
                n.text = text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", help="JSON file: a list of strings")
    ap.add_argument("out", help="output tree JSON")
    ap.add_argument("--llm-base-url")
    ap.add_argument("--llm-model")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--resolution", type=float, default=1.0)
    args = ap.parse_args()

    texts = json.loads(Path(args.items).read_text())
    summarize = (
        llm_summarizer(Llm(args.llm_base_url, args.llm_model)) if args.llm_base_url else extractive_summarizer
    )
    tree = build(texts, Embedder(), summarize, args.k, args.resolution)
    tree.save(args.out)
    internal = sum(not n.is_leaf for n in tree.nodes)
    print(f"{len(texts)} leaves, {internal} internal nodes, height {tree[tree.root].depth}")


if __name__ == "__main__":
    main()
