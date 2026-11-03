"""Retrieval: the greedy tree cover.

A tree cover is a set of selected nodes such that every leaf has at least one
selected ancestor (or is selected itself). So nothing in the knowledge base is
ever silently dropped: at worst it is represented by a coarse summary, and the
agent can see that summary and decide to look deeper.

The cover grows from the root. One global max-heap holds every unselected
child of a selected node, scored by `capability`; the best child is selected
if it fits the token budget, and its own children join the heap.

`expand` is the same walk started at any node instead of the root: the cover
of that node's subtree, which is how an agent follows a summary downward.

A parent whose children are ALL selected is "carried": it stays selected (the
selected set must stay connected to the root) but is hidden from the output,
because its children already say everything it says, in more detail.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .tree import Tree, faithfulness, per_level_loss


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def capability(tree: Tree, parent_id: int, child_id: int, q_unit: np.ndarray, beta: float) -> float:
    """How much selecting this child improves on its parent for this query.

        dot(q, consensus(C) - emb(P))  +  beta * per_level_loss(P)

    First term: how much more the child points toward the query than the
    parent's summary does. Second term: how unreliable the parent is (a lossy
    parent is worth opening up regardless of direction).
    """
    p, c = tree[parent_id], tree[child_id]
    return float(np.dot(q_unit, c.consensus - p.embedding)) + beta * per_level_loss(p)


@dataclass
class Selected:
    id: int
    depth: int  # distance from the root, for indentation


@dataclass
class Cover:
    nodes: list[Selected]  # non-carried selected nodes, in tree (pre-)order
    tokens: int


def select_cover(
    tree: Tree,
    q_unit: np.ndarray,
    max_tokens: int,
    beta: float = 1.0,
    tau: float | None = None,
    start: int | None = None,
) -> Cover:
    """Cover of the whole tree, or of the subtree under `start` (= expand)."""
    if max_tokens <= 0 or tree.root < 0:
        return Cover([], 0)
    root = tree[tree.root if start is None else start]
    root_tokens = estimate_tokens(root.text)
    if root_tokens > max_tokens:
        # Last resort: the root alone is the only node that covers everything.
        return Cover([Selected(root.id, 0)], root_tokens)

    selected, carried = {root.id}, set()
    used = root_tokens
    # heapq is a min-heap: push -score; ties break on the lowest child id.
    heap: list[tuple[float, int, int]] = []

    def push_children(parent_id: int) -> None:
        for c in tree[parent_id].children:
            heapq.heappush(heap, (-capability(tree, parent_id, c, q_unit, beta), c, parent_id))

    push_children(root.id)
    while heap:
        neg_score, child_id, parent_id = heapq.heappop(heap)
        if tau is not None and -neg_score < tau:
            break  # sorted heap: everything left scores lower still
        parent = tree[parent_id]
        cost = estimate_tokens(tree[child_id].text)
        # Selecting this child may complete its parent's child set -> parent carried.
        parent_carried = all(s == child_id or s in selected for s in parent.children)
        new_used = used + cost - (estimate_tokens(parent.text) if parent_carried else 0)
        if new_used > max_tokens:
            continue  # does not fit; smaller children later in the heap still may
        selected.add(child_id)
        used = new_used
        if parent_carried:
            carried.add(parent_id)
        push_children(child_id)

    # Emit non-carried selected nodes in tree order.
    out: list[Selected] = []
    stack = [(root.id, 0)]
    while stack:
        nid, depth = stack.pop()
        if nid not in carried:
            out.append(Selected(nid, depth))
        stack.extend((c, depth + 1) for c in reversed(tree[nid].children) if c in selected)
    return Cover(out, used)


def assemble_context(tree: Tree, cover: Cover) -> str:
    """One line per node, indented by depth, tagged with id, faithfulness and,
    for summaries, how many leaves sit underneath (the "roadmap" signal)."""
    lines = []
    for s in cover.nodes:
        n = tree[s.id]
        f = faithfulness(n)
        tag = f"[id={n.id}, faithfulness={'unknown' if f is None else f'{f}%'}"
        if not n.is_leaf:
            tag += f", covers={len(tree.leaves_under(n.id))} items"
        lines.append(f"{'  ' * s.depth}{tag}] {n.text}")
    return "\n".join(lines)
