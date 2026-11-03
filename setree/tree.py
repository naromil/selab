"""The tree: nodes, the fidelity DP, and faithfulness.

Every node stores only its OWN embedding; the fidelity vector records how far that
embedding drifts from what its children actually say.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MIN_CONSENSUS_NORM = 1e-6


@dataclass
class Node:
    id: int
    text: str
    embedding: np.ndarray  # unit vector of `text`
    children: list[int] = field(default_factory=list)
    # Filled by compute_fidelity_loss(); leaves keep the zero defaults.
    fidelity: np.ndarray | None = None  # consensus(children) - embedding
    loss: float = 0.0
    depth: int = 0  # subtree depth: 0 for leaves, 1 + max child depth otherwise

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def consensus(self) -> np.ndarray:
        """embedding + fidelity: the unit direction the children agree on."""
        return self.embedding if self.fidelity is None else self.embedding + self.fidelity


@dataclass
class Tree:
    nodes: list[Node] = field(default_factory=list)
    root: int = -1

    def add(self, text: str, embedding: np.ndarray, children: list[int] | None = None) -> int:
        kids = list(children or [])
        depth = 1 + max(self.nodes[c].depth for c in kids) if kids else 0
        self.nodes.append(Node(len(self.nodes), text, embedding, kids, depth=depth))
        return len(self.nodes) - 1

    def __getitem__(self, node_id: int) -> Node:
        return self.nodes[node_id]

    def leaves_under(self, node_id: int) -> list[int]:
        stack, out = [node_id], []
        while stack:
            n = self.nodes[stack.pop()]
            if n.is_leaf:
                out.append(n.id)
            else:
                stack.extend(n.children)
        return out

    def parents(self) -> dict[int, int]:
        return {c: n.id for n in self.nodes for c in n.children}

    # -- persistence: one JSON file, embeddings as lists ---------------------

    def save(self, path: Path) -> None:
        data = {
            "root": self.root,
            "nodes": [
                {"text": n.text, "embedding": n.embedding.tolist(), "children": n.children}
                for n in self.nodes
            ],
        }
        Path(path).write_text(json.dumps(data))

    @staticmethod
    def load(path: Path) -> Tree:
        data = json.loads(Path(path).read_text())
        tree = Tree(root=data["root"])
        for i, d in enumerate(data["nodes"]):
            tree.nodes.append(Node(i, d["text"], np.asarray(d["embedding"], dtype=np.float32), d["children"]))
        compute_depths(tree)
        compute_fidelity_loss(tree)
        return tree


def compute_depths(tree: Tree) -> None:
    def walk(i: int) -> int:
        n = tree[i]
        n.depth = 1 + max(walk(c) for c in n.children) if n.children else 0
        return n.depth

    if tree.root >= 0:
        walk(tree.root)


def compute_fidelity_loss(tree: Tree) -> None:
    """Bottom-up DP (ADR-0003, spherical form). For an internal node P:

        m(P)        = mean_i consensus(C_i)
        m_hat(P)    = m / |m|            (0 when |m| < 1e-6)
        fidelity(P) = m_hat(P) - emb(P)
        loss(P)     = |fidelity(P)| + max(0, 1 - |m|) + mean_i loss(C_i)

    |fidelity| measures how badly P's summary misstates its children;
    1 - |m| measures how much the children disagree with each other.
    """

    def walk(i: int) -> None:
        n = tree[i]
        if n.is_leaf:
            n.fidelity, n.loss = None, 0.0
            return
        for c in n.children:
            walk(c)
        kids = [tree[c] for c in n.children]
        m = np.mean([k.consensus for k in kids], axis=0)
        m_norm = float(np.linalg.norm(m))
        m_hat = m / m_norm if m_norm >= MIN_CONSENSUS_NORM else np.zeros_like(m)
        n.fidelity = m_hat - n.embedding
        n.loss = (
            float(np.linalg.norm(n.fidelity))
            + max(0.0, 1.0 - m_norm)
            + float(np.mean([k.loss for k in kids]))
        )

    if tree.root >= 0:
        walk(tree.root)


def per_level_loss(node: Node) -> float:
    return node.loss / (node.depth + 1)


def faithfulness(node: Node) -> int | None:
    """round(100 * cos(emb, consensus)) in [-100, 100]; None = unknown.

    How much a node's own summary points where its children point. Leaves are
    their own truth (100).
    """
    if node.fidelity is None or np.linalg.norm(node.fidelity) < MIN_CONSENSUS_NORM:
        return 100
    c = node.consensus
    denom = float(np.linalg.norm(node.embedding) * np.linalg.norm(c))
    if denom < MIN_CONSENSUS_NORM:
        return None
    cos = float(np.clip(np.dot(node.embedding, c) / denom, -1.0, 1.0))
    return int(np.clip(round(100 * cos), -100, 100))
