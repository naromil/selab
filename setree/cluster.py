"""Graph clustering for the build.

knn_graph:          cosine kNN graph, positive weights only.
louvain:            modularity communities. A compact Louvain: ~60 lines, no dependency.
natural_subcluster: split each community again while the split makes progress,
                    so a community is kept only when it is genuinely one topic.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

Graph = dict[int, dict[int, float]]  # adjacency: u -> {v: weight}, symmetric


def knn_graph(vectors: np.ndarray, k: int) -> Graph:
    n = len(vectors)
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    g: Graph = {i: {} for i in range(n)}
    k = min(k, n - 1)
    for i in range(n):
        if k <= 0:
            break
        for j in np.argsort(-sim[i], kind="stable")[:k]:
            w = float(sim[i, j])
            if w > 0:
                g[i][int(j)] = g[int(j)][i] = w
    return g


def louvain(g: Graph, resolution: float = 1.0) -> list[int]:
    """Returns a community id per vertex (dense, ordered by lowest member)."""
    membership = list(range(len(g)))  # vertex -> community, tracked across levels
    graph = g
    while True:
        local, moved = _local_moving(graph, resolution)
        membership = [local[c] for c in membership]
        if not moved:
            break
        graph = _aggregate(graph, local)
    # Renumber densely in order of first appearance (= lowest member id).
    dense: dict[int, int] = {}
    return [dense.setdefault(c, len(dense)) for c in membership]


def _local_moving(g: Graph, resolution: float) -> tuple[list[int], bool]:
    n = len(g)
    degree = [sum(g[u].values()) for u in range(n)]
    two_m = sum(degree)
    comm = list(range(n))
    if two_m == 0:
        return comm, False
    total = degree[:]  # sum of degrees per community
    moved_any, improved = False, True
    while improved:
        improved = False
        for u in range(n):  # fixed order -> deterministic
            links: dict[int, float] = defaultdict(float)
            for v, w in g[u].items():
                if v != u:
                    links[comm[v]] += w
            old = comm[u]
            total[old] -= degree[u]

            scale = resolution * degree[u] / two_m
            best, best_gain = old, links.get(old, 0.0) - scale * total[old]
            for c in sorted(links):
                c_gain = links[c] - scale * total[c]
                if c_gain > best_gain + 1e-12:
                    best, best_gain = c, c_gain
            comm[u] = best
            total[best] += degree[u]
            if best != old:
                improved = moved_any = True
    dense: dict[int, int] = {}
    return [dense.setdefault(c, len(dense)) for c in comm], moved_any


def _aggregate(g: Graph, comm: list[int]) -> Graph:
    agg: Graph = {c: {} for c in range(max(comm) + 1)}
    for u, nbrs in g.items():
        for v, w in nbrs.items():
            cu, cv = comm[u], comm[v]
            agg[cu][cv] = agg[cu].get(cv, 0.0) + w
    return agg


def natural_subcluster(members: list[int], vectors: np.ndarray, resolution: float) -> list[list[int]]:
    """Recursively split `members` while louvain finds >= 2 pieces."""
    if len(members) < 2:
        return [members]
    sub = louvain(knn_graph(vectors[members], len(members) - 1), resolution)
    if max(sub) == 0:
        return [members]  # one genuine topic: keep it flat
    out: list[list[int]] = []
    for c in range(max(sub) + 1):
        out += natural_subcluster([m for m, s in zip(members, sub) if s == c], vectors, resolution)
    return out


def cluster_level(vectors: np.ndarray, k: int = 32, resolution: float = 1.0) -> list[list[int]]:
    """One level of the build: kNN -> louvain -> natural_subcluster."""
    comm = louvain(knn_graph(vectors, k), resolution)
    groups: list[list[int]] = [[] for _ in range(max(comm) + 1)]
    for i, c in enumerate(comm):
        groups[c].append(i)
    return [piece for g in groups for piece in natural_subcluster(g, vectors, resolution)]
