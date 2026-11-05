"""Flat top-k retrieval, used by the single-shot baseline (eval.py) and the SEARCH tool."""

from __future__ import annotations

import numpy as np


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def pack(items: list[str], ids: list[int], budget: int) -> list[int]:
    """The given items, in order, skipping any that no longer fit in `budget` tokens."""
    chosen, used = [], 0
    for i in ids:
        cost = estimate_tokens(items[i])
        if used + cost <= budget:
            chosen.append(i)
            used += cost
    return chosen


def flat_topk(item_embs: np.ndarray, items: list[str], q: np.ndarray, budget: int) -> list[int]:
    """Most similar items, greedily packed into `budget` tokens."""
    return pack(items, [int(i) for i in np.argsort(-(item_embs @ q), kind="stable")], budget)
