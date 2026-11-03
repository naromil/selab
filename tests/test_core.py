"""Model-free tests: cover invariant, carry rule, fidelity DP, clustering."""

import unittest

import numpy as np

from setree.cluster import cluster_level
from setree.retrieve import select_cover
from setree.tree import Tree, compute_fidelity_loss, faithfulness


def unit(*xs: float) -> np.ndarray:
    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def toy_tree() -> Tree:
    """root -> {A -> {a1, a2}, B -> {b1, b2}} in 2-D."""
    t = Tree()
    a1, a2 = t.add("a1 " * 8, unit(1, 0.1)), t.add("a2 " * 8, unit(1, -0.1))
    b1, b2 = t.add("b1 " * 8, unit(0.1, 1)), t.add("b2 " * 8, unit(-0.1, 1))
    a = t.add("A " * 8, unit(1, 0), [a1, a2])
    b = t.add("B " * 8, unit(0, 1), [b1, b2])
    t.root = t.add("R " * 8, unit(1, 1), [a, b])
    compute_fidelity_loss(t)
    return t


def covered(t: Tree, ids: set[int]) -> set[int]:
    return {leaf for i in ids for leaf in t.leaves_under(i)}


class CoverTest(unittest.TestCase):
    def test_every_leaf_covered_at_every_budget(self):
        t = toy_tree()
        leaves = {n.id for n in t.nodes if n.is_leaf}
        for budget in range(6, 40):
            ids = {s.id for s in select_cover(t, unit(1, 0), budget).nodes}
            self.assertEqual(covered(t, ids), leaves, budget)

    def test_query_direction_expands_matching_branch_first(self):
        t = toy_tree()
        ids = {s.id for s in select_cover(t, unit(1, 0), 16).nodes}
        self.assertTrue({0, 1} <= ids)  # A's leaves opened (A itself is now carried)
        self.assertIn(5, ids)  # B stays a summary
        self.assertFalse({2, 3} & ids)

    def test_fully_expanded_parent_is_carried(self):
        t = toy_tree()
        ids = [s.id for s in select_cover(t, unit(1, 0), 1000).nodes]
        self.assertEqual(sorted(ids), [0, 1, 2, 3])  # only leaves remain visible

    def test_expand_covers_exactly_the_subtree(self):
        t = toy_tree()
        for budget in (4, 8, 1000):
            ids = {s.id for s in select_cover(t, unit(0, 1), budget, start=5).nodes}
            self.assertEqual(covered(t, ids), {2, 3}, budget)

    def test_root_is_last_resort(self):
        cover = select_cover(toy_tree(), unit(1, 0), 1)
        self.assertEqual([s.id for s in cover.nodes], [6])


class FidelityTest(unittest.TestCase):
    def test_faithful_parent_scores_100(self):
        t = toy_tree()
        self.assertEqual(faithfulness(t[4]), 100)

    def test_misleading_summary_loses_faithfulness(self):
        t = toy_tree()
        t[4].embedding = unit(0, 1)  # A's summary points toward B's topic
        compute_fidelity_loss(t)
        self.assertLess(faithfulness(t[4]), 10)
        self.assertGreater(t[4].loss, 1.0)


class ClusterTest(unittest.TestCase):
    def test_two_clear_groups(self):
        rng = np.random.default_rng(0)
        x = np.concatenate([rng.normal([5, 0, 0], 0.3, (6, 3)), rng.normal([0, 5, 0], 0.3, (6, 3))])
        groups = cluster_level(x.astype(np.float32), k=4)
        self.assertTrue(all(set(g) <= set(range(6)) or set(g) <= set(range(6, 12)) for g in groups))


if __name__ == "__main__":
    unittest.main()
