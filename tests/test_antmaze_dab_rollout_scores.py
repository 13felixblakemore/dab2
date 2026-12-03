"""Empirical DAB uses identical first-hit events under both discounts."""

import unittest

import numpy as np

from fb_navigation.diagnostics.antmaze_dab_rollout_scores import discounted_first_hits


class AntMazeRolloutScoresTests(unittest.TestCase):
    def test_first_hit_counts_misses_ties_and_pair_exclusions(self):
        first = np.array([
            [[0, 3, 6, 4], [5, 4, 0, 4]],
            [[0, -1, 5, 20], [3, 7, 0, 8]],
        ])
        goal = np.array([[3, 4], [-1, 8]])
        starts, goals = np.array([0, 2]), np.array([1, 3])
        support = np.ones((2, 2), dtype=bool)
        scores, hits, counts = discounted_first_hits(first, goal, starts, goals, support, 20)
        np.testing.assert_array_equal(counts, np.full((2, 2), 2))
        np.testing.assert_array_equal(hits.sum(axis=(0, 1)), [1, 1, 1, 1])
        for gamma, grid in scores.items():
            np.testing.assert_allclose(grid, np.power(gamma, [[3, 7], [5, 20]]) / 2)

    def test_unscored_cells_are_zero_even_when_visited(self):
        first = np.array([[[0, 8, 3, 4]]])
        goal = np.array([[8]])
        support = np.array([[True, True], [False, True]])
        scores, hits, counts = discounted_first_hits(first, goal, np.array([0]), np.array([1]), support, 8)
        np.testing.assert_array_equal(counts, [[0, 0], [0, 1]])
        np.testing.assert_array_equal(hits.sum(axis=(0, 1)), [0, 0, 0, 1])
        for gamma, grid in scores.items():
            np.testing.assert_allclose(grid, [[0, 0], [0, gamma**4]])
