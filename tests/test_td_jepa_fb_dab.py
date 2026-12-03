"""Tests for reference-aware DAB calculations and replay pair sampling."""

import unittest

import numpy as np

from fb_navigation.diagnostics.td_jepa_fb_dab import occupancy_terms, project, sample_uniform_cell_pairs
from fb_navigation.diagnostics.td_jepa_fb_reference import weight_cell_embedding_sums


class ReferenceAwareDABTests(unittest.TestCase):
    def test_dataset_mass_recovers_discounted_first_hit(self):
        transition = np.array([
            [0.2, 0.35, 0.3, 0.15],
            [0.2, 0.5, 0.1, 0.2],
            [0.1, 0.3, 0.5, 0.1],
            [0.3, 0.1, 0.1, 0.5],
        ])
        discount = 0.9
        next_measure = transition @ np.linalg.inv(np.eye(4) - discount * transition)
        counts = np.array([5, 20, 25, 50])
        # With each cell a single state, this basis expresses next_measure as
        # a density with respect to the non-uniform dataset distribution.
        backward = np.diag(counts.sum() / counts)
        predictions = next_measure[[0, 2, 1]][None]
        expected = np.linalg.solve(
            np.eye(2) - discount * transition[np.ix_([0, 3], [0, 3])],
            discount * transition[[0, 3], 1],
        )[0]

        def dab_for(reference):
            weights = weight_cell_embedding_sums(
                backward, np.ones(4, dtype=int), counts, counts.sum(), reference_measure=reference,
            )
            terms = occupancy_terms(
                predictions, weights[[1]], weights[[2]], np.array([1]), np.array([0]), np.array([2]), discount,
            )
            result = project(terms, np.ones((1, 1), dtype=bool), np.array([1]), np.ones((2, 2), dtype=bool))
            self.assertTrue(result["scored_cell_mask"][0, 1])
            self.assertEqual(result["cell_dab"][0, 0], 0)
            return result["cell_dab"][0, 1]

        self.assertAlmostEqual(dab_for("dataset"), expected)
        self.assertNotAlmostEqual(dab_for("uniform-cells"), expected)


class UniformCellPairTests(unittest.TestCase):
    def test_supported_distinct_cell_pairs_ignore_replay_frequency(self):
        origin_cells = np.repeat([-1, 0, 1, 2, 3], [300, 1000, 1, 9, 200])
        destination_counts = np.array([1000, 1, 9, 0, 18])
        starts, goals = sample_uniform_cell_pairs(
            origin_cells, destination_counts, 6000, np.random.default_rng(3917),
        )

        self.assertEqual(starts.shape, (6000,))
        self.assertEqual(goals.shape, (6000,))
        self.assertTrue(np.all((starts >= 0) & (starts < len(origin_cells))))
        self.assertTrue(np.all((goals >= 0) & (goals < len(origin_cells))))
        start_cells, goal_cells = origin_cells[starts], origin_cells[goals]
        np.testing.assert_array_equal(np.unique(start_cells), [0, 1, 2])
        np.testing.assert_array_equal(np.unique(goal_cells), [0, 1, 2])
        self.assertTrue(np.all(start_cells != goal_cells))
        counts = np.bincount(3 * start_cells + goal_cells, minlength=9).reshape(3, 3)
        np.testing.assert_allclose(counts[~np.eye(3, dtype=bool)], 1000, rtol=0, atol=130)

        # Cell 2 has nine possible replay poses. Its rows should also be
        # sampled uniformly after it has been selected.
        cell_two_rows = np.flatnonzero(origin_cells == 2)
        for rows in (starts[start_cells == 2], goals[goal_cells == 2]):
            _, pose_counts = np.unique(rows, return_counts=True)
            np.testing.assert_array_equal(np.unique(rows), cell_two_rows)
            np.testing.assert_allclose(pose_counts, len(rows) / len(cell_two_rows), rtol=0, atol=65)

    def test_fixed_seed_reproduces_pose_rows(self):
        origin_cells = np.repeat([0, 2, 3], [8, 4, 12])
        destination_counts = np.array([8, 0, 4, 12])
        first = sample_uniform_cell_pairs(origin_cells, destination_counts, 32, np.random.default_rng(42))
        second = sample_uniform_cell_pairs(origin_cells, destination_counts, 32, np.random.default_rng(42))
        for actual, expected in zip(first, second, strict=True):
            np.testing.assert_array_equal(actual, expected)
