import unittest

import numpy as np

from fb_navigation.diagnostics.td_jepa_fb_reference import (
    destination_embeddings_by_cell,
    reference_cell_weights,
    weight_cell_embedding_sums,
)


class ReferenceMeasureTests(unittest.TestCase):
    def test_dataset_uses_full_replay_frequencies_with_outside_mass(self):
        counts = [6, 0, 2]
        weights = reference_cell_weights(counts, 10, "dataset")
        np.testing.assert_allclose(weights, [0.6, 0.0, 0.2])
        np.testing.assert_allclose(weights.sum(), 0.8)

        # The selected embeddings have equal sample counts despite the unequal full counts.
        embeddings = [[2.0, 0.0], [4.0, 4.0], [1.0, 2.0], [3.0, 2.0]]
        actual = destination_embeddings_by_cell(
            embeddings, [0, 0, 2, 2], counts, 10, reference_measure="dataset",
        )
        np.testing.assert_allclose(actual, [[1.8, 1.2], [0.0, 0.0], [0.4, 0.4]])

    def test_uniform_cells_keeps_dataset_conditional_embedding_means(self):
        actual = weight_cell_embedding_sums(
            [[6.0, 4.0], [0.0, 0.0], [4.0, 4.0]], [2, 0, 2], [6, 0, 2], 10,
            reference_measure="uniform-cells",
        )
        np.testing.assert_allclose(actual, [[1.5, 1.0], [0.0, 0.0], [1.0, 1.0]])

    def test_missing_occupied_cell_embeddings_fail_loudly(self):
        with self.assertRaises(ValueError):
            destination_embeddings_by_cell([[1.0]], [0], [2, 3], 5, reference_measure="dataset")
