"""Integrate learned FB destination embeddings over AntMaze cells."""

import numpy as np


REFERENCE_MEASURES = ("dataset", "uniform-cells")


def reference_cell_weights(full_counts, replay_size, reference_measure):
    """Return the reference mass per cell for the chosen weighting.

    Dataset weighting uses the full next-observation replay count, including
    observations outside the plotted support. Uniform-cell weighting retains
    the observed poses inside each cell and reweights the spatial marginal.
    It is a sensitivity check for a density trained against the replay data.
    """
    counts = np.asarray(full_counts, dtype=np.float64)
    if counts.ndim != 1 or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Expected a vector of finite, nonnegative destination counts")
    if replay_size <= 0 or counts.sum() > replay_size:
        raise ValueError("Replay size must be positive and include all counted destinations")
    if reference_measure == "dataset":
        return counts / replay_size
    if reference_measure == "uniform-cells":
        occupied = counts > 0
        return occupied / max(1, np.count_nonzero(occupied))
    raise ValueError(f"Unknown reference measure: {reference_measure}")


def weight_cell_embedding_sums(
    embedding_sums, sample_counts, full_counts, replay_size, *, reference_measure,
):
    """Convert chunked embedding sums to reference-weighted destination vectors."""
    sums = np.asarray(embedding_sums, dtype=np.float64)
    sampled = np.asarray(sample_counts)
    full = np.asarray(full_counts)
    weights = reference_cell_weights(full, replay_size, reference_measure)
    if sums.ndim != 2 or sums.shape[0] != len(weights) or sampled.shape != weights.shape:
        raise ValueError("Cell embedding sums and counts must share the same cell dimension")
    if np.any(sampled < 0) or np.any(sampled > full) or not np.array_equal(sampled > 0, full > 0):
        raise ValueError("Expected at least one sampled embedding for every occupied cell")
    return sums * (weights / np.maximum(sampled, 1))[:, None]


def destination_embeddings_by_cell(
    embeddings, sampled_cells, full_counts, replay_size, *, reference_measure,
):
    """Return each cell's mass times its mean sampled backward embedding."""
    vectors = np.asarray(embeddings)
    cells = np.asarray(sampled_cells)
    cell_count = len(full_counts)
    if vectors.ndim != 2 or cells.shape != (len(vectors),):
        raise ValueError("Expected one destination cell index per embedding")
    if not np.issubdtype(cells.dtype, np.integer) or np.any(cells < 0) or np.any(cells >= cell_count):
        raise ValueError("Destination cell indices must be integers in the counted grid")
    sums = np.zeros((cell_count, vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, cells, vectors)
    sampled = np.bincount(cells, minlength=cell_count)
    return weight_cell_embedding_sums(sums, sampled, full_counts, replay_size, reference_measure=reference_measure)
