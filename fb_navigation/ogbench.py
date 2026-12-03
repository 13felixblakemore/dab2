"""Shared maze geometry, observation transforms, and FB setup for OGBench."""

import numpy as np

from fb_navigation.agents.forward_backward_jax import FBLearner


class OGBenchMazeFB(FBLearner):
    def __init__(self, *args, continuous_action_box=True, **kwargs):
        super().__init__(*args, continuous_action_box=continuous_action_box, **kwargs)


def maze_geometry(env, grid_size, *, pointmaze=True):
    """Get a free-space grid in native OGBench units and the FB input transform."""
    layout = env.maze_map
    cell_size = env.ij_to_xy((0, 1))[0] - env.ij_to_xy((0, 0))[0]
    floor = np.asarray([env.ij_to_xy(ij) for ij in np.argwhere(layout == 0)])
    lower = floor.min(axis=0) - cell_size / 2
    upper = floor.max(axis=0) + cell_size / 2
    origin = (upper + lower) / 2
    scale = float((upper - lower).max() / 2)
    steps = np.maximum(2, np.rint((upper - lower) * grid_size / (2 * scale)).astype(int))
    x_edges, y_edges = [np.linspace(lo, hi, count + 1) for lo, hi, count in zip(lower, upper, steps)]
    x, y = np.meshgrid((x_edges[1:] + x_edges[:-1]) / 2, (y_edges[1:] + y_edges[:-1]) / 2)
    xy = np.stack((x, y), axis=-1)

    # AntMaze candidates come from full replay states with real poses. Its
    # projection grid only excludes wall interiors, without a fixed body radius.
    radius = env.model.geom("pointbody").size[0] if pointmaze else 0.0
    free = np.ones(x.shape, dtype=bool)
    for row, col in np.argwhere(layout == 1):
        wall = env.model.geom(f"block_{row}_{col}")
        delta = np.maximum(np.abs(xy - wall.pos[:2]) - wall.size[:2], 0)
        free &= np.sum(delta**2, axis=-1) > radius**2
    return x, y, free, origin, scale, (lower, upper)


def normalize_ant_observations(observations, metadata):
    normalized = observations.astype(np.float32, copy=True)
    normalized[:, :2] -= np.asarray(metadata["observation_origin"], dtype=np.float32)
    normalized[:, :2] /= metadata["observation_scale"]
    normalized[:, 2:] -= np.asarray(metadata["proprioception_mean"], dtype=np.float32)
    normalized[:, 2:] /= np.asarray(metadata["proprioception_scale"], dtype=np.float32)
    return normalized


def save_checkpoint(learner, path):
    temporary = path.with_suffix(".pkl.tmp")
    try:
        learner.save(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
