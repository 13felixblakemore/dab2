"""Sample held-out starts with comparable AntMaze route geometry."""

import warnings

import numpy as np


REFERENCE_GOAL_IDS = (508063, 129833, 147472)
ROUTE_COHORTS = ("near_clear", "far_clear", "wall_detour")


def crosses_walls(starts, goal, walls, margin):
    """Test straight XY segments against the wall rectangles."""
    delta = starts - goal
    parallel = delta == 0
    denominator = np.where(parallel, 1.0, delta)
    crossed = np.zeros(len(starts), dtype=bool)
    for center, half_width in walls:
        size = half_width + margin
        if np.any(size <= 0):
            continue
        goal_from_center = goal - center
        enter = (-size - goal_from_center) / denominator
        exit = (size - goal_from_center) / denominator
        lower = np.where(parallel, -np.inf, np.minimum(enter, exit)).max(axis=1)
        upper = np.where(parallel, np.inf, np.maximum(enter, exit)).min(axis=1)
        on_slab = ~np.any(parallel & (np.abs(goal_from_center) > size), axis=1)
        crossed |= on_slab & (np.maximum(lower, 0) <= np.minimum(upper, 1))
    return crossed


def sample_route_cohorts(observations, split_index, maze, *, seed=0, per_cohort=6):
    """Return start row IDs, goal row IDs, and aligned labels for three goals.

    The reference goal coordinates are snapped to poses in the held-out tail.
    Clear segments avoid walls expanded by 0.25 units and detour segments
    cross walls contracted by 0.25 units. Starts are sampled without
    replacement per goal. When a cohort lacks replay coverage, widen its
    distance interval and report the bounds used, or raise with the counts.
    """
    xy = np.asarray(observations)[:, :2]
    if not 0 < split_index < len(xy) or per_cohort < 1:
        raise ValueError("Expected a nonempty held-out tail and a positive per-cohort sample size")
    if len(xy) <= max(REFERENCE_GOAL_IDS):
        raise ValueError("Reference goal IDs require the full AntMaze Medium Navigate replay")
    holdout = xy[split_index:]
    walls = []
    for row, col in np.argwhere(maze.maze_map == 1):
        geom = maze.model.geom(f"block_{row}_{col}")
        walls.append((geom.pos[:2].copy(), geom.size[:2].copy()))
    if not walls:
        raise ValueError("The maze does not contain any block wall geometries")

    random = np.random.default_rng(seed)
    labels = np.repeat(ROUTE_COHORTS, per_cohort)
    starts = []
    goals = []
    for reference in REFERENCE_GOAL_IDS:
        snap_distance = np.linalg.norm(holdout - xy[reference], axis=1)
        goal_index = np.argmin(snap_distance)
        goal = holdout[goal_index]
        if snap_distance[goal_index] > 0.5:
            warnings.warn(
                f"Reference goal {reference} snapped {snap_distance[goal_index]:.2f} units to held-out replay.",
                stacklevel=2,
            )
        goals.append(goal_index + split_index)
        distances = np.linalg.norm(holdout - goal, axis=1)
        # Segment classification only needs the radius of the widest cohort.
        nearby = np.flatnonzero((distances >= 0.75) & (distances <= 12))
        near_distances = distances[nearby]
        clear = ~crosses_walls(holdout[nearby], goal, walls, margin=0.25)
        detour = crosses_walls(holdout[nearby], goal, walls, margin=-0.25)
        used = np.zeros(len(holdout), dtype=bool)
        goal_starts = []
        for name, route, interval, fallback in zip(
            ROUTE_COHORTS,
            (clear, clear, detour),
            ((1, 3), (5, 9), (5, 9)),
            ((0.75, 4), (4, 12), (4, 12)),
        ):
            lower, upper = interval
            available = route & ~used[nearby]
            candidate = nearby[available & (near_distances >= lower) & (near_distances <= upper)]
            if len(candidate) < per_cohort:
                original_count = len(candidate)
                lower, upper = fallback
                candidate = nearby[available & (near_distances >= lower) & (near_distances <= upper)]
                if len(candidate) < per_cohort:
                    raise ValueError(
                        f"Goal {reference} has {len(candidate)} held-out {name} starts in {fallback}, "
                        f"including {original_count} in {interval}. Requested {per_cohort}."
                    )
                warnings.warn(
                    f"Goal {reference} has {original_count} {name} starts in {interval}. "
                    f"Sampling from {len(candidate)} starts in {fallback}.",
                    stacklevel=2,
                )
            selected = random.choice(candidate, per_cohort, replace=False)
            used[selected] = True
            goal_starts.extend(selected + split_index)
        starts.append(goal_starts)
    return np.asarray(starts), np.asarray(goals), np.tile(labels, (len(goals), 1))
