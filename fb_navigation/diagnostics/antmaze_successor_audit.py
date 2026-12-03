"""Compare learned AntMaze successor densities with continuing MuJoCo rollouts."""

import argparse
import csv
import time
from pathlib import Path
from textwrap import fill

import jax
import matplotlib
import mujoco
import numpy as np
import ogbench
from matplotlib.colors import SymLogNorm
from ogbench.utils import load_dataset

from dab_first_hitting import compute_density_terms, evaluate_first_hitting
from evaluate_ogbench_options import make_policy
from run_ogbench_fb_pipeline import OGBenchMazeFB, maze_geometry, normalize_ant_observations

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def grid_cells(points, bounds, shape):
    lower, upper = bounds
    indices = np.floor((points - lower) / (upper - lower) * shape[::-1]).astype(int)
    valid = ((indices >= 0) & (indices < shape[::-1])).all(axis=-1)
    indices = np.clip(indices, 0, np.asarray(shape[::-1]) - 1)
    return np.where(valid, indices[..., 1] * shape[1] + indices[..., 0], np.prod(shape))


def forward_policy(learner, seed):
    online = learner.state["params"]["f"]
    target = learner.state["target"]["f"]

    @jax.jit
    def embed(states, tasks):
        features = learner.featuriser.transform(states)
        if learner.use_actor:
            actions = learner.actor_policy_actions(learner.state["actor"]["target"], target, features, tasks)
            return learner.forward_network.apply(online, features, tasks, actions)
        return learner.continuous_policy_embedding(
            online, target, features, tasks, jax.random.PRNGKey(seed),
            temperature=learner.temperature, proposal_sets=1,
        )

    return embed


def simulate(maze, learner, normalize, starts, goals, tasks, args, *, full_state=False):
    action = make_policy(learner, 1, args.seed, "boltzmann", learner.temperature, 0.0)
    width = starts.shape[-1] if full_state else 2
    poses = np.empty((*starts.shape[:2], args.horizon + 1, width), dtype=np.float32)
    saturated = np.zeros(starts.shape[:2], dtype=float)
    original_data = maze.data
    simulations = [mujoco.MjData(maze.model) for _ in starts[0]]
    try:
        for i, (states, goal, task) in enumerate(zip(starts, goals, tasks)):
            maze.data = original_data
            maze.set_goal(goal_xy=goal)
            states = states.copy()
            for data, state in zip(simulations, states):
                mujoco.mj_resetData(maze.model, data)
                data.qpos[:] = state[:maze.model.nq]
                data.qvel[:] = state[maze.model.nq:]
                mujoco.mj_forward(maze.model, data)
            poses[i, :, 0] = states[:, :width]
            key = jax.random.fold_in(jax.random.PRNGKey(args.seed), i)
            for step in range(1, args.horizon + 1):
                key, action_key = jax.random.split(key)
                actions = np.asarray(action(normalize(states), task, action_key))
                saturated[i] += (np.abs(actions) >= 0.99 * learner.action_limit).mean(axis=-1)
                for j, (data, control) in enumerate(zip(simulations, actions)):
                    maze.data = data
                    maze.step(control)
                    states[j] = maze.get_ob()
                poses[i, :, step] = states[:, :width]
    finally:
        maze.data = original_data
    return poses, saturated / args.horizon


def summarize(label, learner, normalize, observations, start_ids, goal_ids, reference_ids,
              candidate_ids, candidate_cells, maze, grid, args):
    x, _, _, _, _, bounds = grid
    starts = observations[start_ids]
    goals = observations[goal_ids, :2]
    start_states = normalize(starts.reshape(-1, starts.shape[-1]))
    goal_states = normalize(observations[goal_ids])
    tasks = np.asarray(learner.embed_B(goal_states))
    repeated_goals = np.repeat(goal_states, starts.shape[1], axis=0)
    repeated_tasks = np.repeat(tasks, starts.shape[1], axis=0)
    forward = np.asarray(forward_policy(learner, args.seed)(start_states, repeated_tasks))
    print(f"{label} computed policy embeddings", flush=True)
    reference_states = observations[reference_ids]
    reference_b = np.concatenate([
        np.asarray(learner.embed_B(normalize(batch))) for batch in np.array_split(reference_states, 16)
    ])
    density = forward.astype(np.float64) @ reference_b.astype(np.float64).T
    candidate_states = normalize(observations[candidate_ids])
    terms = compute_density_terms(
        learner, candidate_states, learner.embed_B(candidate_states), start_states, repeated_goals,
        repeated_tasks, "actor" if learner.use_actor else "softmax", learner.temperature, 2,
        args.seed, proposal_sets=1,
    )
    dab = evaluate_first_hitting(terms, 1e-5, 1e-3, 0.05)
    print(f"{label} computed DAB terms, starting MuJoCo", flush=True)
    poses, saturated = simulate(maze, learner, normalize, starts, goals, tasks, args)
    disc = learner.discount_factor
    weights = disc ** np.arange(args.horizon + 1)
    measured_cells = grid_cells(poses, bounds, x.shape)
    reference_cells = grid_cells(reference_states[:, :2], bounds, x.shape)
    predicted_maps = []
    measured_maps = []
    measured_hits = np.zeros_like(dab["raw"])
    rows = []
    for n, (i, j) in enumerate(np.ndindex(start_ids.shape)):
        predicted = np.bincount(reference_cells, density[n], minlength=x.size + 1) / len(reference_ids)
        measured = np.bincount(measured_cells[i, j], weights, minlength=x.size + 1)
        predicted_maps.append(predicted[:-1].reshape(x.shape))
        measured_maps.append(measured[:-1].reshape(x.shape))
        positive = np.maximum(predicted, 0)
        tv = 0.5 * np.abs(positive / max(positive.sum(), 1e-12) - measured / weights.sum()).sum()
        distance = np.linalg.norm(poses[i, j] - goals[i], axis=-1)
        goal_mask = distance <= maze._goal_tol
        hit_indices = np.flatnonzero(goal_mask)
        horizon_to_goal = int(hit_indices[0]) if hit_indices.size else args.horizon + 1
        reference_goal = np.linalg.norm(reference_states[:, :2] - goals[i], axis=-1) <= maze._goal_tol
        first_entry = np.full(x.size + 1, args.horizon + 1)
        np.minimum.at(first_entry, measured_cells[i, j], np.arange(args.horizon + 1))
        hit_first = first_entry[candidate_cells] < horizon_to_goal
        measured_hits[n] = np.where(hit_first, disc ** first_entry[candidate_cells], 0)
        stable = dab["stable_mask"][n]
        plausible = dab["plausible_mask"][n]
        score = np.clip(dab["raw"][n, stable], 0, 1)
        rows.append(dict(
            checkpoint=label, pair=i, pose=j, start_id=int(start_ids[i, j]), goal_id=int(goal_ids[i]),
            goal_hit=int(bool(hit_indices.size)), closest_distance=distance.min(),
            saturated_action_fraction=saturated[i, j], expected_mass=1 / (1 - disc),
            predicted_mass=predicted.sum(), measured_mass=measured.sum(),
            negative_density_fraction=(density[n] < 0).mean(),
            negative_absolute_mass=np.maximum(-density[n], 0).sum() / max(abs(density[n]).sum(), 1e-12),
            positive_shape_tv=tv, predicted_goal_mass=density[n, reference_goal].sum() / len(reference_ids),
            measured_goal_mass=weights[goal_mask].sum(), task_norm=np.linalg.norm(tasks[i]),
            nonpositive_goal_self=int(terms[3][n] <= 0), stable=stable.mean(), plausible=plausible.mean(),
            stable_clipped_to_boundary=np.mean((score == 0) | (score == 1)) if len(score) else np.nan,
            stable_mae=np.mean(abs(score - measured_hits[n, stable])) if len(score) else np.nan,
        ))
    return rows, dict(
        predicted=np.asarray(predicted_maps), measured=np.asarray(measured_maps), poses=poses,
        dab_raw=dab["raw"], dab_stable=dab["stable_mask"], dab_plausible=dab["plausible_mask"],
        cell_first_hits=measured_hits, discount=disc,
    )


def plot(path, x, y, free, starts, goals, labels, results):
    fig, axes = plt.subplots(len(results), 6, figsize=(16, 2.9 * len(results)), squeeze=False,
                             layout="constrained")
    values = [np.concatenate((r["predicted"], r["measured"])) * (1 - r["discount"]) for r in results]
    limit = max(np.max(np.abs(np.asarray(values))), 1e-6)
    norm = SymLogNorm(linthresh=0.001, vmin=-limit, vmax=limit)
    for row, (label, result) in enumerate(zip(labels, results)):
        for i in range(len(goals)):
            for j, kind in enumerate(("predicted", "measured")):
                ax = axes[row, 2 * i + j]
                maps = result[kind].reshape(len(goals), starts.shape[1], *x.shape)
                mass = maps[i].mean(axis=0) * (1 - result["discount"])
                image = ax.pcolormesh(x, y, np.where(free, mass, np.nan), shading="nearest",
                                      cmap="RdBu_r", norm=norm)
                ax.set_facecolor("#949494")
                ax.scatter(starts[i, :, 0], starts[i, :, 1], s=14, c="#34d399", edgecolor="black",
                           linewidth=0.3, zorder=3)
                ax.scatter(*goals[i], c="#fbbf24", marker="*", s=64, edgecolor="black",
                           linewidth=0.4, zorder=3)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"Pair {i + 1} / {'FB' if j == 0 else 'MuJoCo'}")
                if i == j == 0:
                    ax.set_ylabel(fill(label.replace("_", " "), width=19), rotation=0, ha="right", va="center")
    fig.colorbar(image, ax=axes, shrink=0.65, label="Discounted cell mass × (1 − γ)")
    fig.suptitle("AntMaze successor occupancy for matched policies and start poses")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_first_hits(path, x, y, cells, labels, results):
    fig, axes = plt.subplots(len(results), 3, figsize=(10, 2.4 * len(results)),
                             squeeze=False, layout="constrained")
    headings = ("FB pose proxy", "MuJoCo cell first entry", "FB plausible fraction")
    for row, (label, result) in enumerate(zip(labels, results)):
        stable = result["dab_stable"]
        counts = stable.sum(axis=0)
        scores = np.where(stable, np.clip(result["dab_raw"], 0, 1), 0).sum(axis=0)
        proxy = np.divide(scores, counts, out=np.full(len(cells), np.nan), where=counts > 0)
        maps = (proxy, result["cell_first_hits"].mean(axis=0), result["dab_plausible"].mean(axis=0))
        for col, values in enumerate(maps):
            ax = axes[row, col]
            grid = np.full(x.size, np.nan)
            grid[cells] = values
            image = ax.pcolormesh(x, y, grid.reshape(x.shape), shading="nearest",
                                  cmap="viridis", vmin=0, vmax=1)
            ax.set_facecolor("#949494")
            ax.set(aspect="equal", xticks=[], yticks=[])
            if row == 0:
                ax.set_title(headings[col])
            if col == 0:
                ax.set_ylabel(fill(label.replace("_", " "), width=19), rotation=0, ha="right", va="center")
    fig.colorbar(image, ax=axes, shrink=0.75)
    fig.suptitle("AntMaze first entry before the goal under matched policies")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--seed", type=int, default=34)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observations = load_dataset(str(args.dataset_path))["observations"]
    env = ogbench.make_env_and_datasets("antmaze-medium-navigate-v0", env_only=True, render_mode=None)
    env.reset(seed=args.seed)
    maze = env.unwrapped
    grid = maze_geometry(maze, 24, pointmaze=False)
    x, y, free, _, _, bounds = grid
    rng = np.random.default_rng(args.seed)
    # Fixed short clear, wall-detour, and longer pairs from the successor atlas.
    anchors = [594300, 310219, 890274]
    goals = np.array([508063, 129833, 147472])
    start_ids = []
    for anchor in anchors:
        near = np.flatnonzero(np.linalg.norm(observations[:, :2] - observations[anchor, :2], axis=-1) < 0.35)
        start_ids.append(np.r_[anchor, rng.choice(near[near != anchor], 3, replace=False)])
    start_ids = np.asarray(start_ids)
    reference_ids = rng.choice(len(observations), 32768, replace=False)
    cells = grid_cells(observations[reference_ids, :2], bounds, x.shape)
    candidate_cells, indices = np.unique(cells, return_index=True)
    valid = np.isin(candidate_cells, np.flatnonzero(free))
    candidate_cells, candidate_ids = candidate_cells[valid], reference_ids[indices[valid]]
    labels, all_rows, results = [], [], []
    for path in args.checkpoint:
        now = time.perf_counter()
        learner = OGBenchMazeFB.from_checkpoint(path, device="cpu")
        step = int(path.stem.rsplit("_", 1)[1])
        run = path.parent.name.removeprefix("antmaze_")
        label = f"{run} / {step // 1000}k"
        def normalize(states):
            return normalize_ant_observations(states, learner.environment_config)
        rows, result = summarize(label, learner, normalize, observations, start_ids, goals, reference_ids,
                                 candidate_ids, candidate_cells, maze, grid, args)
        labels.append(label)
        all_rows.extend(rows)
        results.append(result)
        with (args.output_dir / "rollout_calibration.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        np.savez_compressed(args.output_dir / f"{path.parent.name}_{path.stem}.npz",
                            x=x, y=y, free=free, start_ids=start_ids, goal_ids=goals,
                            starts=observations[start_ids, :2], goals=observations[goals, :2],
                            candidate_cells=candidate_cells, **result)
        print(f"{label} finished in {time.perf_counter() - now:.1f}s", flush=True)
    plot(args.output_dir / "successor_calibration.png", x, y, free, observations[start_ids, :2],
         observations[goals, :2], labels, results)
    plot_first_hits(args.output_dir / "first_hit_calibration.png", x, y, candidate_cells, labels, results)
    env.close()


if __name__ == "__main__":
    main()
