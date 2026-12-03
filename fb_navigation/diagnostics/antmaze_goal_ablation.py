"""Small CPU comparison of full-state and projected AntMaze FB goal features."""

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import ogbench
from ogbench.utils import load_dataset

from dab_first_hitting import compute_density_terms, evaluate_first_hitting
from fb_navigation.agents.forward_backward_jax import BackwardNet
from fb_navigation.diagnostics.antmaze_successor_audit import forward_policy, grid_cells, simulate
from fb_navigation.ogbench import OGBenchMazeFB, maze_geometry, normalize_ant_observations, save_checkpoint

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


DATASET = "antmaze-medium-navigate-v0"
MODES = ("full_cauchy", "xy_cauchy", "xy_sphere", "xy_mixed")


class XYBackwardNet(BackwardNet):
    def apply(self, params, observations):
        return super().apply(params, observations[..., :2])


class GoalAblationFB(OGBenchMazeFB):
    def __init__(self, *, mode, **config):
        self.mixed_tasks = mode == "xy_mixed"
        self.fixed_norm_tasks = mode in ("xy_sphere", "xy_mixed")
        super().__init__(**config)
        self.config["mode"] = mode
        if mode != "full_cauchy":
            _, _, backward_key = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
            dimensions = (
                2, self.embed_dim,
                self.config.get("backward_hidden_dim", self.config["hidden_dim"]),
                self.config.get("backward_num_layers", self.config["num_layers"]),
            )
            self.backward_network = XYBackwardNet(*dimensions, backward_key, activation=self._hidden_activation)
            self.backward_target_network = XYBackwardNet(*dimensions, backward_key, activation=self._hidden_activation)
            params = dict(self.state["params"], b=self.backward_network.params)
            zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
            step = self.state["optim"][0]
            self.state.update(params=params, target=params, optim=(step, zeros, zeros))

    def _training_tasks(self, params, key, goal_obs=None):
        if not self.fixed_norm_tasks:
            return super()._training_tasks(params, key, goal_obs)
        direction_key, mix_key = jax.random.split(key)
        tasks = jax.random.normal(direction_key, (self.batch_size, self.embed_dim))
        if self.mixed_tasks:
            replay = super()._training_tasks(params, key, goal_obs)
            use_replay = jax.random.bernoulli(mix_key, 0.5, (self.batch_size, 1))
            tasks = jnp.where(use_replay, replay, tasks)
        return tasks * jnp.sqrt(self.embed_dim) / jnp.maximum(
            jnp.linalg.norm(tasks, axis=-1, keepdims=True), 1e-8,
        )


def train(learner, replay, updates, label, output_dir):
    size = len(replay["obs"])
    start = time.perf_counter()
    for start_step in range(0, updates, 20):
        count = min(20, updates - start_step)
        learner.state, loss = learner._train_many(learner.state, replay, size, count)
        learner.soft_update_target_networks()
        losses = np.asarray(loss)
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"{label} reached non-finite loss at update {start_step + 1}")
        if (start_step + count) % 5000 == 0 or start_step + count == updates:
            print(f"{label} {start_step + count}/{updates}: final block loss {losses.mean():.3g}, "
                  f"{time.perf_counter() - start:.1f}s", flush=True)
        if output_dir is not None and ((start_step + count) % 50_000 == 0 or start_step + count == updates):
            save_checkpoint(learner, output_dir / f"{label}_{start_step + count:07d}.pkl")
    return time.perf_counter() - start


def evaluation_samples(observations, split, rng):
    # Pick new held-out poses near the three routes used in the checkpoint audit.
    start_locations = observations[[594300, 310219, 890274], :2]
    goal_locations = observations[[508063, 129833, 147472], :2]
    xy = observations[split:, :2]
    starts = []
    anchors = []
    for start, goal in zip(start_locations, goal_locations):
        near = np.argsort(np.linalg.norm(xy - start, axis=-1))[:100]
        starts.append(split + rng.choice(near, 6, replace=False))
        anchors.append(split + np.argmin(np.linalg.norm(xy - goal, axis=-1)))
    return np.asarray(starts), np.asarray(anchors)


def normalized_tasks(tasks, embed_dim):
    return tasks * np.sqrt(embed_dim) / np.maximum(np.linalg.norm(tasks, axis=-1, keepdims=True), 1e-8)


def evaluate(learner, mode, maze, grid, normalize, observations, train_reference, eval_reference,
             start_ids, goal_ids, cohorts, args):
    x, y, free, _, _, bounds = grid
    starts = observations[start_ids]
    goals = observations[goal_ids, :2]
    reference = train_reference if args.route_cohorts else eval_reference
    reference_xy = reference[:, :2]
    reference_cells = grid_cells(reference_xy, bounds, x.shape)
    reference_b = np.asarray(learner.embed_B(normalize(reference)))
    covariance = reference_b.T.astype(float) @ reference_b / len(reference_b)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    effective_rank = eigenvalues.sum() ** 2 / max(np.sum(eigenvalues**2), 1e-12)
    train_b = np.asarray(learner.embed_B(normalize(train_reference)))
    point = np.asarray(learner.embed_B(normalize(observations[goal_ids])))
    training_goal_regions = np.linalg.norm(train_reference[None, :, :2] - goals[:, None], axis=-1) <= maze._goal_tol
    region = np.stack([train_b[mask].mean(axis=0) for mask in training_goal_regions])
    same_goal_pose_cosines = [np.mean(normalized_tasks(train_b[mask], 1) @ normalized_tasks(anchor, 1))
                              for mask, anchor in zip(training_goal_regions, point)]
    initial = normalize(starts.reshape(-1, starts.shape[-1]))
    weights = learner.discount_factor ** np.arange(args.horizon + 1)
    rows = []
    trajectories = dict(x=x, y=y, free=free)
    if args.route_cohorts:
        cells = grid_cells(eval_reference[:, :2], bounds, x.shape)
        candidate_cells, candidate_ids = np.unique(cells, return_index=True)
        usable = np.isin(candidate_cells, np.flatnonzero(free))
        candidate_cells = candidate_cells[usable]
        candidates = normalize(eval_reference[candidate_ids[usable]])
        candidate_b = learner.embed_B(candidates)
        goal_obs = np.repeat(normalize(observations[goal_ids]), starts.shape[1], axis=0)
        trajectories["candidate_cells"] = candidate_cells
    for encoding, tasks in (("point", point), ("region", region)):
        # Use a common task norm so the difference tests task direction.
        tasks = normalized_tasks(tasks, learner.embed_dim).astype(np.float32)
        repeated = np.repeat(tasks, starts.shape[1], axis=0)
        forward = np.asarray(forward_policy(learner, args.seed)(initial, repeated))
        density = forward @ reference_b.T
        poses, saturated = simulate(maze, learner, normalize, starts, goals, tasks, args)
        trajectories[encoding] = poses
        measured_cells = grid_cells(poses, bounds, x.shape)
        predicted_maps, measured_maps, first_entries = [], [], []
        for row, (i, j) in enumerate(np.ndindex(start_ids.shape)):
            predicted = np.bincount(reference_cells, density[row], minlength=x.size + 1) / len(reference_b)
            measured = np.bincount(measured_cells[i, j], weights, minlength=x.size + 1)
            positive = np.maximum(predicted, 0)
            positive /= max(positive.sum(), 1e-12)
            distance = np.linalg.norm(poses[i, j] - goals[i], axis=-1)
            in_goal = distance <= maze._goal_tol
            hit_steps = np.flatnonzero(in_goal)
            if args.route_cohorts:
                predicted_maps.append(predicted[:-1].reshape(x.shape))
                measured_maps.append(measured[:-1].reshape(x.shape))
                entry = np.full(x.size + 1, args.horizon + 1)
                np.minimum.at(entry, measured_cells[i, j], np.arange(args.horizon + 1))
                times = entry[candidate_cells]
                before_goal = times < (hit_steps[0] if hit_steps.size else args.horizon + 1)
                first_entries.append(np.where(before_goal, learner.discount_factor ** times, 0))
            reference_goal = np.linalg.norm(reference_xy - goals[i], axis=-1) <= maze._goal_tol
            rows.append(dict(
                mode=mode, encoding=encoding, route=i, pose=j, start_id=int(start_ids[i, j]),
                goal_id=int(goal_ids[i]), cohort=cohorts[i, j], hit=int(in_goal.any()),
                first_hit_step=int(hit_steps[0]) if hit_steps.size else -1, start_distance=float(distance[0]),
                closest_distance=float(distance.min()), predicted_mass=float(predicted.sum()),
                negative_density_fraction=float((density[row] < 0).mean()),
                occupancy_shape_tv=float(0.5 * np.abs(positive - measured / weights.sum()).sum()),
                signed_occupancy_l1=float((1 - learner.discount_factor) * np.abs(predicted - measured).sum()),
                predicted_goal_mass=float(density[row, reference_goal].sum() / len(reference_b)),
                measured_goal_mass=float(weights[in_goal].sum()), saturated_fraction=float(saturated[i, j]),
            ))
        if args.route_cohorts:
            terms = compute_density_terms(
                learner, candidates, candidate_b, initial, goal_obs, repeated, "actor",
                learner.temperature, 8,
            )
            hits = evaluate_first_hitting(terms, min_self_density=1e-5, min_gap=1e-3, tolerance=0.05)
            for name, values in (
                ("predicted", predicted_maps), ("measured", measured_maps), ("first_entries", first_entries),
                ("dab_raw", hits["raw"]), ("dab_stable", hits["stable_mask"]),
                ("dab_plausible", hits["plausible_mask"]),
            ):
                trajectories[f"{encoding}_{name}"] = np.asarray(values)
    return rows, trajectories, dict(effective_rank=float(effective_rank),
                                    same_goal_pose_cosines=list(map(float, same_goal_pose_cosines)))


def write_comparison(run_dirs, output_dir):
    groups = []
    update_counts = set()
    encodings = ("point", "region")
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        update_counts.add(summary["updates"])
        with (run_dir / "matched_rollouts.csv").open(newline="") as stream:
            trials = list(csv.DictReader(stream))
        for mode, model in summary["models"].items():
            for encoding in encodings:
                rows = [row for row in trials if row["mode"] == mode and row["encoding"] == encoding]
                groups.append(dict(
                    seed=summary["seed"], mode=mode, encoding=encoding, starts=len(rows),
                    hits=sum(int(row["hit"]) for row in rows), effective_rank=model["effective_rank"],
                    **{
                        name: np.mean([float(row[name]) for row in rows])
                        for name in ("closest_distance", "occupancy_shape_tv", "predicted_mass",
                                     "negative_density_fraction")
                    },
                ))
    with (output_dir / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=groups[0].keys())
        writer.writeheader()
        writer.writerows(groups)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    if len(update_counts) == 1:
        fig.suptitle(f"AntMaze FB CPU pilot · {next(iter(update_counts)):,} updates per model")
    else:
        fig.suptitle("AntMaze FB CPU pilot")
    seeds = sorted({row["seed"] for row in groups})
    labels = dict(zip(MODES, ("Full state\nCauchy", "XY only\nCauchy", "XY only\nSphere", "XY only\nMixed")))
    selected_modes = [mode for mode in MODES if any(row["mode"] == mode for row in groups)]
    colors = {"point": "#254c77", "region": "#b35331"}
    markers = ("o", "D", "s", "^")
    legend_items = set()
    metrics = (("occupancy_shape_tv", "Occupancy shape error (TV)"),
               ("closest_distance", "Closest distance to goal"),
               ("hits", "Goal hits"))
    for ax, (metric, ylabel) in zip(axes, metrics):
        ax.set(ylabel=ylabel, xticks=np.arange(len(selected_modes)),
               xticklabels=[labels[mode] for mode in selected_modes])
        ax.grid(axis="y", color="0.89", zorder=0)
        for row in groups:
            encoding = row["encoding"]
            seed = seeds.index(row["seed"])
            x = selected_modes.index(row["mode"]) + (encodings.index(encoding) - 0.5) * 0.28
            x += (seed - (len(seeds) - 1) / 2) * 0.13
            label = f"{encoding.capitalize()} goal · seed {row['seed']}"
            ax.scatter(x, row[metric], color=colors[encoding], marker=markers[seed % len(markers)],
                       s=54, zorder=2, label=label if label not in legend_items else None)
            legend_items.add(label)
    axes[0].legend(loc="lower left", fontsize=8)
    axes[0].set_ylim(max(0, min(row["occupancy_shape_tv"] for row in groups) - 0.18), 1.03)
    axes[2].set_ylim(bottom=-0.18)
    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.savefig(output_dir / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=15000)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--route-cohorts", type=int, metavar="STARTS_PER_GOAL_AND_COHORT",
                        help="Use distance-matched clear and detour cohorts with a fixed evaluation seed")
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.updates < 1 or args.horizon < 1 or (args.route_cohorts is not None and args.route_cohorts < 1):
        parser.error("updates and horizon must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_dataset(str(args.dataset_path))
    observations = data["observations"]
    actions = data["actions"]
    split = int(0.8 * len(observations))
    rng = np.random.default_rng(args.seed)
    train_ids = rng.choice(split, 160000, replace=False)
    eval_ids = rng.choice(np.arange(split, len(observations)), 16384, replace=False)
    env = ogbench.make_env_and_datasets(DATASET, env_only=True, render_mode=None)
    try:
        env.reset(seed=args.seed)
        maze = env.unwrapped
        if args.route_cohorts:
            from fb_navigation.diagnostics.antmaze_route_cohorts import sample_route_cohorts

            starts, goals, cohorts = sample_route_cohorts(observations, split, maze, per_cohort=args.route_cohorts)
        else:
            starts, goals = evaluation_samples(observations, split, rng)
            cohorts = np.full(starts.shape, "pilot")
        grid = maze_geometry(maze, 24, pointmaze=False)
        _, _, _, origin, scale, _ = grid
        proprioception = observations[train_ids, 2:]
        metadata = dict(
            observation_origin=origin, observation_scale=scale,
            proprioception_mean=proprioception.mean(axis=0, dtype=np.float64),
            proprioception_scale=np.maximum(proprioception.std(axis=0, dtype=np.float64), 1e-3),
        )

        def normalize(states):
            return normalize_ant_observations(states, metadata)

        replay = jax.device_put(dict(
            obs=normalize(observations[train_ids]),
            obs_next=normalize(data["next_observations"][train_ids]),
            action=actions[train_ids],
        ), jax.devices("cpu")[0])
        train_reference = observations[train_ids[:32768]]
        eval_reference = observations[eval_ids]
        summary = dict(seed=args.seed, updates=args.updates, horizon=args.horizon, train_rows=len(train_ids),
                       heldout_starts=starts.tolist(), heldout_goals=goals.tolist(), models={})
        all_rows = []
        for mode in args.modes:
            learner = GoalAblationFB(
                mode=mode, obs_dim=observations.shape[-1], n_actions=None, embed_dim=32, hidden_dim=64,
                num_layers=1, batch_size=128, buffer_size=1, action_space="continuous",
                action_dim=actions.shape[-1], action_limit=float(env.action_space.high[0]),
                device="cpu", buffer_device="cpu", seed=args.seed, max_grad_norm=10.0,
                learning_rate=3e-4, continuous_policy="actor", actor_hidden_dim=64,
                actor_bc_coef=1.0, z_sampling="replay" if mode in ("xy_sphere", "xy_mixed") else "cauchy",
            )
            learner.environment_config = dict(metadata, dataset=DATASET, action_proposals="actor")
            elapsed = train(learner, replay, args.updates, mode, args.output_dir if args.save_checkpoints else None)
            rows, trajectories, metrics = evaluate(
                learner, mode, maze, grid, normalize, observations, train_reference, eval_reference,
                starts, goals, cohorts, args,
            )
            summary["models"][mode] = dict(training_seconds=elapsed, **metrics)
            all_rows.extend(rows)
            with (args.output_dir / "matched_rollouts.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys())
                writer.writeheader()
                writer.writerows(all_rows)
            np.savez_compressed(args.output_dir / f"{mode}_paths.npz", **trajectories,
                                starts=observations[starts, :2], goals=observations[goals, :2], cohorts=cohorts)
            (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        env.close()
    write_comparison([args.output_dir], args.output_dir)


if __name__ == "__main__":
    main()
