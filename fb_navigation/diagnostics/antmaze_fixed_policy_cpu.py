"""Fit and compare successor models on trajectories from one frozen AntMaze policy."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import ogbench
from ogbench.utils import load_dataset

from fb_navigation.agents.forward_backward_jax import FBLearner, _adam
from fb_navigation.diagnostics.antmaze_successor_audit import grid_cells, simulate
from run_ogbench_fb_pipeline import OGBenchMazeFB, maze_geometry, normalize_ant_observations

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class CellFeatures:
    """A fixed backward map orthonormal over the supported replay cells."""

    def __init__(self, bounds, shape, frequency):
        self.lower, self.upper = map(jnp.asarray, bounds)
        self.cells_xy = jnp.array(shape[::-1])
        self.outside = int(np.prod(shape))
        self.inverse_scale = jnp.asarray(1 / np.sqrt(np.where(frequency > 0, frequency, 1)))

    def apply(self, params, observations):
        del params
        grid = jnp.floor((observations[:, :2] - self.lower) / (self.upper - self.lower) * self.cells_xy)
        valid = ((grid >= 0) & (grid < self.cells_xy)).all(axis=-1)
        col, row = grid.astype(jnp.int32).T
        cells = jnp.where(valid, row * self.cells_xy[0] + col, self.outside)
        return jax.nn.one_hot(cells, self.outside + 1) * self.inverse_scale


def discounted_targets(cells, count, gamma):
    mass = np.zeros((*cells.shape, count), dtype=np.float32)
    for step in range(cells.shape[1] - 1, -1, -1):
        if step + 1 < cells.shape[1]:
            mass[:, step] = gamma * mass[:, step + 1]
        mass[np.arange(len(cells)), step, cells[:, step]] += 1
    return mass


def train(model, mode, observations, next_observations, mc_observations, targets, updates, target_polyak):
    state = model.state
    storage = dict(obs=jnp.asarray(observations), obs_next=jnp.asarray(next_observations),
                   action=jnp.zeros(len(observations), dtype=jnp.int32),
                   next_actions=jnp.ones((len(observations), 1), dtype=bool))
    mc_obs, mc_targets = jnp.asarray(mc_observations), jnp.asarray(targets)
    rate = model.learning_rate

    def values(params, obs):
        return model.forward_network.apply(params, obs, jnp.zeros((len(obs), model.embed_dim)))[:, :, 0]

    if mode == "sampled FB":
        def update(state):
            state, _ = model._train_many_impl(state, storage, len(observations), 1)
            return state
    else:
        def update(state):
            key, draw = jax.random.split(state["key"])
            size = len(mc_obs) if mode == "rollout regression" else len(observations)
            sample = jax.random.randint(draw, (model.batch_size,), 0, size)
            if mode == "rollout regression":
                obs, target = mc_obs[sample], mc_targets[sample]
            else:
                obs = storage["obs"][sample]
                target = model.backward_network.apply(None, obs) + model.discount_factor * values(
                    state["target"]["f"], storage["obs_next"][sample],
                )

            def loss(params):
                return 0.5 * jnp.mean(jnp.sum((values(params, obs) - target) ** 2, axis=-1))

            gradients = jax.grad(loss)(state["params"]["f"])
            count, m, v = state["optim"]
            params, (count, f_m, f_v) = _adam(state["params"]["f"], gradients, (count, m["f"], v["f"]), rate)
            return dict(state, params=dict(state["params"], f=params), key=key,
                        optim=(count, dict(m, f=f_m), dict(v, f=f_v)))

    @jax.jit
    def block(state):
        state = jax.lax.fori_loop(0, 20, lambda index, state: update(state), state)
        target = jax.tree.map(
            lambda old, new: target_polyak * old + (1 - target_polyak) * new,
            state["target"], state["params"],
        )
        return dict(state, target=target)

    for _ in range(updates // 20):
        state = block(state)
    return state["params"]["f"], jax.jit(values)


def plot_results(path, free, starts, actual, predictions):
    names = list(predictions)
    fig, axes = plt.subplots(len(starts), len(names) + 1, figsize=(2.7 * (len(names) + 1), 2.8 * len(starts)),
                             layout="constrained", squeeze=False)
    for i, indices in enumerate(starts):
        for j, (name, occupancy) in enumerate({"MuJoCo": actual, **predictions}.items()):
            ax = axes[i, j]
            data = occupancy[indices].mean(axis=0)
            image = ax.imshow(np.where(free, data[:-1].reshape(free.shape), np.nan),
                              origin="lower", vmin=-0.25, vmax=0.25, cmap="RdBu_r")
            ax.set_facecolor("#9a9a9a")
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(f"Start area {i + 1}")
            if i == 0:
                ax.set_title(name, fontsize=9)
    fig.colorbar(image, ax=axes, label="Normalized discounted occupancy")
    fig.suptitle("AntMaze held-out starts under one frozen actor")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-hard-targets", action="store_true")
    args = parser.parse_args()
    if args.updates < 20 or args.updates % 20:
        parser.error("--updates must be a positive multiple of 20")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    actor = OGBenchMazeFB.from_checkpoint(args.checkpoint, device="cpu")
    observations = load_dataset(str(args.dataset_path))["observations"]
    train_ids = []
    held_out = []
    for anchor in (594300, 310219, 890274):
        offsets = observations[:, :2] - observations[anchor, :2]
        near = np.flatnonzero((offsets ** 2).sum(axis=1) <= 1.5 ** 2)
        near = np.setdiff1d(near, [*train_ids, *held_out])
        chosen = rng.choice(near, 48, replace=False)
        train_ids.extend(chosen[:36])
        held_out.extend(chosen[36:])
    train_ids = np.unique(train_ids)
    reference_ids = rng.choice(np.setdiff1d(np.arange(len(observations)), np.r_[train_ids, held_out]),
                               30720, replace=False)
    train_ids = np.r_[train_ids, reference_ids[:48]]
    env = ogbench.make_env_and_datasets("antmaze-medium-navigate-v0", env_only=True, render_mode=None)
    env.reset(seed=args.seed)
    _, _, free, origin, scale, bounds = maze_geometry(env.unwrapped, 11, pointmaze=False)
    goal_state = observations[[129833]]
    goal = goal_state[:, :2]

    def normalize(states):
        return normalize_ant_observations(states, actor.environment_config)

    task = actor.embed_B(normalize(goal_state))
    rollout_args = SimpleNamespace(seed=args.seed, horizon=500)
    raw, _ = simulate(env.unwrapped, actor, normalize, observations[np.r_[train_ids, held_out]][None],
                      goal, task, rollout_args, full_state=True)
    env.close()
    raw = raw[0]
    cells = grid_cells(raw[:, :, :2], bounds, free.shape)
    gamma = actor.discount_factor
    count = free.size + 1
    train_count = len(train_ids)
    frequency = np.bincount(cells[:train_count, :-1].ravel(), minlength=count)
    frequency = frequency / frequency.sum()
    print(f"Collected {train_count} training and {len(held_out)} held-out trajectories on {jax.default_backend()}.",
          flush=True)
    true_mass = discounted_targets(cells[train_count:], count, gamma)[:, 0] * (1 - gamma)
    states = normalize(raw.reshape(-1, raw.shape[-1])).reshape(raw.shape)
    model = FBLearner(obs_dim=states.shape[-1], n_actions=1, embed_dim=count, device="cpu",
                      learning_rate=0.001, discount_factor=gamma, seed=args.seed, temperature=1.0,
                      reg_coef=0, zero_z_p=1, hidden_dim=64, num_layers=1, batch_size=96, buffer_size=1)
    model.backward_network = CellFeatures((np.asarray(bounds) - origin) / scale, free.shape, frequency)
    train_obs = states[:train_count, :-1].reshape(-1, states.shape[-1])
    train_next = states[:train_count, 1:].reshape(train_obs.shape)
    held_states = states[train_count:, 0]
    train_mass = discounted_targets(cells[:train_count], count, gamma)[:, :101].reshape(-1, count)
    whitening = np.sqrt(np.where(frequency > 0, frequency, 1))
    train_targets = train_mass / whitening
    train_starts = states[:train_count, :101].reshape(-1, states.shape[-1])
    predictions = {}
    variants = [("sampled FB", 0.95), ("feature TD", 0.95), ("rollout regression", 0.95)]
    if args.compare_hard_targets:
        variants.extend([("sampled FB", 0.0), ("feature TD", 0.0)])
    for mode, target_polyak in variants:
        params, apply = train(model, mode, train_obs, train_next, train_starts, train_targets,
                              args.updates, target_polyak)
        label = mode if target_polyak > 0 else f"{mode} (hard target)"
        predictions[label] = np.asarray(apply(params, held_states)) * np.sqrt(frequency) * (1 - gamma)
        print(f"Trained {label} for {args.updates} updates.", flush=True)
    act = actor.act(held_states, task[0], target_network=True)
    embedding = np.asarray(actor.embed_F(held_states, jnp.broadcast_to(task, (len(held_states), actor.embed_dim)), act))
    reference = observations[reference_ids]
    backwards = np.asarray(actor.embed_B(normalize(reference)))
    ref_cells = grid_cells(reference[:, :2], bounds, free.shape)
    original = embedding @ backwards.T
    predictions = {"BC actor checkpoint": np.stack([
        np.bincount(ref_cells, row, minlength=count) / len(reference) * (1 - gamma) for row in original
    ]), **predictions}
    groups = np.arange(len(held_out)).reshape(3, -1)
    with (args.output_dir / "fixed_policy_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "start_group", "replay_id", "predicted_total", "measured_total",
                         "negative_mass", "unsupported_measured_mass", "occupancy_l1", "positive_shape_tv"))
        for mode, predicted in predictions.items():
            positive = np.maximum(predicted, 0)
            normal = positive / np.maximum(positive.sum(axis=1, keepdims=True), 1e-10)
            empirical = true_mass / true_mass.sum(axis=1, keepdims=True)
            l1 = np.abs(predicted - true_mass).sum(axis=1)
            tv = 0.5 * np.abs(normal - empirical).sum(axis=1)
            for idx, replay_id in enumerate(held_out):
                writer.writerow((mode, idx // 12 + 1, replay_id, predicted[idx].sum(), true_mass[idx].sum(),
                                 -np.minimum(predicted[idx], 0).sum(), true_mass[idx, frequency == 0].sum(),
                                 l1[idx], tv[idx]))
            print(f"{mode}: mean mass {predicted.sum(axis=1).mean():.3f}, mean TV {tv.mean():.3f}", flush=True)
    np.savez_compressed(args.output_dir / "fixed_policy_occupancy.npz", measured=true_mass,
                        models=list(predictions), predicted=list(predictions.values()), held_out=held_out,
                        free=free, frequency=frequency, goal=goal, updates=args.updates, seed=args.seed)
    plot_results(args.output_dir / "fixed_policy_occupancy.png", free, groups, true_mass, predictions)


if __name__ == "__main__":
    main()
