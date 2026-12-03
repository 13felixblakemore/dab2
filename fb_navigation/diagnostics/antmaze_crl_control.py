"""Small CPU contrastive RL control for the OGBench AntMaze FB audit.

Uses the OGBench CRL DDPG+BC objective and hindsight goal sampler from
https://github.com/seohongpark/ogbench/blob/master/impls/agents/crl.py.
This CPU pilot uses smaller networks and batches, standardized observations,
and layer normalization without trainable affine parameters.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

DATASET = "antmaze-medium-navigate-v0"
COMPARISON = Path("results/dab/antmaze/comparison_actor_sampled")


def mlp_params(random, dimensions):
    return tuple(
        (
            (random.normal(size=(width_in, width_out)) / np.sqrt(width_in)).astype(np.float32),
            np.zeros(width_out, dtype=np.float32),
        )
        for width_in, width_out in zip(dimensions, dimensions[1:])
    )


def mlp(layers, x, layer_norm=False):
    for weight, bias in layers[:-1]:
        x = jax.nn.gelu(x @ weight + bias)
        if layer_norm:
            centered = x - x.mean(axis=-1, keepdims=True)
            variance = (centered ** 2).mean(axis=-1, keepdims=True)
            x = centered * jax.lax.rsqrt(variance + 1e-5)
    weight, bias = layers[-1]
    return x @ weight + bias


def initialize(random, obs_dim, action_dim, width, embed_dim):
    def critics(dimension):
        return jax.tree.map(
            lambda first, second: np.stack([first, second]),
            mlp_params(random, [dimension, width, width, embed_dim]),
            mlp_params(random, [dimension, width, width, embed_dim]),
        )

    return (
        mlp_params(random, [2 * obs_dim, width, width, action_dim]),
        critics(obs_dim + action_dim),
        critics(obs_dim),
    )


def build_update(learning_rate, alpha, embed_dim):
    evaluate_ensemble = jax.vmap(lambda layers, obs: mlp(layers, obs, layer_norm=True), in_axes=(0, None))
    sqrt_dim = np.sqrt(embed_dim)

    def losses(params, batch):
        actor, state_action_encoder, goal_encoder = params
        obs, actions, value_goals, actor_goals = batch
        features = evaluate_ensemble(state_action_encoder, jnp.concatenate((obs, actions), axis=-1))
        goals = evaluate_ensemble(goal_encoder, value_goals)
        logits = jnp.einsum("eid,ejd->eij", features, goals) / sqrt_dim
        labels = jnp.eye(len(obs))
        critic_loss = (jax.nn.softplus(logits) - logits * labels).mean()

        mean = mlp(actor, jnp.concatenate((obs, actor_goals), axis=-1))
        actor_actions = jnp.clip(mean, -1, 1)
        fixed_encoder = jax.lax.stop_gradient(state_action_encoder)
        actor_features = evaluate_ensemble(fixed_encoder, jnp.concatenate((obs, actor_actions), axis=-1))
        actor_goal_features = evaluate_ensemble(jax.lax.stop_gradient(goal_encoder), actor_goals)
        q = (actor_features * actor_goal_features).sum(axis=-1).min(axis=0) / sqrt_dim
        score_scale = jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
        bc = 0.5 * ((mean - actions) ** 2).sum(axis=-1).mean()
        actor_loss = -q.mean() / score_scale + alpha * bc
        positive = jnp.diagonal(logits, axis1=1, axis2=2).mean()
        return critic_loss + actor_loss, jnp.array([critic_loss, actor_loss, positive, bc])

    def step(carry, batch):
        params, first_moment, second_moment, count = carry
        (_, metrics), grads = jax.value_and_grad(losses, has_aux=True)(params, batch)
        first_moment = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first_moment, grads)
        second_moment = jax.tree.map(lambda m, g: 0.999 * m + 0.001 * g**2, second_moment, grads)
        count += 1
        corrected_rate = learning_rate * jnp.sqrt(1 - 0.999**count) / (1 - 0.9**count)
        params = jax.tree.map(
            lambda p, m, v: p - corrected_rate * m / (jnp.sqrt(v) + 1e-8),
            params,
            first_moment,
            second_moment,
        )
        return (params, first_moment, second_moment, count), metrics

    return jax.jit(lambda carry, batches: jax.lax.scan(step, carry, batches))


def train(args, raw, actions, terminal):
    rng = np.random.default_rng(args.seed)
    offset = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = raw.std(axis=0, dtype=np.float64).clip(1e-3).astype(np.float32)
    obs = (raw - offset) / scale
    valid = np.flatnonzero(~terminal)
    ends = np.flatnonzero(terminal)
    params = initialize(rng, raw.shape[1], actions.shape[1], args.width, args.embed_dim)
    moments = jax.tree.map(jnp.zeros_like, params)
    carry = (params, moments, moments, np.int32(0))
    update = build_update(args.learning_rate, args.alpha, args.embed_dim)
    begin = time.monotonic()
    logs = []
    for start in range(0, args.updates, args.chunk):
        size = (min(args.chunk, args.updates - start), args.batch_size)
        anchor = rng.choice(valid, size=size)
        end = ends[np.searchsorted(ends, anchor)]
        value_goal = np.minimum(anchor + rng.geometric(1 - args.discount, size), end)
        actor_goal = np.rint(anchor + 1 + rng.random(size) * (end - anchor - 1)).astype(np.int64)
        batches = (obs[anchor], actions[anchor], obs[value_goal], obs[actor_goal])
        carry, metrics = update(carry, batches)
        metrics = np.asarray(metrics).mean(axis=0)
        if not np.all(np.isfinite(metrics)):
            raise FloatingPointError(f"CRL loss went nonfinite at update {start + size[0]}")
        done = start + size[0]
        if done % 1000 == 0 or done == args.updates:
            elapsed = time.monotonic() - begin
            logs.append((done, elapsed, *[float(value) for value in metrics]))
            print(f"CRL {done:,}/{args.updates:,} updates in {elapsed:.1f}s, critic {metrics[0]:.4f}, BC {metrics[3]:.3f}", flush=True)
    write_csv(args.output / "training.csv", ["updates", "seconds", "critic_loss", "actor_loss", "positive_logit", "bc_half_squared_error"], logs)
    return carry[0][0], offset, scale


@jax.jit
def policy(actor, observations, goals, offset, scale):
    features = jnp.concatenate(((observations - offset) / scale, (goals - offset) / scale), axis=-1)
    return jnp.clip(mlp(actor, features), -1, 1)


def new_environment():
    import ogbench

    return ogbench.make_env_and_datasets(DATASET, env_only=True, render_mode=None)


def standard_trials(args):
    trials = []
    for task in range(1, 6):
        for index in range(args.episodes):
            env = new_environment()
            seed = args.seed + index
            np.random.seed(seed)
            env.action_space.seed(seed)
            obs, info = env.reset(seed=seed, options={"task_id": task})
            maze = env.unwrapped
            trials.append((env, obs, info["goal"], np.array(maze.cur_goal_xy), str(task), "standard", seed))
    return trials


def matched_trials(args):
    import mujoco

    trials = []
    actor_hit = []
    with np.load(args.matched) as archive:
        for state, goal_index, cohort, start_id, hit in zip(
            archive["trace"][:, 0], archive["goal_index"], archive["cohorts"], archive["start_ids"], archive["first_hit"]
        ):
            env = new_environment()
            np.random.seed(args.seed)
            env.action_space.seed(args.seed)
            env.reset(seed=args.seed)
            maze = env.unwrapped
            goal = archive["goals"][goal_index]
            anchor = archive["anchors"][goal_index]
            maze.set_goal(goal_xy=goal)
            mujoco.mj_resetData(maze.model, maze.data)
            maze.data.qpos[:] = state[:maze.model.nq]
            maze.data.qvel[:] = state[maze.model.nq:]
            mujoco.mj_forward(maze.model, maze.data)
            trials.append((env, state, anchor, goal, archive["goal_names"][goal_index], cohort, int(start_id)))
            actor_hit.append(hit > 0)
    return trials, np.array(actor_hit)


def roll_out(actor, offset, scale, trials, step_cap):
    observations = np.stack([trial[1] for trial in trials]).astype(np.float32)
    goals = np.stack([trial[2] for trial in trials]).astype(np.float32)
    goal_xy = np.stack([trial[3] for trial in trials])
    distances = np.linalg.norm(goal_xy - observations[:, :2], axis=1)
    nearest = distances.copy()
    xy_trace = np.full((len(trials), step_cap + 1, 2), np.nan, dtype=np.float32)
    xy_trace[:, 0] = observations[:, :2]
    active = np.ones(len(trials), dtype=bool)
    first_hit = np.full(len(trials), -1)
    finish = np.zeros(len(trials), dtype=int)
    for step in range(1, step_cap + 1):
        if not active.any():
            break
        actions = np.asarray(policy(actor, observations, goals, offset, scale))
        for index in np.flatnonzero(active):
            obs, _, terminated, truncated, info = trials[index][0].step(actions[index])
            observations[index] = obs
            xy_trace[index, step] = obs[:2]
            distances[index] = np.linalg.norm(goal_xy[index] - obs[:2])
            nearest[index] = min(nearest[index], distances[index])
            finish[index] = step
            if info["success"] > 0:
                first_hit[index] = step
                active[index] = False
            elif terminated or truncated:
                active[index] = False
    for trial in trials:
        trial[0].close()
    return first_hit, nearest, distances, finish, xy_trace


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fieldnames)
        writer.writerows(rows)


def report(args, standard, standard_data, matched, matched_data, fb):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for protocol, trials, data, comparison in (
        ("OGBench", standard, standard_data, [""] * len(standard)),
        ("FB-matched", matched, matched_data, fb),
    ):
        hits, closest, distance, steps, traces = data
        for trial, hit, near, end, count, fb_hit in zip(trials, hits, closest, distance, steps, comparison):
            rows.append((protocol, trial[4], trial[5], trial[6], *trial[3], hit > 0, hit, count, near, end, fb_hit))
        np.savez_compressed(args.output / f"{protocol.lower()}_traces.npz", xy=traces, first_hit=hits,
                            goals=np.stack([trial[3] for trial in trials]))
    write_csv(args.output / "rollouts.csv", ["protocol", "task_or_goal", "cohort", "seed_or_replay_id", "goal_x",
              "goal_y", "success", "first_hit", "num_steps", "closest_distance", "end_distance", "fb_actor_500k_success"], rows)

    summary = []
    for protocol in ("OGBench", "FB-matched"):
        selected = [row for row in rows if row[0] == protocol]
        groups = [("all", selected)]
        groups.extend((label, [row for row in selected if row[1] == label]) for label in sorted({row[1] for row in selected}))
        if protocol == "FB-matched":
            groups.extend((label, [row for row in selected if row[2] == label]) for label in sorted({row[2] for row in selected}))
        for name, group in groups:
            summary.append((protocol, name, len(group), sum(row[6] for row in group),
                            np.median([row[9] for row in group]), np.median([row[10] for row in group]),
                            sum(row[11] for row in group) if protocol == "FB-matched" else ""))
    write_csv(args.output / "summary.csv", ["protocol", "group", "trials", "hits", "median_closest_distance",
              "median_end_distance", "fb_actor_500k_hits"], summary)

    hits = standard_data[0] > 0
    match = matched_data[0] > 0
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    tasks = range(1, 6)
    axs[0].bar(tasks, hits.reshape(5, args.episodes).mean(axis=1), color="#3574a7")
    axs[0].set(title="Standard OGBench tasks", xlabel="Task ID", xticks=list(tasks))
    cohorts = ["near_clear", "far_clear", "wall_detour"]
    categories = np.array([trial[5] for trial in matched])
    crl = [match[categories == name].mean() for name in cohorts]
    actor = [fb[categories == name].mean() for name in cohorts]
    tick = np.arange(len(cohorts))
    axs[1].bar(tick - 0.18, crl, width=0.36, label="CPU CRL", color="#3574a7")
    axs[1].bar(tick + 0.18, actor, width=0.36, label="FB actor at 500k", color="#d98a49")
    axs[1].set(title="Matched FB starts and goals", xticks=tick, xticklabels=["Near clear", "Far clear", "Wall detour"])
    axs[1].legend()
    for ax in axs:
        ax.set(ylim=(0, 1), ylabel="Success fraction")
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(args.output / "success.png", dpi=180)
    plt.close(fig)
    print(f"Standard {hits.sum()}/{len(hits)}, matched CRL {match.sum()}/{len(match)}, matched FB {fb.sum()}/{len(fb)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Path to the compact OGBench training archive.")
    parser.add_argument("--output", type=Path, default=COMPARISON / "cpu_crl_control")
    parser.add_argument("--matched", type=Path, default=COMPARISON / "action_search_diagnostics/rollouts_500000_actor.npz")
    parser.add_argument("--updates", type=int, default=12_000)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actor-checkpoint", type=Path, help="Evaluate saved actor weights without training.")
    args = parser.parse_args()
    if args.dataset is None and args.actor_checkpoint is None:
        parser.error("--dataset is required for training")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    start = time.monotonic()
    if args.actor_checkpoint:
        with np.load(args.actor_checkpoint) as archive:
            actor = tuple((archive[f"weight_{index}"], archive[f"bias_{index}"]) for index in range(3))
            offset, scale = archive["offset"], archive["scale"]
    else:
        with np.load(args.dataset) as archive:
            observations = archive["observations"].astype(np.float32)
            actions = archive["actions"].astype(np.float32)
            terminal = archive["terminals"].astype(bool)
        actor, offset, scale = train(args, observations, actions, terminal)
        np.savez_compressed(args.output / "actor.npz", offset=offset, scale=scale,
                            **{f"weight_{index}": weight for index, (weight, _) in enumerate(actor)},
                            **{f"bias_{index}": bias for index, (_, bias) in enumerate(actor)})
    standard = standard_trials(args)
    print("Running standard OGBench evaluations", flush=True)
    standard_data = roll_out(actor, offset, scale, standard, 1000)
    matched, fb = matched_trials(args)
    print("Running matched FB evaluations", flush=True)
    matched_data = roll_out(actor, offset, scale, matched, 500)
    report(args, standard, standard_data, matched, matched_data, fb)
    print(f"Total time {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
