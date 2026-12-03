"""Project a TD-JEPA FB checkpoint's successor measure onto AntMaze cells."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

from choose_bottlenecks import find_local_maxima
from dab_first_hitting import evaluate_first_hitting
from fb_navigation.agents.td_jepa_fb_jax_networks import actor, backward_map, encode, forward_map, sphere
from fb_navigation.diagnostics.td_jepa_fb_reference import reference_cell_weights, weight_cell_embedding_sums
from fb_navigation.evaluation.td_jepa_fb_ogbench import ANTMAZE_DATASET, load_replay
from fb_navigation.ogbench import grid_cell_ids, maze_geometry, sample_ant_states, sample_pairs, sample_rows_per_cell
from fb_navigation.training.run_td_jepa_fb_jax import load_checkpoint


def sample_destination_rows(cells, per_cell, rng):
    selected = sample_rows_per_cell(cells, per_cell, rng)
    if not len(selected):
        raise ValueError("No replay next states occupy a free grid cell")
    return selected


def sample_uniform_cell_pairs(origin_cells, destination_counts, pair_count, rng):
    """Draw distinct cells uniformly, then draw one replay pose per selected cell."""
    rows = np.flatnonzero(origin_cells >= 0)
    rows = rows[destination_counts[origin_cells[rows]] > 0]
    rows = rows[np.argsort(origin_cells[rows], kind="stable")]
    cells, offsets, sizes = np.unique(origin_cells[rows], return_index=True, return_counts=True)
    if len(cells) < 2:
        raise ValueError("Uniform pair sampling requires at least two replay-supported cells")
    start_ids, goal_ids = sample_pairs(rng, len(cells), pair_count)
    starts = rows[offsets[start_ids] + rng.integers(sizes[start_ids])]
    goals = rows[offsets[goal_ids] + rng.integers(sizes[goal_ids])]
    return starts, goals


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def choose_samples(args, replay, x, y, free, origin_cells, destination_cells, dataset_hash):
    if args.sampling_archive is not None:
        metadata = json.loads(args.sampling_archive.with_name("summary.json").read_text(encoding="utf-8"))
        if dataset_hash is None or metadata.get("replay_file_sha256") != dataset_hash:
            raise ValueError("The sampling archive must come from the same raw replay file")
        with np.load(args.sampling_archive, allow_pickle=False) as saved:
            if not all(np.array_equal(saved[key], value) for key, value in (("X", x), ("Y", y), ("free", free))):
                raise ValueError("Sampling archive grid does not match the current run")
            candidates, starts, goals, dest_rows = (
                saved[key] for key in (
                    "candidate_indices", "start_indices", "goal_indices", "destination_sample_indices",
                )
            )
        return candidates, starts, goals, dest_rows

    rng = np.random.default_rng(args.seed)
    candidates, _, starts, goals = sample_ant_states(
        replay.observations, x, y, free, rng, args.poses_per_cell, args.pairs,
    )
    same = origin_cells[starts] == origin_cells[goals]
    if same.any():
        valid_rows = np.flatnonzero(origin_cells >= 0)
        if np.unique(origin_cells[valid_rows]).size < 2:
            raise ValueError("DAB requires two occupied start/goal cells")
        while same.any():
            goals[same] = rng.choice(valid_rows, size=int(same.sum()))
            same = origin_cells[starts] == origin_cells[goals]
    return candidates, starts, goals, sample_destination_rows(destination_cells, args.destination_sample_cap, rng)


def sum_destination_embeddings(params, observations, dest_rows, labels, cell_count, latent_dim):
    embed = jax.jit(backward_map)
    sums = np.zeros((cell_count, latent_dim), dtype=np.float64)
    for offset in range(0, len(dest_rows), 2048):
        rows = dest_rows[offset:offset + 2048]
        values = np.asarray(embed(params, observations[rows]))
        np.add.at(sums, labels[rows], values)
    return sums, np.bincount(labels[dest_rows], minlength=cell_count)


def make_forward_query(agent, action_samples):
    @jax.jit
    def query(params, obs_s, left_s, obs_u, obs_v, keys):
        goal_tasks = sphere(backward_map(params["backward_map"], obs_v))
        left_u = encode(params["encoder"], obs_u)
        left_v = encode(params["encoder"], obs_v)

        def one(inputs):
            u, v, lu, lv, goal_task, key = inputs
            origins = jnp.concatenate((u[None], v[None], obs_s))
            left = jnp.concatenate((lu[None], lv[None], left_s))
            size = len(origins) * action_samples
            noise = jax.random.normal(key, (action_samples, len(origins), agent.action_dim), dtype=jnp.float32)
            tasks = jnp.broadcast_to(goal_task, (size, agent.config.latent_dim))
            actions = actor(params["actor"], jnp.tile(origins, (action_samples, 1)), tasks,
                            noise.reshape(size, agent.action_dim))
            f = forward_map(params["forward_map"], jnp.tile(left, (action_samples, 1)), tasks, actions)
            return f.reshape(2, action_samples, len(origins), agent.config.latent_dim).mean(axis=(0, 1))

        return jax.lax.map(one, (obs_u, obs_v, left_u, left_v, goal_tasks, keys))

    return query


def occupancy_terms(prediction, candidate_mass, goal_mass, candidate_cells, start_cells, goal_cells, discount):
    """Turn integrated next-state predictions into time-zero-inclusive cell masses."""
    fu, fv, fs = prediction[:, 0], prediction[:, 1], prediction[:, 2:]
    goal_is_candidate = goal_cells[:, None] == candidate_cells
    return (
        discount * (fu @ candidate_mass.T) + (start_cells[:, None] == candidate_cells),
        discount * (fv @ candidate_mass.T) + goal_is_candidate,
        discount * np.einsum("bd,bd->b", fu, goal_mass) + (start_cells == goal_cells),
        discount * np.einsum("bd,bd->b", fv, goal_mass) + 1,
        discount * np.einsum("bsd,sd->bs", fs, candidate_mass) + 1,
        discount * np.einsum("bsd,bd->bs", fs, goal_mass) + goal_is_candidate,
    )


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def project(densities, eligible, cells, free):
    hits = evaluate_first_hitting(densities, min_self_density=1e-5, min_gap=1e-3, tolerance=0.05)
    stable = hits["stable_mask"] & eligible
    plausible = hits["plausible_mask"] & eligible

    def aggregate(values):
        return np.bincount(cells, weights=values.sum(axis=0), minlength=free.size).reshape(free.shape)

    trials, stable_counts, plausible_counts = map(aggregate, (eligible, stable, plausible))
    score = np.clip(hits["raw"], 0, 1)
    measured = ratio(aggregate(np.where(stable, score, 0)), stable_counts)
    scored = free & np.isfinite(measured)
    return dict(
        cell_dab=np.where(free & ~scored, 0, measured), measured_cell_dab=measured,
        scored_cell_mask=scored, coverage=ratio(stable_counts, trials),
        plausible_coverage=ratio(plausible_counts, trials), eligible_trials=trials,
        stable_trials=stable_counts, plausible_trials=plausible_counts,
        raw_first_hit=hits["raw"], eligible_mask=eligible, stable_mask=stable, plausible_mask=plausible,
    )


def plot(path, x, y, free, result, peaks, mode, k, pair_sampling):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    walls = ListedColormap(["#243242", "#e3e9ef"])
    for ax, key, title, label, cmap, maximum in zip(
        axes, ("cell_dab", "coverage", "plausible_coverage"),
        ("Cell DAB", "Numerical coverage", "Probability coverage"),
        ("Mean clipped first-hit estimate", "Fraction passing numerical checks", "Fraction within plausibility bounds"),
        ("viridis", "cividis", "cividis"), (max(1e-6, np.nanmax(result["cell_dab"])), 1, 1),
        strict=True,
    ):
        ax.pcolormesh(x, y, free, cmap=walls, vmin=0, vmax=1, shading="nearest")
        surface = ax.pcolormesh(x, y, result[key], cmap=cmap, vmin=0, vmax=maximum, shading="nearest")
        fig.colorbar(surface, ax=ax, shrink=0.72, pad=0.025, label=label)
        ax.set(aspect="equal", title=title, xlabel="OGBench x", ylabel="OGBench y")
    for rank, cell in enumerate(peaks[:8], 1):
        xy = x[cell], y[cell]
        axes[0].scatter(*xy, s=23, edgecolors="white", facecolors="#ed7657", linewidth=0.9)
        axes[0].annotate(str(rank), xy, xytext=(5, 3), textcoords="offset points", color="white",
                         fontsize=9, fontweight="bold")
    fig.suptitle(f"AntMaze Medium | {mode} reference measure | k={k}", fontsize=19, fontweight="bold")
    pair_label = "Uniform start/goal cells" if pair_sampling == "uniform-cells" else "Replay start/goal states"
    fig.supxlabel(f"{x.shape[1]} x {x.shape[0]} grid | {pair_label} | Empty free cells set to zero", fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_result(directory, metadata, sampling, result, weights, mode, k):
    directory.mkdir()
    x, y, free = (sampling[key] for key in ("X", "Y", "free"))
    dab = result["cell_dab"]
    scored = result["scored_cell_mask"]
    eligible = scored & (result["coverage"] >= 0.5)
    peaks = sorted(find_local_maxima(dab, eligible, k=k), key=lambda cell: dab[cell], reverse=True)
    np.savez_compressed(
        directory / "first_hitting_results.npz", **sampling, **result, reference_weights=weights.reshape(free.shape),
        reference_measure=mode, valid_mask=free.ravel(), mean_clipped=dab[free],
        maxima=np.asarray(peaks, dtype=np.intp).reshape(-1, 2), peak_radius_in_cells=k,
    )
    rows = [
        (rank, row, col, x[row, col], y[row, col], dab[row, col],
         result["coverage"][row, col], result["plausible_coverage"][row, col])
        for rank, (row, col) in enumerate(peaks, 1)
    ]
    with (directory / "peaks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rank", "row", "col", "x", "y", "dab", "stable_coverage", "plausible_coverage"))
        writer.writerows(rows)
    trials = result["eligible_trials"].sum()
    summary = metadata | dict(
        reference_measure=mode, reference_mass_on_grid=float(weights.sum()), peak_radius_in_cells=k,
        scored_cells=int(scored.sum()), zero_filled_free_cells=int((free & ~scored).sum()),
        eligible_pair_pose_trials=int(trials), stable_fraction=float(result["stable_trials"].sum() / trials),
        plausible_fraction=float(result["plausible_trials"].sum() / trials),
        peak_count=len(peaks), top_peaks=[dict(x=float(r[3]), y=float(r[4]), dab=float(r[5])) for r in rows[:8]],
        interpretation=(
            "Cell-average B weighted by the empirical next-state replay mass. The learned density is relative "
            "to this replay distribution."
            if mode == "dataset" else
            "Equal mass over replay-supported grid cells with the trained networks held fixed. "
            "This is a sensitivity check, since the trained density is relative to replay."
        ),
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(directory / "dab_map.png", x, y, free, result, peaks, mode, k, metadata["pair_sampling"])
    print(f"{mode}: {len(peaks)} peaks across {int(scored.sum())} scored cells, saved to {directory}", flush=True)


def run(args):
    from ogbench.utils import make_env_and_datasets

    modes = tuple(dict.fromkeys(args.reference_measure or ("dataset",)))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    agent, config, step, _ = load_checkpoint(args.checkpoint, args.device, compile_updates=False)
    replay = load_replay(args.dataset_path, max_episodes=config.max_episodes)
    dataset_hash = digest(args.dataset_path) if args.dataset_path.is_file() else None
    env = make_env_and_datasets(ANTMAZE_DATASET, env_only=True, render_mode=None)
    try:
        x, y, free, _, _, _ = maze_geometry(env.unwrapped, args.grid_size, pointmaze=False)
    finally:
        env.close()
    origin_cells = grid_cell_ids(replay.observations, x, y, free)
    destination_cells = grid_cell_ids(replay.next_observations, x, y, free)
    candidates, starts, goals, dest_rows = choose_samples(
        args, replay, x, y, free, origin_cells, destination_cells, dataset_hash,
    )
    counts = np.bincount(destination_cells[destination_cells >= 0], minlength=x.size)
    if args.pair_sampling == "uniform-cells":
        starts, goals = sample_uniform_cell_pairs(origin_cells, counts, args.pairs, np.random.default_rng(args.seed))
    candidate_cells, start_cells, goal_cells = origin_cells[candidates], origin_cells[starts], origin_cells[goals]
    if min(candidate_cells.min(), start_cells.min(), goal_cells.min(), destination_cells[dest_rows].min()) < 0:
        raise ValueError("Sampling includes a state outside the free grid")
    eligible = ((candidate_cells != start_cells[:, None]) & (candidate_cells != goal_cells[:, None])
                & (counts[candidate_cells] > 0) & (counts[goal_cells, None] > 0))
    if not eligible.any():
        raise ValueError("No eligible start, goal and candidate cell combinations")
    params = agent.state["params"]
    with jax.default_device(agent.device), jax.default_matmul_precision("high"):
        sums, sample_counts = sum_destination_embeddings(
            params["backward_map"], replay.next_observations, dest_rows, destination_cells, x.size, config.fb.latent_dim,
        )
        weighted = {
            mode: weight_cell_embedding_sums(sums, sample_counts, counts, len(replay), reference_measure=mode)
            for mode in modes
        }
        chunks = {mode: [[] for _ in range(6)] for mode in modes}
        query = make_forward_query(agent, args.action_samples)
        candidate_obs = jnp.asarray(replay.observations[candidates])
        candidate_left = jax.jit(encode)(params["encoder"], candidate_obs)
        keys = jax.random.split(jax.random.PRNGKey(args.seed), len(starts))
        print(f"{len(starts)} start–goal pairs, {len(candidates)} poses, {len(dest_rows)} next-state embeddings", flush=True)
        for begin in range(0, len(starts), args.batch_size):
            end = begin + args.batch_size
            part = slice(begin, end)
            prediction = np.asarray(query(
                params, candidate_obs, candidate_left, replay.observations[starts[part]],
                replay.observations[goals[part]], keys[part],
            ), dtype=np.float64)
            for mode in modes:
                terms = occupancy_terms(
                    prediction, weighted[mode][candidate_cells], weighted[mode][goal_cells[part]], candidate_cells,
                    start_cells[part], goal_cells[part], config.fb.discount,
                )
                for values, term in zip(chunks[mode], terms, strict=True):
                    values.append(term)
            if end % 20 == 0 or end >= len(starts):
                print(f"Evaluated {min(end, len(starts))}/{len(starts)} start–goal pairs", flush=True)

    sampling = dict(
        X=x, Y=y, free=free, candidate_indices=candidates, candidate_cells=candidate_cells,
        start_indices=starts, goal_indices=goals, destination_sample_indices=dest_rows,
        destination_counts=counts.reshape(x.shape), starts=replay.observations[starts, :2],
        goals=replay.observations[goals, :2],
    )
    metadata = dict(
        checkpoint=args.checkpoint.name, checkpoint_sha256=digest(args.checkpoint), optimizer_updates=step,
        dataset=ANTMAZE_DATASET, replay_file_sha256=dataset_hash, replay_transitions=len(replay),
        seed=args.seed, pairs=len(starts), grid_shape=x.shape, candidate_poses=len(candidates),
        pair_sampling=args.pair_sampling, sampling_archive=str(args.sampling_archive) if args.sampling_archive else None,
        action_samples=args.action_samples, gamma=config.fb.discount, peak_min_stable_coverage=0.5,
        method=("Discounted next-state occupancy mass is integrated over each cell and converted to current-inclusive "
                "mass by adding the origin-cell indicator. The original DAB formula uses representative replay poses; "
                "its aggregated results approximate spatial first hits."),
    )
    for mode in modes:
        densities = tuple(np.concatenate(values, axis=0) for values in chunks[mode])
        result = project(densities, eligible, candidate_cells, free)
        save_result(args.output_dir / mode, metadata, sampling, result,
                    reference_cell_weights(counts, len(replay), mode), mode, args.k)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sampling-archive", type=Path,
                        help="Reuse candidate and destination samples, and pairs unless uniform cells are requested")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference-measure", action="append", choices=("dataset", "uniform-cells"),
                        help="Dataset next-state frequency by default. Repeat to include the uniform-cell control.")
    parser.add_argument("--pair-sampling", choices=("replay", "uniform-cells"), default="replay",
                        help="Sample replay rows or give each replay-supported cell equal start/goal probability")
    for option, default in (
        ("seed", 3917), ("grid-size", 50), ("k", 10), ("pairs", 160), ("poses-per-cell", 4),
        ("action-samples", 4), ("destination-sample-cap", 256), ("batch-size", 4),
    ):
        parser.add_argument(f"--{option}", type=int, default=default)
    args = parser.parse_args(argv)
    if args.grid_size < 2 or min(args.k, args.pairs, args.poses_per_cell, args.action_samples,
                                 args.destination_sample_cap, args.batch_size) < 1:
        parser.error("Grid size must be at least two and counts must be positive")
    args.dataset_path = args.dataset_path.expanduser()
    run(args)


if __name__ == "__main__":
    main()
