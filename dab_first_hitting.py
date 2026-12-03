"""Post-hoc goal-before-bottleneck metric from an existing FB checkpoint.

For each independently sampled pair (u, v), and each candidate state s,
compute a discounted first-hit-before-goal estimate using a single policy pi_v:

    H(u, s; v) = (P_us - P_uv * P_vs) / (1 - P_sv * P_vs)

where P_xy = m^{pi_v}(x, y) / m^{pi_v}(y, y).

Run from the project root, e.g.:
    python dab_first_hitting.py --checkpoint experiments/.../epoch_0800.pkl \
        --doorway-scale 2.0 --pairs 1000 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to a trained FB checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--doorway-scale", type=float, default=1.5,
                        help="Must match the geometry used in training")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--pair-sampling", choices=("uniform", "mesh"), default="uniform",
                        help="Draw each endpoint from continuous free space or from valid mesh states")
    parser.add_argument("--pair-mesh-size", type=int, default=21,
                        help="Number of points per axis for mesh endpoints, independent of --grid-size")
    parser.add_argument("--symmetry-pairs", action="store_true",
                        help="Include all eight square symmetries of each base pair")
    parser.add_argument("--clip-max", type=float, default=1.0,
                        help="Upper cap applied to each stable estimate before averaging")
    parser.add_argument("--grid-size", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Number of goals per batch; reduce for limited VRAM")
    parser.add_argument("--policy", choices=("greedy", "softmax"), default="greedy",
                        help="Must match the FB TD target's action-selection policy")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Used only with --policy softmax")
    parser.add_argument("--min-self-density", type=float, default=1e-5,
                        help="Diagnostic floor for m(s,s) and m(v,v)")
    parser.add_argument("--min-gap", type=float, default=1e-3,
                        help="Reject 1-P_sv*P_vs <= this value")
    parser.add_argument("--probability-tolerance", type=float, default=0.05,
                        help="Tolerance around [0,1] for diagnostic plausibility filtering")
    parser.add_argument("--output-dir", default="results/first_hitting")
    return parser.parse_args()


def square_symmetries(points, size):
    """All D4 transforms, in matching order for start and goal arrays."""
    centered = np.asarray(points, dtype=np.float64) - size / 2
    transforms = []
    for swap in (False, True):
        base = centered[:, ::-1] if swap else centered
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            transforms.append(base * np.array([sx, sy]) + size / 2)
    return np.concatenate(transforms)


def build_valid_grid(env, grid_size):
    coords = np.linspace(0.0, float(env.size), grid_size)
    X, Y = np.meshgrid(coords, coords)
    wall_mask = np.zeros(X.shape, dtype=bool)
    for block in env.wall_blocks:
        wall_mask |= (
            (X >= block.xmin) & (X <= block.xmax)
            & (Y >= block.ymin) & (Y <= block.ymax)
        )
    valid_mask = ~wall_mask.ravel()
    all_states = np.stack([X.ravel(), Y.ravel()], axis=-1)
    return X, Y, valid_mask, jnp.asarray(all_states[valid_mask])


def sample_pairs(env, count, seed, sampling, mesh_size):
    """Draw independent start and goal states for each pair."""
    if sampling == "uniform":
        return jnp.asarray(env.sample_points(count)), jnp.asarray(env.sample_points(count))

    _, _, _, mesh_states = build_valid_grid(env, mesh_size)
    if len(mesh_states) == 0:
        raise ValueError("The pair mesh contains no free states")
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(mesh_states), size=(2, count))
    return mesh_states[indices[0]], mesh_states[indices[1]]


def compute_density_terms(learner, states, b_states, u, v, z, policy, temperature, batch_size, seed=0,
                          *, proposal_sets=4):
    """Return all six density terms for the same policy pi_{z_i}.

    u, v: (G, obs_dim); z: (G, D); states: (S, obs_dim); b_states: (S, D).
    z conditions the policy. The destination v is represented by B(v).
    Returns: m_us (G,S), m_vs (G,S), m_uv (G,), m_vv (G,),
             m_ss (G,S), m_sv (G,S).
    """
    count_states, latent_dim = b_states.shape
    continuous = getattr(learner, "continuous", False)
    use_actor = getattr(learner, "use_actor", False)
    if use_actor:
        params = learner.state["params"]["f"]
        actor_target = learner.state["actor"]["target"]
        policy_params = learner.state["target"]["f"]
    elif continuous:
        params = learner.state["params"]["f"]
        policy_params = learner.state["target"]["f"] if policy == "softmax" else params
        proposal_key = jax.device_put(jax.random.PRNGKey(seed), learner.device)

    def chosen_forward(obs, tasks):
        if use_actor:
            features = learner.featuriser.transform(obs)
            actions = learner.actor_policy_actions(actor_target, policy_params, features, tasks)
            return learner.forward_network.apply(params, features, tasks, actions)
        if continuous:
            features = learner.featuriser.transform(obs)
            return learner.continuous_policy_embedding(
                params, policy_params, features, tasks, proposal_key,
                temperature=temperature if policy == "softmax" else None, proposal_sets=proposal_sets)
        f = learner.embed_F(obs, tasks)  # (N, D, A)
        q = jnp.einsum("nda,nd->na", f, tasks)  # (N, A)
        if policy == "greedy":
            actions = jnp.argmax(q, axis=-1)
            return jnp.take_along_axis(
                f, actions[:, None, None], axis=-1
            ).squeeze(-1)  # (N, D)
        weights = jax.nn.softmax(q / temperature, axis=-1)
        return jnp.einsum("nda,na->nd", f, weights)

    @jax.jit
    def compute_chunk(u_chunk, v_chunk, z_chunk):
        # Starting at u and v, both following policy pi_v.
        f_u = chosen_forward(u_chunk, z_chunk)  # (G, D)
        f_v = chosen_forward(v_chunk, z_chunk)  # (G, D)

        # Starting at every candidate s for each of the G goal policies.
        def from_candidates(zi):
            return chosen_forward(states, jnp.broadcast_to(zi, (count_states, latent_dim)))
        f_s = (jax.lax.map(from_candidates, z_chunk) if continuous
               else jax.vmap(from_candidates)(z_chunk))  # (G, S, D)

        # Each *destination* B(y) is evaluated under the same pi_v.
        m_us = f_u @ b_states.T  # (G, S)
        m_vs = f_v @ b_states.T  # (G, S)
        b_v = learner.embed_B(v_chunk)
        m_uv = jnp.einsum("gd,gd->g", f_u, b_v)  # (G,)
        m_vv = jnp.einsum("gd,gd->g", f_v, b_v)  # (G,)
        m_ss = jnp.einsum("gsd,sd->gs", f_s, b_states)  # (G, S)
        m_sv = jnp.einsum("gsd,gd->gs", f_s, b_v)  # (G, S)
        return m_us, m_vs, m_uv, m_vv, m_ss, m_sv

    chunks = [[] for _ in range(6)]
    for start in range(0, len(u), batch_size):
        end = min(start + batch_size, len(u))
        values = compute_chunk(u[start:end], v[start:end], z[start:end])
        for outputs, value in zip(chunks, values):
            # Float64 is useful for the cancellation in the post-hoc formula.
            outputs.append(np.asarray(value, dtype=np.float64))
        if (start // batch_size + 1) % 20 == 0 or end == len(u):
            print(f"Computed {end}/{len(u)} goal policies", flush=True)
    return tuple(np.concatenate(arrays, axis=0) for arrays in chunks)


def evaluate_first_hitting(densities, min_self_density, min_gap, tolerance):
    m_us, m_vs, m_uv, m_vv, m_ss, m_sv = densities
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        P_us = m_us / m_ss
        P_vs = m_vs / m_ss
        P_uv = (m_uv / m_vv)[:, None]
        P_sv = m_sv / m_vv[:, None]
        gap = 1.0 - P_sv * P_vs
        first_hit = (P_us - P_uv * P_vs) / gap

    # Only reject numeric singularities here; do not change sign or clip values.
    stable = (
        np.isfinite(first_hit)
        & np.isfinite(P_us) & np.isfinite(P_uv)
        & np.isfinite(P_vs) & np.isfinite(P_sv)
        & (m_ss > min_self_density)
        & (m_vv[:, None] > min_self_density)
        & (gap > min_gap)
    )
    stable_hit = np.where(stable, first_hit, np.nan)

    # More restrictive diagnostic, NOT an unbiased estimator of beta(s).
    def plausible(p):
        return (p >= -tolerance) & (p <= 1.0 + tolerance)

    plausible_mask = (
        stable & plausible(P_us) & plausible(P_uv)
        & plausible(P_vs) & plausible(P_sv) & plausible(first_hit)
    )
    # Clip only small tolerated deviations, and only for this diagnostic plot.
    plausible_hit = np.where(plausible_mask, np.clip(first_hit, 0.0, 1.0), np.nan)

    return {
        "raw": first_hit,
        "stable": stable_hit,
        "plausible": plausible_hit,
        "stable_mask": stable,
        "plausible_mask": plausible_mask,
        "gap": gap,
        "P_us": P_us, "P_uv": P_uv, "P_vs": P_vs, "P_sv": P_sv,
    }


def nanmean_no_warning(values):
    counts = np.sum(np.isfinite(values), axis=0)
    means = np.nansum(values, axis=0) / np.maximum(counts, 1)
    return np.where(counts > 0, means, np.nan)


def fill_grid(values, valid_mask=None):
    """Return full-grid values, filling omitted wall cells with zeros."""
    values = np.asarray(values)
    if valid_mask is None or values.shape[-1] == valid_mask.size:
        return values

    full_grid = np.zeros((*values.shape[:-1], valid_mask.size), dtype=values.dtype)
    full_grid[..., valid_mask] = values
    return full_grid


def save_heatmap(values, X, Y, valid_mask, env, path, title, colorbar_label):
    from fb_navigation.environments.continuous_four_rooms import visualize_environment

    full_grid = fill_grid(values, valid_mask)
    masked_grid = np.ma.masked_invalid(full_grid.reshape(X.shape))
    fig, ax = plt.subplots(figsize=(7, 6))
    mesh = ax.pcolormesh(X, Y, masked_grid, shading="nearest", cmap="viridis")
    visualize_environment(
        env, ax, draw_grid=False,
        draw_initial_position=False, draw_goal=False
    )
    ax.set(xlim=(0, env.size), ylim=(0, env.size), xlabel="x", ylabel="y", title=title)
    ax.set_aspect("equal")
    fig.colorbar(mesh, ax=ax, label=colorbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)


def summarise(values, name):
    finite = values[np.isfinite(values)]
    if not finite.size:
        print(f"{name}: no finite values")
        return
    print(f"{name} percentiles [0,1,10,50,90,99,100]:",
          np.percentile(finite, [0, 1, 10, 50, 90, 99, 100]))


def main():
    args = arguments()
    from fb_navigation.agents.forward_backward_jax import _device

    with jax.default_device(_device(args.device)):
        run(args)


def run(args):
    if args.batch_size < 1 or args.pairs < 1 or args.grid_size < 2:
        raise ValueError("batch-size and pairs must be >=1; grid-size must be >=2")
    if args.pair_sampling == "mesh" and args.pair_mesh_size < 2:
        raise ValueError("pair-mesh-size must be >=2")
    if args.temperature <= 0:
        raise ValueError("temperature must be positive")
    if not np.isfinite(args.clip_max) or args.clip_max <= 0:
        raise ValueError("clip-max must be finite and positive")

    from fb_navigation.agents.forward_backward_jax import FBLearner
    from fb_navigation.environments.adjustable_four_rooms import AdjustableFourRooms
    from fb_navigation.environments.continuous_four_rooms_jax import ContinuousWorld

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    learner = FBLearner.from_checkpoint(args.checkpoint, device=args.device)
    if learner.continuous:
        if learner.environment_config is None:
            raise ValueError("Continuous checkpoint must contain the training environment geometry")
        env = ContinuousWorld.from_movement_config(learner.environment_config, seed=args.seed + 3)
    else:
        env = AdjustableFourRooms(
            doorway_scale=args.doorway_scale,
            include_stay_action=False,
            seed=args.seed + 3,
        )
        metadata_path = Path(args.checkpoint).parent / 'metadata.json'
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if 'wall_blocks' in metadata:
                block_type = type(env.wall_blocks[0])
                env._wall_blocks = [block_type(*block) for block in metadata['wall_blocks']]

    X, Y, valid_mask, states = build_valid_grid(env, args.grid_size)
    b_states = learner.embed_B(states)
    u, v = sample_pairs(env, args.pairs, args.seed, args.pair_sampling, args.pair_mesh_size)
    if args.symmetry_pairs:
        # Verify the recorded geometry has the symmetry being sampled.
        for points in (np.asarray(states),):
            transformed = square_symmetries(points, env.size)
            for block in env.wall_blocks:
                inside = ((transformed[:, 0] > block.xmin + 1e-7)
                          & (transformed[:, 0] < block.xmax - 1e-7)
                          & (transformed[:, 1] > block.ymin + 1e-7)
                          & (transformed[:, 1] < block.ymax - 1e-7))
                if inside.any():
                    raise ValueError('Recorded wall geometry is not square-symmetric')
        u = jnp.asarray(square_symmetries(u, env.size))
        v = jnp.asarray(square_symmetries(v, env.size))
    z = learner.embed_B(v)  # Must use same z preprocessing as training.

    print("Grid states:", states.shape, "goals:", z.shape)
    print("Pair sampling:", args.pair_sampling)
    print("Policy:", args.policy, "temperature:", args.temperature)
    densities = compute_density_terms(
        learner, states, b_states, u, v, z,
        args.policy, args.temperature, args.batch_size, seed=args.seed
    )
    results = evaluate_first_hitting(
        densities, args.min_self_density,
        args.min_gap, args.probability_tolerance
    )

    m_us, m_vs, m_uv, m_vv, m_ss, m_sv = densities

    tol = args.probability_tolerance

    # Failure masks for each estimated probability
    checks = {
        "P_us": results["P_us"],
        "P_vs": results["P_vs"],
        "P_sv": results["P_sv"],
        "first_hit": results["raw"],
    }

    for name, p in checks.items():
        failed = (
                ~np.isfinite(p)
                | (p < -tol)
                | (p > 1 + tol)
        )

        failure_rate = np.mean(failed, axis=0)

        print(name, "failure fraction:", np.mean(failed))

        save_heatmap(
            failure_rate, X, Y, valid_mask, env,
            output_dir / f"failures_{name}.png",
            f"Failure rate: {name}",
            "Fraction rejected"
        )

    # Also check the numerical stability conditions
    for name, failed in {
        "small_self_density": m_ss <= args.min_self_density,
        "small_gap": results["gap"] <= args.min_gap,
    }.items():
        save_heatmap(
            np.mean(failed, axis=0),
            X, Y, valid_mask, env,
            output_dir / f"failures_{name}.png",
            f"Failure rate: {name}",
            "Fraction rejected"
        )
    tol = 0.05

    for name in ["P_us", "P_vs", "P_sv"]:
        p = results[name]

        print(
            name,
            "Below zero:", np.mean(p < -tol),
            "Above one:", np.mean(p > 1 + tol)
        )

    m_us, m_vs, m_uv, m_vv, m_ss, m_sv = densities
    print("Negative m_us fraction:", np.mean(m_us < 0))
    print("Negative m_ss fraction:", np.mean(m_ss < 0))
    print("Negative m_vv fraction:", np.mean(m_vv < 0))
    summarise(m_ss, "m_ss")
    summarise(m_vv, "m_vv")
    summarise(results["gap"], "1 - P_sv*P_vs")
    summarise(results["raw"], "Raw first-hit estimate")
    print("Stable ratio fraction:", np.mean(results["stable_mask"]))
    print("Plausible ratio fraction:", np.mean(results["plausible_mask"]))

    stable_mean = nanmean_no_warning(results["stable"])
    # Keep all finite estimates, including values outside [0, 1], without
    # applying the self-density, gap, or plausibility filters.
    raw_finite = np.where(np.isfinite(results["raw"]), results["raw"], np.nan)
    raw_mean = nanmean_no_warning(raw_finite)
    finite_counts = np.sum(np.isfinite(results["raw"]), axis=0)
    negative_counts = np.sum(np.isfinite(results["raw"]) & (results["raw"] < 0), axis=0)
    negative_percent = np.where(
        finite_counts > 0,
        100.0 * negative_counts / np.maximum(finite_counts, 1),
        np.nan,
    )
    above_105_counts = np.sum(
        np.isfinite(results["raw"]) & (results["raw"] > 1.05), axis=0
    )
    above_105_percent = np.where(
        finite_counts > 0,
        100.0 * above_105_counts / np.maximum(finite_counts, 1),
        np.nan,
    )
    plausible_mean = nanmean_no_warning(results["plausible"])
    coverage = np.mean(results["plausible_mask"], axis=0)
    clipped_hit = np.where(
        results["stable_mask"],
        np.clip(results["raw"], 0.0, args.clip_max),
        np.nan
    )

    mean_clipped = nanmean_no_warning(clipped_hit)
    clipped_title = f"Post-hoc first-hit: mean clipped to [0, {args.clip_max:g}]"
    if args.pair_sampling == "mesh":
        clipped_title += f"\n{len(u):,} pairs from a {args.pair_mesh_size} × {args.pair_mesh_size} mesh"
    stable_coverage = np.mean(results['stable_mask'], axis=0)
    mean_clipped_1p5 = nanmean_no_warning(np.where(
        results["stable_mask"],
        np.clip(results["raw"], 0.0, 1.5),
        np.nan,
    ))
    for scores, filename, title, cb_label in [
        (stable_coverage, "first_hit_stable_coverage.png", "Fraction retained before clipping", "Valid fraction"),
        (mean_clipped_1p5, "first_hit_clipped_1p5_mean.png", "Post-hoc first-hit: mean after clipping to [0, 1.5]", "Clipped first-hit estimate"),
        (above_105_percent, "first_hit_above_1p05_percent.png", "First-hit estimates above 1.05 among finite pairs", "Finite estimates above 1.05 (%)"),
        (negative_percent, "first_hit_negative_percent.png", "Negative first-hit estimates among finite pairs", "Finite estimates below zero (%)"),
        (raw_mean, "first_hit_raw_mean.png", "Post-hoc first-hit: all finite estimates", "Unclipped first-hit estimate"),
        (stable_mean, "first_hit_stable_mean.png", "Post-hoc first-hit: numerically stable mean", "Discounted first-hit estimate"),
        (plausible_mean, "first_hit_plausible_mean.png", "Post-hoc first-hit: plausible-only diagnostic", "Filtered first-hit estimate"),
        (coverage, "first_hit_coverage.png", "Fraction of pairs passing plausibility checks", "Valid fraction"),
        (nanmean_no_warning(m_us), "mean_successor_density.png", "Mean FB successor density from u", "Mean successor density"),
        (
                mean_clipped,
                "first_hit_clipped_mean.png",
                clipped_title,
                "Clipped first-hit estimate"
        ),
    ]:
        save_heatmap(scores, X, Y, valid_mask, env, output_dir / filename, title, cb_label)

    grid_values = dict(
        raw_mean=raw_mean, stable_mean=stable_mean, plausible_mean=plausible_mean,
        negative_percent=negative_percent, finite_counts=finite_counts,
        above_105_percent=above_105_percent,
        mean_clipped_1p5=mean_clipped_1p5,
        mean_clipped=mean_clipped, first_hit_clipped=clipped_hit,
        stable_mask=results['stable_mask'], stable_coverage=stable_coverage,
        coverage=coverage,
        # Pairwise arrays facilitate diagnostic analysis and convergence tests.
        first_hit_stable=results["stable"],
        first_hit_plausible=results["plausible"],
        P_us=results["P_us"],
        P_vs=results["P_vs"], P_sv=results["P_sv"],
    )
    np.savez_compressed(
        output_dir / "first_hitting_results.npz",
        X=X, Y=Y, valid_mask=valid_mask,
        states=np.stack((X.ravel(), Y.ravel()), axis=-1).astype(states.dtype),
        u=np.asarray(u), v=np.asarray(v), P_uv=results["P_uv"],
        **{name: fill_grid(values, valid_mask) for name, values in grid_values.items()},
    )
    summary = dict(
        checkpoint=args.checkpoint, seed=args.seed, pairs=args.pairs,
        pair_sampling=args.pair_sampling,
        grid_size=args.grid_size, doorway_scale=args.doorway_scale,
        policy=args.policy, temperature=args.temperature,
        min_self_density=args.min_self_density, min_gap=args.min_gap,
        symmetry_pairs=args.symmetry_pairs, total_pairs=len(u), clip_max=args.clip_max,
        clipping=f'Clip each stable H(u,s;v) to [0,{args.clip_max:g}] before averaging over pairs',
        retained_fraction=float(np.mean(results['stable_mask'])),
        clipped_fraction_among_retained=float(np.mean(
            ((results['raw'] < 0) | (results['raw'] > args.clip_max))[results['stable_mask']]
        )),
        interpretation='Discounted post-hoc first-hit-before-goal estimate from learned continuous densities',
    )
    if args.pair_sampling == "mesh":
        summary["pair_mesh_size"] = args.pair_mesh_size
    if learner.continuous:
        summary.pop('doorway_scale')
        summary.update(action_space='continuous', environment=learner.environment_config,
                       continuous_action_samples=learner.continuous_action_samples)
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print("Saved", output_dir / "first_hitting_results.npz")


if __name__ == "__main__":
    main()
