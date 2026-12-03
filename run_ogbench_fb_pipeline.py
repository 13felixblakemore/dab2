"""Train continuous-action FB on OGBench PointMaze or AntMaze and evaluate DAB options.

After finding DAB peaks, the pipeline evaluates epsilon-greedy and Boltzmann
options in MuJoCo from the same starts. It saves per-peak success rates and
first-hit steps in option_success_k<K>.{csv,npz} for epsilon-greedy and
option_success_k<K>_boltzmann.{csv,npz} for Boltzmann. Select one policy with
--option-policy or set --option-starts=0 to skip rollouts.
With --continuous-policy=actor, FB bootstrapping, DAB and options use a learned
deterministic policy. Option sampling flags apply only to the sampled policy.

Install ogbench alongside the project requirements. Run from the project root:
    python run_ogbench_fb_pipeline.py "@experiments/ogbench/medium_navigate.json"
    python run_ogbench_fb_pipeline.py --dataset antmaze-medium-navigate-v0 --output-dir results/dab/antmaze_medium
"""

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

from choose_bottlenecks import add_peak_threshold_arguments, find_local_maxima
from dab_first_hitting import compute_density_terms, evaluate_first_hitting, nanmean_no_warning
from evaluate_ogbench_options import add_option_arguments, evaluate_options
from fb_navigation.agents.forward_backward_jax import FBLearner, RadialBasisFunction2D


POINTMAZE_DATASETS = tuple(
    f"pointmaze-{maze}-{data}-v0"
    for maze, data in product(("medium", "large", "giant"), ("navigate", "stitch"))
)
ANTMAZE_DATASETS = tuple(
    f"antmaze-{maze}-{data}-v0"
    for maze, data in product(("medium", "large", "giant", "teleport"), ("navigate", "stitch", "explore"))
    if (maze, data) != ("giant", "explore")
)
DATASETS = POINTMAZE_DATASETS + ANTMAZE_DATASETS


class ConfigArgumentParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, line):
        option = line.strip()
        return [] if not option or option.startswith("#") else [option]


def expand_json_configs(parser, argv):
    expanded = []
    for argument in argv:
        if not (argument.startswith("@") and Path(argument[1:]).suffix.lower() == ".json"):
            expanded.append(argument)
            continue

        path = Path(argument[1:])
        try:
            config = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            parser.error(f"Cannot load {path}: {error}")
        if not isinstance(config, dict):
            parser.error(f"{path} must contain a JSON object")
        for key, value in config.items():
            if value is None and key in (
                "dataset_path", "checkpoint", "peak_tolerance", "peak_margin", "option_temperature",
                "actor_learning_rate",
            ):
                continue
            if type(value) not in (str, int, float):
                parser.error(f"{path}: {key} must be a string or number")
            expanded.append(f"--{key.replace('_', '-')}={value}")
    return expanded


def buffer_capacity(value):
    if value == "dataset":
        return value
    capacity = int(value)
    if capacity < 1:
        raise argparse.ArgumentTypeError("expected 'dataset' or a positive integer")
    return capacity


class OGBenchMazeFB(FBLearner):
    def __init__(self, *args, continuous_action_box=True, **kwargs):
        super().__init__(*args, continuous_action_box=continuous_action_box, **kwargs)


PointMazeFB = OGBenchMazeFB


def arguments(argv=None):
    parser = ConfigArgumentParser(
        description=__doc__, fromfile_prefix_chars="@",
        epilog="Load a preset with @FILE.json. A repeated option after the file overrides its value.",
    )
    parser.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="JAX device, e.g. cpu or gpu:0")
    parser.add_argument("--dataset-path", type=Path,
                        help="Local OGBench training .npz, also used for AntMaze checkpoint analysis")
    parser.add_argument("--checkpoint", type=Path,
                        help="Analyze a trusted FB checkpoint produced by this script")
    parser.add_argument("--checkpoint-interval", type=int, default=0,
                        help="Save intermediate checkpoints every N optimizer updates (0 disables)")
    parser.add_argument("--dataset-dir", type=Path, default=Path("~/.ogbench/data"),
                        help="Cache directory for OGBench downloads")
    parser.add_argument("--updates", type=int, default=50_000)
    parser.add_argument("--target-update-interval", type=int, default=20,
                        help="Optimizer steps between target updates")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=buffer_capacity, default="dataset",
                        help="Replay capacity or 'dataset' to keep every transition")
    parser.add_argument("--buffer-device", default="cpu", help="Device holding offline replay")
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2,
                        help="Additional hidden layers after the first")
    parser.add_argument("--activation", choices=("relu", "gelu"), default="relu",
                        help="Hidden-layer activation for FB training (default: relu)")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                        help="Learning rate schedule over --updates (default: constant)")
    parser.add_argument("--lr-warmup-steps", type=int, default=0,
                        help="Optimizer updates to ramp up to --learning-rate (default: 0)")
    parser.add_argument("--lr-end-factor", type=float, default=0.1,
                        help="Final cosine rate as a fraction of --learning-rate (default: 0.1)")
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--polyak-coef", type=float, default=0.95,
                        help="Weight on the old target parameters")
    parser.add_argument("--reg-coef", type=float, default=1.0)
    parser.add_argument("--b-regularization", choices=("orthonormal", "touati_continuous"),
                        default="orthonormal")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Softmax temperature for both FB training and DAB")
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--z-sampling", choices=("replay", "cauchy"), default="cauchy",
                        help="FB task-vector sampling (default: cauchy)")
    parser.add_argument("--cauchy-scale", type=float, default=0.5,
                        help="Cauchy radius scale before multiplying by sqrt(embed_dim)")
    parser.add_argument("--zero-z-p", type=float, default=0.0, help="Probability of a zero task vector")
    parser.add_argument("--continuous-action-samples", type=int, default=32,
                        help="Uniform Box action candidates per proposal set")
    parser.add_argument("--continuous-policy", choices=("sampled", "actor"), default="sampled",
                        help="Continuous policy used for FB targets, DAB and rollouts (default: sampled)")
    parser.add_argument("--actor-hidden-dim", type=int, default=256,
                        help="Width of each actor hidden layer (default: 256)")
    parser.add_argument("--actor-num-layers", type=int, default=2,
                        help="Number of actor hidden layers (default: 2)")
    parser.add_argument("--actor-learning-rate", type=float,
                        help="Actor base learning rate (defaults to --learning-rate, uses the same schedule)")
    parser.add_argument("--actor-bc-coef", type=float, default=1.0,
                        help="Replay-action MSE weight for the actor (default: 1.0, 0 disables it)")
    parser.add_argument("--actor-search-steps", type=int, default=0,
                        help="Projected FB action-search steps from the actor's action (default: 0)")
    parser.add_argument("--actor-search-radius", type=float, default=0.2,
                        help="Maximum change per actuator in units of the action limit (default: 0.2)")
    parser.add_argument("--rbf-grid", type=int, default=0,
                        help="RBF centers per axis (0 uses scaled x/y directly)")
    parser.add_argument("--rbf-sigma-scale", type=float, default=1.0,
                        help="RBF width as a multiple of center spacing along the longest axis")
    parser.add_argument("--grid-size", type=int, default=50,
                        help="DAB grid cells along the longest maze axis")
    parser.add_argument("--pairs", type=int, default=1000,
                        help="Start/goal pairs sampled from free grid cells or AntMaze replay")
    parser.add_argument("--ant-states-per-cell", type=int, default=2,
                        help="Maximum replay states scored per AntMaze map cell")
    parser.add_argument("--dab-batch-size", type=int, default=8)
    parser.add_argument("--dab-proposal-sets", type=int, default=4,
                        help="Independent action proposal sets to average for DAB")
    parser.add_argument("--min-self-density", type=float, default=1e-5)
    parser.add_argument("--min-gap", type=float, default=1e-3)
    parser.add_argument("--probability-tolerance", type=float, default=0.05,
                        help="Tolerance around [0, 1] for diagnostic plausibility")
    parser.add_argument("--min-coverage", type=float, default=0.5,
                        help="Minimum fraction of numerically stable pairs required at a peak")
    parser.add_argument("--min-plausible-coverage", type=float, default=0.0,
                        help="Minimum fraction of plausible pairs required at a peak")
    parser.add_argument("--k", type=int, default=5,
                        help="Local maximum neighborhood radius in grid cells")
    add_peak_threshold_arguments(parser)
    add_option_arguments(parser.add_argument_group("DAB option evaluation"))
    args = parser.parse_args(expand_json_configs(parser, sys.argv[1:] if argv is None else argv))
    args.dataset_dir = args.dataset_dir.expanduser()
    if args.dataset in ANTMAZE_DATASETS and args.rbf_grid:
        parser.error("AntMaze uses full-state observations and requires --rbf-grid=0")
    if args.dataset in POINTMAZE_DATASETS and args.checkpoint and args.dataset_path:
        parser.error("--dataset-path and --checkpoint are mutually exclusive for PointMaze")
    if args.option_starts < 0 or args.option_step_limit < 1 or not 0 <= args.option_epsilon <= 1:
        parser.error("Option starts must be nonnegative, step limit positive, and epsilon in [0, 1]")
    if min(args.updates, args.target_update_interval, args.batch_size, args.embed_dim, args.hidden_dim,
           args.pairs, args.ant_states_per_cell, args.dab_batch_size, args.dab_proposal_sets, args.k) < 1:
        parser.error("Update, batch, network dimension, pair, proposal set, and neighborhood counts must be positive")
    if not 0 <= args.lr_warmup_steps < args.updates:
        parser.error("Learning rate warmup must be nonnegative and shorter than --updates")
    if args.checkpoint_interval < 0:
        parser.error("Checkpoint interval must be nonnegative")
    if not 0 <= args.lr_end_factor <= 1:
        parser.error("Learning rate end factor must be in [0, 1]")
    if min(args.actor_hidden_dim, args.actor_num_layers) < 1:
        parser.error("Actor width and layer count must be positive")
    if args.actor_learning_rate is not None and (
        not np.isfinite(args.actor_learning_rate) or args.actor_learning_rate <= 0
    ):
        parser.error("Actor learning rate must be finite and positive")
    if not np.isfinite(args.actor_bc_coef) or args.actor_bc_coef < 0:
        parser.error("Actor behavior cloning weight must be finite and nonnegative")
    if args.actor_search_steps < 0 or (args.actor_search_steps and args.continuous_policy != "actor"):
        parser.error("Actor search steps must be nonnegative and require --continuous-policy=actor when enabled")
    if not 0 < args.actor_search_radius <= 2:
        parser.error("Actor search radius must be in (0, 2]")
    if args.num_layers < 0 or args.continuous_action_samples < 2:
        parser.error("Layer count must be nonnegative and action candidates must number at least 2")
    if args.grid_size < 2 or args.rbf_grid < 0 or args.rbf_grid == 1:
        parser.error("Grid size must be at least 2 and RBF grid must be 0 or at least 2")
    if not (0 <= args.seed < 2**32 and 0 < args.discount < 1 and 0 <= args.min_coverage <= 1):
        parser.error("Seed must be uint32, discount in (0, 1), and minimum coverage in [0, 1]")
    if not 0 <= args.min_plausible_coverage <= 1:
        parser.error("--min-plausible-coverage must be in [0, 1]")
    if not (0 <= args.zero_z_p <= 1 and 0 <= args.polyak_coef <= 1
            and 0 <= args.adam_beta1 < 1 and 0 <= args.adam_beta2 < 1):
        parser.error("Zero-task probability and Polyak coefficient must be in [0, 1], Adam betas in [0, 1)")
    for name in ("temperature", "learning_rate", "adam_eps", "max_grad_norm", "cauchy_scale", "rbf_sigma_scale"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("reg_coef", "min_self_density", "min_gap", "probability_tolerance"):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    return args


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


def cached_dataset_path(dataset, directory, base_url):
    path = directory / f"{dataset}.npz"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        url = f"{base_url}/{path.name}"
        print(f"Downloading {url}", flush=True)
        # Close the download before renaming it into the cache on Windows.
        with TemporaryDirectory(dir=directory) as temporary:
            download = Path(temporary) / path.name
            urlretrieve(url, download)
            download.replace(path)
    return path


def validate_dataset(dataset, obs_dim, action_dim, action_limit):
    obs, next_obs, actions = (dataset[key] for key in ("observations", "next_observations", "actions"))
    if obs.ndim != 2 or obs.shape[1] != obs_dim or next_obs.shape != obs.shape:
        raise ValueError(f"Expected aligned observations with {obs_dim} components")
    if actions.shape != (len(obs), action_dim):
        raise ValueError(f"Expected aligned actions with {action_dim} components")
    if not len(obs) or not all(np.isfinite(array).all() for array in (obs, next_obs, actions)):
        raise ValueError("Expected a nonempty dataset of finite transitions")
    if np.any(np.abs(actions) > action_limit + 1e-6):
        raise ValueError("Dataset actions exceed the maze action bounds")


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


def train(args, dataset, action_limit, origin, scale, bounds, metadata):
    obs, next_obs, actions = (dataset[key] for key in ("observations", "next_observations", "actions"))
    antmaze = args.dataset in ANTMAZE_DATASETS
    capacity = len(obs) if args.buffer_size == "dataset" else args.buffer_size
    if antmaze:
        proprioception = obs[-capacity:, 2:]
        metadata = dict(
            metadata, proprioception_mean=proprioception.mean(axis=0, dtype=np.float64).tolist(),
            proprioception_scale=np.maximum(proprioception.std(axis=0, dtype=np.float64), 1e-3).tolist(),
        )

    featuriser = None
    if args.rbf_grid:
        x_bounds, y_bounds = ((np.asarray(bounds) - origin) / scale).T.tolist()
        sigma = args.rbf_sigma_scale * max(np.ptp(x_bounds), np.ptp(y_bounds)) / (args.rbf_grid - 1)
        featuriser = RadialBasisFunction2D(x_bounds, y_bounds, args.rbf_grid, sigma, device=args.device)
    learner = OGBenchMazeFB(
        obs_dim=obs.shape[1], n_actions=None, embed_dim=args.embed_dim, action_space="continuous",
        action_dim=actions.shape[1],
        action_limit=action_limit, continuous_action_samples=args.continuous_action_samples,
        device=args.device, buffer_device=args.buffer_device,
        buffer_size=capacity,
        seed=args.seed, batch_size=args.batch_size, hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        learning_rate=args.learning_rate, adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2,
        lr_schedule=args.lr_schedule, lr_warmup_steps=args.lr_warmup_steps, lr_end_factor=args.lr_end_factor,
        lr_schedule_steps=args.updates if args.lr_schedule == "cosine" else None,
        adam_eps=args.adam_eps, max_grad_norm=args.max_grad_norm, polyak_coef=args.polyak_coef,
        discount_factor=args.discount, temperature=args.temperature,
        reg_coef=args.reg_coef, b_regularization=args.b_regularization,
        z_sampling=args.z_sampling, cauchy_scale=args.cauchy_scale, zero_z_p=args.zero_z_p,
        goal_terminated=False, featuriser=featuriser, activation=args.activation,
        continuous_policy=args.continuous_policy, actor_hidden_dim=args.actor_hidden_dim,
        actor_num_layers=args.actor_num_layers, actor_learning_rate=args.actor_learning_rate,
        actor_bc_coef=args.actor_bc_coef, actor_search_steps=args.actor_search_steps,
        actor_search_radius=args.actor_search_radius,
    )
    # OGBench's loader discards the dummy transition at each episode boundary.
    # Use a continuing FB target so every density term follows the same policy.
    learner.buffer.add_batch({
        "obs": normalize_ant_observations(obs[-capacity:], metadata) if antmaze else (obs - origin) / scale,
        "obs_next": (normalize_ant_observations(next_obs[-capacity:], metadata)
                     if antmaze else (next_obs - origin) / scale),
        "action": actions[-capacity:] if antmaze else actions,
    })
    print(f"Training FB on {learner.buffer.size:,} {args.dataset} transitions", flush=True)
    learner.environment_config = dict(metadata, action_proposals="actor" if learner.use_actor else "uniform_box")
    losses = np.empty(args.updates, dtype=np.float32)
    end = 0
    next_target = args.target_update_interval
    next_checkpoint = args.checkpoint_interval or args.updates
    while end < args.updates:
        start = end
        end = min(next_target, next_checkpoint, args.updates)
        batch_losses = np.asarray(learner.update_networks(end - start))
        if not np.isfinite(batch_losses).all():
            raise FloatingPointError(f"Nonfinite FB training loss at updates {start + 1}–{end}")
        losses[start:end] = batch_losses
        if end == next_target or end == args.updates:
            learner.soft_update_target_networks()
            next_target += args.target_update_interval
        if end == next_checkpoint and end < args.updates:
            path = args.output_dir / f"fb_checkpoint_step_{end:07d}.pkl"
            save_checkpoint(learner, path)
            print(f"Saved FB checkpoint at {end:,} updates to {path}", flush=True)
            next_checkpoint += args.checkpoint_interval
        if end % 1000 == 0 or end == args.updates:
            print(f"FB updates {end:,}/{args.updates:,}, loss {losses[max(0, end - 1000):end].mean():.5f}",
                  flush=True)
    save_checkpoint(learner, args.output_dir / "fb_checkpoint.pkl")
    np.save(args.output_dir / "training_losses.npy", losses)
    return learner


def plot_bottlenecks(path, dataset, k, min_coverage, x, y, free, dab, coverage, peaks):
    wall_color, masked_color = "#28313b", "#d6e2ec"
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.set(aspect="equal", xlabel="OGBench x", ylabel="OGBench y",
           title=f"{dataset}\nDAB and ranked peaks (k={k})")
    ax.pcolormesh(x, y, free, cmap=ListedColormap([wall_color, masked_color]),
                  shading="nearest", vmin=0, vmax=1)

    visible = free & (coverage >= min_coverage)
    score = ax.pcolormesh(x, y, np.where(visible, dab, np.nan), cmap="viridis", shading="nearest")
    fig.colorbar(score, ax=ax, label="Mean clipped first-hit estimate")
    if np.any(free & (~visible | ~np.isfinite(dab))):
        ax.legend(handles=[
            Patch(color=wall_color, label="Wall or clearance"),
            Patch(color=masked_color, label="Floor without a displayed score"),
        ], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)

    for rank, (row, col) in enumerate(peaks, start=1):
        px, py = x[row, col], y[row, col]
        ax.scatter(px, py, s=42, facecolors="none", edgecolors="white", linewidths=2.2, zorder=3)
        ax.scatter(px, py, s=42, facecolors="none", edgecolors="#c11f39", linewidths=1.0, zorder=4)
        ax.annotate(str(rank), (px, py), xytext=(5, 5), textcoords="offset points",
                    fontsize=9, fontweight="bold", zorder=5,
                    path_effects=[withStroke(linewidth=3, foreground="white")])
    fig.savefig(path, dpi=180)
    plt.close(fig)


def sample_pairs(rng, size, pairs):
    starts = rng.integers(size, size=pairs)
    goals = rng.integers(size - 1, size=pairs)
    goals += goals >= starts
    return starts, goals


def plot_successor_measures(path, x, y, free, measures, starts, goals, cells):
    """Plot the learned successor density from a start under each goal policy."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), layout="constrained")
    fig.suptitle("Learned successor density relative to the state reference")
    for ax, measure, start, goal in zip(axes.flat, measures, starts, goals):
        # AntMaze can have several sampled full states at the same xy cell.
        finite = np.isfinite(measure)
        counts = np.bincount(cells[finite], minlength=free.size)
        sums = np.bincount(cells[finite], weights=measure[finite], minlength=free.size)
        grid = np.divide(sums, counts, out=np.full(free.size, np.nan), where=counts > 0)
        ax.pcolormesh(x, y, free, cmap=ListedColormap(["#28313b", "#d6e2ec"]),
                      shading="nearest", vmin=0, vmax=1)
        image = ax.pcolormesh(x, y, grid.reshape(free.shape), cmap="viridis", shading="nearest")
        fig.colorbar(image, ax=ax, shrink=0.72)
        ax.scatter(*start, s=36, color="white", edgecolors="black", zorder=3)
        ax.scatter(*goal, s=85, marker="*", color="#f04b41", edgecolors="white", zorder=4)
        ax.set(aspect="equal", xlabel="OGBench x", ylabel="OGBench y")
    for ax in list(axes.flat)[len(measures):]:
        ax.set_visible(False)
    fig.supxlabel("White circle = start    Red star = goal    Color = learned successor density")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def sample_ant_states(observations, x, y, free, rng, per_cell, pairs):
    # Keep only replay positions that fall inside a free projection cell.
    dx, dy = x[0, 1] - x[0, 0], y[1, 0] - y[0, 0]
    col = np.floor((observations[:, 0] - (x[0, 0] - dx / 2)) / dx).astype(np.intp)
    row = np.floor((observations[:, 1] - (y[0, 0] - dy / 2)) / dy).astype(np.intp)
    indices = np.flatnonzero((0 <= row) & (row < x.shape[0]) & (0 <= col) & (col < x.shape[1]))
    indices = indices[free[row[indices], col[indices]]]
    if len(indices) < 2:
        raise ValueError("AntMaze DAB requires at least two replay states in free grid cells")
    starts, goals = sample_pairs(rng, len(indices), pairs)

    # Shuffle before grouping so the first few rows of each cell form a
    # seeded sample without replacement even in a large replay dataset.
    shuffled = rng.permutation(indices)
    cells = row[shuffled] * x.shape[1] + col[shuffled]
    order = np.argsort(cells, kind="stable")
    cells = cells[order]
    offsets = np.arange(len(cells))
    first_in_cell = np.r_[True, cells[1:] != cells[:-1]]
    keep = offsets - np.maximum.accumulate(np.where(first_in_cell, offsets, 0)) < per_cell
    return shuffled[order[keep]], cells[keep], indices[starts], indices[goals]


def project_ant_hits(hits, cells, shape):
    size = np.prod(shape)
    counts = np.bincount(cells, minlength=size)
    stable_counts = np.bincount(cells, weights=hits["stable_mask"].sum(axis=0), minlength=size)
    plausible_counts = np.bincount(cells, weights=hits["plausible_mask"].sum(axis=0), minlength=size)
    score_sums = np.bincount(cells, weights=np.nansum(np.clip(hits["stable"], 0, 1), axis=0), minlength=size)
    trials = counts * hits["stable_mask"].shape[0]

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.full(size, np.nan), where=denominator > 0).reshape(shape)

    return divide(score_sums, stable_counts), divide(stable_counts, trials), divide(plausible_counts, trials), counts


def analyze(args, learner, x, y, free, origin, scale, observations=None):
    rng = np.random.default_rng(args.seed)
    sampling = {}
    if observations is None:
        xy = np.column_stack((x[free], y[free]))
        if len(xy) < 2:
            raise ValueError("Fewer than two free grid points. Increase --grid-size.")
        states = jax.device_put(((xy - origin) / scale).astype(np.float32), learner.device)
        starts, goals = sample_pairs(rng, len(xy), args.pairs)
        u, v = states[starts], states[goals]
    else:
        xy = observations[:, :2]
        candidates, cells, starts, goals = sample_ant_states(
            observations, x, y, free, rng, args.ant_states_per_cell, args.pairs,
        )
        metadata = learner.environment_config
        states, u, v = (
            jax.device_put(normalize_ant_observations(observations[indices], metadata), learner.device)
            for indices in (candidates, starts, goals)
        )
        sampling.update(candidate_indices=candidates, candidate_cells=cells,
                        start_indices=starts, goal_indices=goals)
    densities = compute_density_terms(
        learner, states, learner.embed_B(states), u, v, learner.embed_B(v),
        "actor" if learner.use_actor else "softmax", learner.temperature, args.dab_batch_size, seed=args.seed,
        proposal_sets=args.dab_proposal_sets,
    )
    hits = evaluate_first_hitting(
        densities, min_self_density=args.min_self_density, min_gap=args.min_gap,
        tolerance=args.probability_tolerance,
    )
    if observations is None:
        dab = np.full(x.shape, np.nan)
        dab[free] = nanmean_no_warning(np.clip(hits["stable"], 0, 1))
        coverage = np.full(x.shape, np.nan)
        coverage[free] = hits["stable_mask"].mean(axis=0)
        plausible_coverage = np.full(x.shape, np.nan)
        plausible_coverage[free] = hits["plausible_mask"].mean(axis=0)
    else:
        dab, coverage, plausible_coverage, counts = project_ant_hits(hits, cells, x.shape)
        sampling["candidate_counts"] = counts.reshape(x.shape)
    eligible = free & (coverage >= args.min_coverage) & (plausible_coverage >= args.min_plausible_coverage)
    peaks = find_local_maxima(
        dab, eligible, k=args.k, peak_tolerance=args.peak_tolerance, peak_margin=args.peak_margin,
    )
    peaks.sort(key=lambda rc: dab[rc], reverse=True)

    output = args.output_dir
    np.savez_compressed(
        output / "first_hitting_results.npz",
        X=x, Y=y, valid_mask=free.ravel(), mean_clipped=dab[free],
        coverage=coverage, plausible_coverage=plausible_coverage,
        starts=xy[starts], goals=xy[goals], maxima=np.asarray(peaks, dtype=int).reshape(-1, 2),
        **sampling,
    )
    with (output / f"bottlenecks_k{args.k}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rank", "row", "col", "x", "y", "dab", "stable_coverage", "plausible_coverage"))
        for rank, (row, col) in enumerate(peaks, start=1):
            index = row, col
            writer.writerow((rank, row, col, x[index], y[index], dab[index],
                             coverage[index], plausible_coverage[index]))
    plot_bottlenecks(output / f"bottlenecks_k{args.k}.png", args.dataset, args.k, args.min_coverage,
                     x, y, free, dab, coverage, peaks)
    examples = np.linspace(0, len(starts) - 1, min(8, len(starts)), dtype=int)
    cells = np.flatnonzero(free) if observations is None else sampling["candidate_cells"]
    plot_successor_measures(output / "successor_measure_examples.png", x, y, free,
                            densities[0][examples], xy[starts[examples]], xy[goals[examples]], cells)
    print(f"Found {len(peaks)} peaks at k={args.k}. Mean stable pair coverage: {np.nanmean(coverage[free]):.1%}",
          flush=True)


def main():
    args = arguments()
    try:
        import ogbench
        from ogbench.utils import DATASET_URL, load_dataset
    except ModuleNotFoundError as error:
        if error.name != "ogbench":
            raise
        raise SystemExit("Install OGBench in the project environment with: python -m pip install ogbench") from error

    antmaze = args.dataset in ANTMAZE_DATASETS
    env = ogbench.make_env_and_datasets(args.dataset, env_only=True, render_mode=None)
    try:
        x, y, free, origin, scale, bounds = maze_geometry(env.unwrapped, args.grid_size, pointmaze=not antmaze)
        low, high = env.action_space.low, env.action_space.high
        if high.ndim != 1 or not high.size or not np.all(high == high[0]) or not np.all(low == -high):
            raise ValueError("Expected a symmetric action Box with the same bounds on every axis")
        (obs_dim,) = env.observation_space.shape
        action_dim = high.size
        action_limit = float(high[0])
    finally:
        env.close()

    metadata = {
        "dataset": args.dataset, "observation_origin": origin.tolist(), "observation_scale": scale,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise SystemExit(f"Output directory must be empty: {args.output_dir}")
    dataset = None
    if antmaze or not args.checkpoint:
        path = args.dataset_path or cached_dataset_path(args.dataset, args.dataset_dir, DATASET_URL)
        dataset = load_dataset(str(path))
        validate_dataset(dataset, obs_dim, action_dim, action_limit)
    if args.checkpoint:
        learner = OGBenchMazeFB.from_checkpoint(args.checkpoint, device=args.device)
        saved = learner.environment_config or {}
        if (any(saved.get(key) != value for key, value in metadata.items()) or not learner.continuous
                or saved.get("action_proposals") != ("actor" if learner.use_actor else "uniform_box")
                or not learner.continuous_action_box
                or learner.action_limit != action_limit or learner.action_dim != action_dim
                or learner.config["obs_dim"] != obs_dim):
            raise ValueError("Checkpoint must come from this OGBench maze pipeline and match --dataset")
        if antmaze:
            mean = np.asarray(saved.get("proprioception_mean"), dtype=float)
            std = np.asarray(saved.get("proprioception_scale"), dtype=float)
            if (mean.shape != (obs_dim - 2,) or std.shape != mean.shape or not np.isfinite(mean).all()
                    or not np.isfinite(std).all() or np.any(std <= 0)):
                raise ValueError("AntMaze checkpoint is missing valid observation normalization")
    else:
        learner = train(args, dataset, action_limit, origin, scale, bounds, metadata)
    features = "normalized_full_state" if antmaze else (
        "rbf" if isinstance(learner.featuriser, RadialBasisFunction2D) else "scaled_xy"
    )
    settings = {
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "environment": learner.environment_config, "learner": learner.config, "features": features,
    }
    (args.output_dir / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    with jax.default_device(learner.device):
        observations = dataset["observations"] if antmaze else None
        analyze(args, learner, x, y, free, origin, scale, observations)
        if args.option_starts:
            def normalize(states):
                if antmaze:
                    return normalize_ant_observations(states, learner.environment_config)
                return ((states - origin) / scale).astype(np.float32)

            evaluate_options(args, learner, observations, normalize)
    print(f"Saved results in {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
