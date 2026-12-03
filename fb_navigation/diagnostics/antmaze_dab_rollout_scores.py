"""Compare discounted first hits using one saved set of AntMaze rollouts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D

from choose_bottlenecks import find_local_maxima


DISCOUNTS = (0.99, 0.995)


def discounted_first_hits(first_hit_steps, goal_first_hit_steps, start_cells, goal_cells, support, horizon):
    """Score the same before-goal events at both discounts, including misses as zeros."""
    first = np.asarray(first_hit_steps)
    goal = np.asarray(goal_first_hit_steps)
    support = np.asarray(support, dtype=bool)
    if first.ndim != 3 or goal.shape != first.shape[:2] or first.shape[2] != support.size:
        raise ValueError("First-hit arrays must match the rollout and grid dimensions")
    if not all(np.shape(cells) == (first.shape[1],) for cells in (start_cells, goal_cells)):
        raise ValueError("Expected one start and goal cell per pair")
    if np.any(start_cells == goal_cells):
        raise ValueError("Start and goal cells must differ for every pair")
    if (
        not first.shape[0] or not first.shape[1] or horizon < 1
        or (first < -1).any() or (goal < -1).any()
        or (first > horizon).any() or (goal > horizon).any()
    ):
        raise ValueError("Expected nonempty rollouts with first entries from -1 through the horizon")
    if (
        (start_cells < 0).any() or (goal_cells < 0).any()
        or (start_cells >= support.size).any() or (goal_cells >= support.size).any()
    ):
        raise ValueError("Start and goal indices must refer to cells in the grid")

    cell_indices = np.arange(support.size)[None, :]
    eligible_pairs = support.ravel()[None, :] & (cell_indices != np.asarray(start_cells)[:, None])
    eligible_pairs &= cell_indices != np.asarray(goal_cells)[:, None]
    eligible_counts = eligible_pairs.sum(axis=0) * first.shape[0]
    before_goal = (goal[:, :, None] == -1) | (first < goal[:, :, None])
    hits = eligible_pairs[None] & (first > 0) & before_goal
    times = np.maximum(first, 0)
    scores = {}
    for gamma in DISCOUNTS:
        per_step = np.power(gamma, np.arange(horizon + 1))
        totals = np.where(hits, per_step[times], 0).sum(axis=(0, 1))
        scores[gamma] = np.divide(
            totals, eligible_counts, where=eligible_counts > 0, out=np.zeros_like(totals),
        ).reshape(support.shape)
    return scores, hits, eligible_counts.reshape(support.shape)


def describe_cell(cell, x, y, first_hit_steps, hits, eligible_counts):
    flat = np.ravel_multi_index(cell, x.shape)
    hit_times = first_hit_steps[..., flat][hits[..., flat]]
    return {
        "row": int(cell[0]), "col": int(cell[1]), "x": float(x[cell]), "y": float(y[cell]),
        "hits_before_goal": int(len(hit_times)), "eligible_rollouts": int(eligible_counts[cell]),
        "median_hit_step": float(np.median(hit_times)) if len(hit_times) else None,
    }


def compare_learned_peaks(learned, x, y, scores, peaks, radius, first, hits, eligible_counts):
    rows = []
    for rank, point in enumerate(learned, 1):
        cell = tuple(point)
        record = describe_cell(cell, x, y, first, hits, eligible_counts)
        record.update(learned_rank=rank, at_discount={})
        for gamma, grid in scores.items():
            nearby = []
            for peak_rank, peak in enumerate(peaks[gamma], 1):
                distance = float(np.hypot(x[peak] - x[cell], y[peak] - y[cell]))
                if distance <= radius:
                    nearby.append(dict(rank=peak_rank, x=float(x[peak]), y=float(y[peak]),
                                       dab=float(grid[peak]), distance=distance))
            record["at_discount"][str(gamma)] = dict(
                dab=float(grid[cell]), exact_empirical_peak=cell in peaks[gamma],
                nearby_empirical_peaks=nearby,
            )
        record["dab_increase"] = float(scores[DISCOUNTS[1]][cell] - scores[DISCOUNTS[0]][cell])
        rows.append(record)
    return rows


def plot_comparison(path, x, y, free, scores, peaks, corners, k, rollout_count):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), layout="constrained")
    walls = ListedColormap(["#243242", "#e3e9ef"])
    scale = Normalize(0, max(1e-6, np.nanmax(scores[DISCOUNTS[1]])))
    for ax in axes:
        ax.pcolormesh(x, y, free, cmap=walls, vmin=0, vmax=1, shading="nearest")
        ax.set(aspect="equal", xlabel="OGBench x", ylabel="OGBench y")
        for corner in corners:
            ax.scatter(corner["x"], corner["y"], marker="s", s=55, facecolors="none",
                       edgecolors="#fc9ed0", linewidth=1.5, zorder=4)
            ax.annotate(f'L{corner["learned_rank"]}', (corner["x"], corner["y"]),
                        xytext=(-15, -12), textcoords="offset points", color="#fc9ed0",
                        fontsize=8, fontweight="bold")
    for ax, gamma in zip(axes[:2], DISCOUNTS, strict=True):
        surface = ax.pcolormesh(x, y, scores[gamma], cmap="viridis", norm=scale, shading="nearest")
        for rank, cell in enumerate(peaks[gamma], 1):
            xy = x[cell], y[cell]
            ax.scatter(*xy, s=25, facecolors="#fff4b0", edgecolors="#1c2b39", linewidth=0.9)
            ax.annotate(str(rank), xy, xytext=(4, 3), textcoords="offset points", color="white",
                        fontsize=8, fontweight="bold")
        count = len(peaks[gamma])
        label = "peak" if count == 1 else "peaks"
        ax.set_title(f"γ = {gamma}  |  {count} {label}")
    fig.colorbar(surface, ax=axes[:2], shrink=0.73, label="Mean discounted first hit before goal")
    change = scores[DISCOUNTS[1]] - scores[DISCOUNTS[0]]
    difference = axes[2].pcolormesh(
        x, y, change, cmap="magma", vmin=0, vmax=max(1e-6, np.nanmax(change)), shading="nearest",
    )
    axes[2].set_title("Increase at γ = 0.995")
    fig.colorbar(difference, ax=axes[2], shrink=0.73, label="Difference in DAB")
    fig.suptitle("AntMaze Medium | Paired MuJoCo discount comparison", fontsize=18, fontweight="bold")
    legend = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="#fff4b0",
               markeredgecolor="#1c2b39", label=f"Empirical peak, k={k}"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor="none",
               markeredgecolor="#ce4497", label="Learned corner peak"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False,
               title=f"The same {rollout_count:,} policy rollouts at both discounts")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run(args):
    with np.load(args.rollouts, allow_pickle=False) as archive:
        x, y, free, support, first, goal, starts, goals, learned = (
            archive[key] for key in (
                "X", "Y", "free", "scored_cell_mask", "first_hit_steps", "goal_first_hit_steps",
                "start_cells", "goal_cells", "learned_maxima",
            )
        )
    if not x.shape == y.shape == free.shape == support.shape:
        raise ValueError("Grid coordinates, free cells and learned support must have the same shape")
    free = free.astype(bool, copy=False)
    scores, hits, eligible_counts = discounted_first_hits(first, goal, starts, goals, support & free, args.horizon)
    scores = {gamma: np.where(free, grid, np.nan) for gamma, grid in scores.items()}
    peak_support = (eligible_counts > 0) & free
    peaks = {
        gamma: sorted(find_local_maxima(grid, peak_support & (grid > 0), k=args.k),
                      key=lambda cell: grid[cell], reverse=True)
        for gamma, grid in scores.items()
    }
    peak_rows = [
        dict(gamma=gamma, rank=rank, **describe_cell(cell, x, y, first, hits, eligible_counts),
             dab=float(scores[gamma][cell]))
        for gamma, cells in peaks.items() for rank, cell in enumerate(cells, 1)
    ]
    learned_rows = compare_learned_peaks(
        learned, x, y, scores, peaks, args.corner_radius, first, hits, eligible_counts,
    )
    corners = [row for row in learned_rows if row["learned_rank"] in (4, 5)]
    info = dict(
        rollouts_file=str(args.rollouts), repeats=first.shape[0], pairs=first.shape[1],
        rollout_count=goal.size, goal_reached_rollouts=int(np.count_nonzero(goal >= 0)), horizon=args.horizon,
        grid_shape=list(x.shape), peak_radius_in_cells=args.k, corner_radius=args.corner_radius,
        scored_cells=int(peak_support.sum()),
        empirical_peaks={str(gamma): [row for row in peak_rows if row["gamma"] == gamma] for gamma in DISCOUNTS},
        learned_peaks=learned_rows, corners=corners,
        method=("For each candidate, average gamma raised to the first positive entry step over eligible rollouts. "
                "Only visits strictly before the goal's first cell entry count. Goal misses can contribute visits "
                "before the horizon. The sampled start and goal cells are excluded for each pair. Free cells "
                "without learned replay support are zero-filled and excluded from peak detection."),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "peaks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("gamma", "rank", "row", "col", "x", "y", "hits_before_goal",
                                "eligible_rollouts", "median_hit_step", "dab"),
        )
        writer.writeheader()
        writer.writerows(peak_rows)
    np.savez_compressed(
        args.output_dir / "discount_comparison.npz", X=x, Y=y, free=free, scored_cell_mask=peak_support,
        discounts=np.asarray(DISCOUNTS), cell_dab=np.stack(list(scores.values())),
        peaks_gamma099=np.asarray(peaks[DISCOUNTS[0]], dtype=np.intp).reshape(-1, 2),
        peaks_gamma0995=np.asarray(peaks[DISCOUNTS[1]], dtype=np.intp).reshape(-1, 2),
        hits_before_goal=hits.sum(axis=(0, 1)).reshape(free.shape), eligible_rollouts=eligible_counts,
    )
    (args.output_dir / "discount_comparison.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plot_comparison(args.output_dir / "discount_comparison.png", x, y, free, scores, peaks, corners, args.k, goal.size)
    print(json.dumps(info, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=1000)
    parser.add_argument("--corner-radius", type=float, default=2.0)
    args = parser.parse_args(argv)
    if args.k < 1 or args.horizon < 1 or not np.isfinite(args.corner_radius) or args.corner_radius < 0:
        parser.error("Radius must be finite and nonnegative, and k and horizon must be positive")
    run(args)


if __name__ == "__main__":
    main()
