"""Summarize saved, matched AntMaze FB goal ablations without running training."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, SymLogNorm
from matplotlib.ticker import PercentFormatter


DEFAULT_MODES = ("full_cauchy", "xy_cauchy")
MODE_LABELS = {
    "full_cauchy": "Full-pose B / Cauchy",
    "xy_cauchy": "XY-only B / Cauchy",
    "xy_sphere": "XY-only B / fixed norm",
    "xy_mixed": "XY-only B / mixed tasks",
}
ENCODINGS = ("point", "region")
COHORTS = ("near_clear", "far_clear", "wall_detour")
ROLLOUT_METRICS = (
    "start_distance", "closest_distance", "signed_occupancy_l1", "occupancy_shape_tv",
    "predicted_mass", "negative_density_fraction", "predicted_goal_mass", "measured_goal_mass",
)


def load_completed(root, modes, allow_partial):
    roots = sorted(path for path in root.glob("seed_*") if path.is_dir()) or [root]
    runs = []
    for run in roots:
        summary_path = run / "summary.json"
        if not summary_path.is_file() and allow_partial:
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        required = [run / "matched_rollouts.csv", *(run / f"{mode}_paths.npz" for mode in modes)]
        if any(mode not in summary["models"] for mode in modes) or any(not path.is_file() for path in required):
            if allow_partial:
                continue
            raise ValueError(f"Incomplete run at {run}. Use --allow-partial to skip unfinished seeds.")
        with required[0].open(newline="", encoding="utf-8") as stream:
            rollouts = list(csv.DictReader(stream))
        trials, archives = {}, {}
        for mode, path in zip(modes, required[1:]):
            for encoding in ENCODINGS:
                rows = [row for row in rollouts if (row["mode"], row["encoding"]) == (mode, encoding)]
                trials[mode, encoding] = sorted(rows, key=lambda row: (int(row["route"]), int(row["pose"])))
            with np.load(path) as archive:
                keys = ["x", "y", "free", "candidate_cells", "starts", "goals", "cohorts"]
                keys.extend(f"{encoding}_{metric}" for encoding in ENCODINGS
                            for metric in ("predicted", "measured", "dab_raw", "dab_stable",
                                           "dab_plausible", "first_entries"))
                archives[mode] = {key: archive[key] for key in keys}
        expected = np.asarray(summary["heldout_starts"])
        if expected.ndim != 2 or not expected.size:
            raise ValueError(f"Missing matched start poses at {run}")
        goal_ids = np.repeat(summary["heldout_goals"], expected.shape[1])
        for mode in modes:
            common = archives[modes[0]]
            for key in ("x", "y", "free", "candidate_cells", "starts", "goals", "cohorts"):
                if not np.array_equal(archives[mode][key], common[key]):
                    raise ValueError(f"Unmatched {key} for {mode} in {run}")
            for encoding in ENCODINGS:
                rows = trials[mode, encoding]
                if (not np.array_equal([int(row["start_id"]) for row in rows], expected.ravel())
                        or not np.array_equal([int(row["goal_id"]) for row in rows], goal_ids)
                        or not np.array_equal([row["cohort"] for row in rows], common["cohorts"].ravel())):
                    raise ValueError(f"Unmatched trial rows for {mode}/{encoding} in {run}")
        runs.append((summary, trials, archives))
    if not runs:
        raise ValueError(f"No seeds with all requested modes complete under {root}")
    for summary, _, _ in runs[1:]:
        for key in ("heldout_starts", "heldout_goals", "updates", "horizon"):
            if summary[key] != runs[0][0][key]:
                raise ValueError(f"Unmatched {key} across completed seeds")
    return sorted(runs, key=lambda run: run[0]["seed"])


def cohort_data(run, modes, mode, encoding, cohort):
    summary, trials, archives = run
    archive = archives[mode]
    eligible = np.ones(archive["cohorts"].size, dtype=bool)
    if cohort != "all":
        eligible = archive["cohorts"].ravel() == cohort
    rows = [row for row, include in zip(trials[mode, encoding], eligible) if include]
    common = np.logical_and.reduce([archives[name][f"{encoding}_dab_stable"][eligible] for name in modes])
    measured_mass = archive[f"{encoding}_measured"][eligible].sum(axis=(1, 2))
    modeled_mass = archive[f"{encoding}_predicted"][eligible].sum(axis=(1, 2))
    return dict(
        seed=np.full(len(rows), summary["seed"]),
        horizon=np.full(len(rows), summary["horizon"]),
        first_hit_step=np.array([int(row["first_hit_step"]) for row in rows]),
        measured_grid_mass=measured_mass,
        predicted_grid_mass=modeled_mass,
        **{name: np.array([float(row[name]) for row in rows]) for name in ROLLOUT_METRICS},
        dab_raw=archive[f"{encoding}_dab_raw"][eligible].ravel(),
        dab_stable=archive[f"{encoding}_dab_stable"][eligible].ravel(),
        dab_plausible=archive[f"{encoding}_dab_plausible"][eligible].ravel(),
        dab_common=common.ravel(),
        dab_observed=archive[f"{encoding}_first_entries"][eligible].ravel(),
    )


def mean_on(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def summarize(data, seed, mode, encoding, cohort):
    trials = len(data["first_hit_step"])
    row = dict(seed=seed, mode=mode, encoding=encoding, cohort=cohort, trials=trials)
    for limit in (250, 500):
        hits = (data["first_hit_step"] >= 0) & (data["first_hit_step"] <= limit)
        sufficient = (data["horizon"] >= limit).all()
        row[f"hits_{limit}"] = int(hits.sum()) if sufficient else None
        row[f"success_{limit}"] = float(hits.mean()) if sufficient else None
    row.update({f"mean_{name}": float(data[name].mean()) for name in ROLLOUT_METRICS})
    row["mean_measured_grid_mass"] = float(data["measured_grid_mass"].mean())
    row["mean_predicted_grid_mass"] = float(data["predicted_grid_mass"].mean())
    row["mean_absolute_grid_mass_error"] = float(
        np.abs(data["measured_grid_mass"] - data["predicted_grid_mass"]).mean(),
    )
    row["median_closest_distance"] = float(np.median(data["closest_distance"]))
    raw, observed = data["dab_raw"], data["dab_observed"]
    common, stable = data["dab_common"], data["dab_stable"]
    visited = observed > 0
    clipped = np.clip(raw, 0, 1)
    error = np.abs(clipped - observed)
    row.update(
        dab_pose_trials=raw.size,
        dab_stable_coverage=float(stable.mean()),
        dab_plausible_coverage=float(data["dab_plausible"].mean()),
        dab_common_stable_coverage=float(common.mean()),
        dab_common_stable_trials=int(common.sum()),
        dab_common_stable_visited_trials=int((common & visited).sum()),
        dab_observed_before_goal_fraction=float(visited.mean()),
        dab_stable_outside_unit_interval=mean_on((raw < 0) | (raw > 1), stable),
        dab_common_stable_clipped_mean=mean_on(clipped, common),
        dab_common_stable_observed_mean=mean_on(observed, common),
        dab_common_stable_raw_mae=mean_on(np.abs(raw - observed), common),
        dab_common_stable_clipped_mae=mean_on(error, common),
        dab_common_stable_clipped_mae_visited=mean_on(error, common & visited),
        dab_common_stable_clipped_mae_unvisited=mean_on(error, common & ~visited),
    )
    return row


def write_cohorts(runs, modes, output):
    rows = []
    observed_cohorts = runs[0][2][modes[0]]["cohorts"]
    cohorts = ["all", *(cohort for cohort in COHORTS if np.any(observed_cohorts == cohort))]
    for mode in modes:
        for encoding in ENCODINGS:
            for cohort in cohorts:
                parts = [cohort_data(run, modes, mode, encoding, cohort) for run in runs]
                for part in parts:
                    rows.append(summarize(part, int(part["seed"][0]), mode, encoding, cohort))
                if len(parts) > 1:
                    pooled = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
                    rows.append(summarize(pooled, "pooled", mode, encoding, cohort))
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_success(rows, modes, output):
    region = [row for row in rows if row["encoding"] == "region"]
    cohort_names = [cohort for cohort in COHORTS if any(row["cohort"] == cohort for row in region)] or ["all"]
    fig, axes = plt.subplots(1, len(cohort_names), figsize=(4.1 * len(cohort_names), 4.5),
                             layout="constrained", squeeze=False, sharey=True)
    seeds = list(dict.fromkeys(row["seed"] for row in region if row["seed"] != "pooled"))
    width = 0.7 / len(modes)
    for ax, cohort in zip(axes[0], cohort_names):
        ax.set(title=cohort.replace("_", " ").capitalize(), ylim=(0, 1.03),
               xticks=np.arange(len(seeds)), xticklabels=[str(seed) for seed in seeds], xlabel="Training seed")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        for i, mode in enumerate(modes):
            groups = [row for row in region if row["cohort"] == cohort and row["mode"] == mode
                      and row["seed"] != "pooled"]
            for row in groups:
                x = seeds.index(row["seed"]) + (i - (len(modes) - 1) / 2) * width
                color = f"C{i}"
                if row["success_500"] is not None:
                    ax.bar(x, row["success_500"], width * 0.9, color=color, alpha=0.62)
                if row["success_250"] is not None:
                    ax.scatter(x, row["success_250"], facecolors="white", edgecolors=color,
                               marker="o", s=28, zorder=3, clip_on=False)
                if row["hits_500"] is not None:
                    ax.annotate(f"{row['hits_500']}/{row['trials']}", (x, row["success_500"]),
                                xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    axes[0, 0].set_ylabel("Goal success rate")
    handles = [plt.Line2D([], [], color=f"C{i}", lw=8, alpha=0.62, label=MODE_LABELS.get(mode, mode))
               for i, mode in enumerate(modes)]
    handles.append(plt.Line2D([], [], marker="o", color="none", markerfacecolor="white",
                              markeredgecolor="0.3", label="250 steps"))
    axes[0, -1].legend(handles=handles, loc="upper right", fontsize=8)
    fig.suptitle("Region goals · bars show success by 500 steps")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_maps(run, modes, output):
    summary, trials, archives = run
    base = archives[modes[0]]
    detours = np.flatnonzero(base["cohorts"].ravel() == "wall_detour")
    pair = int(detours[0]) if detours.size else 0
    route, pose = np.unravel_index(pair, base["cohorts"].shape)
    eligible = np.logical_and.reduce([archives[mode]["region_dab_stable"][pair] for mode in modes])
    x, y, free = base["x"], base["y"], base["free"]
    cells = base["candidate_cells"]
    mass_limit = max(np.max(np.abs(archives[mode][key][pair][free])) for mode in modes
                     for key in ("region_predicted", "region_measured"))
    mass_limit = max(float(mass_limit), 0.01)
    mass_norm = SymLogNorm(linthresh=min(0.05, mass_limit / 2), vmin=-mass_limit, vmax=mass_limit)
    fig, axes = plt.subplots(len(modes), 4, figsize=(14.4, 2.7 * len(modes) + 1.4),
                             layout="constrained", squeeze=False)
    for i, mode in enumerate(modes):
        archive = archives[mode]
        proxy, observed = np.full(free.size, np.nan), np.full(free.size, np.nan)
        proxy[cells[eligible]] = np.clip(archive["region_dab_raw"][pair, eligible], 0, 1)
        observed[cells] = archive["region_first_entries"][pair]
        image_data = (archive["region_predicted"][pair], archive["region_measured"][pair],
                      proxy.reshape(free.shape), observed.reshape(free.shape))
        for j, (ax, values) in enumerate(zip(axes[i], image_data)):
            ax.pcolormesh(x, y, free, cmap=ListedColormap(["#263347", "#e0e5ea"]), shading="nearest")
            values = np.where(free, values, np.nan)
            if j < 2:
                mass_image = ax.pcolormesh(x, y, values, cmap="RdBu_r", norm=mass_norm, shading="nearest")
            else:
                hit_image = ax.pcolormesh(x, y, values, cmap="viridis", vmin=0, vmax=1, shading="nearest")
            ax.scatter(*base["starts"][route, pose], s=27, c="white", edgecolor="black", linewidth=0.7)
            ax.scatter(*base["goals"][route], s=60, marker="*", c="#f45837", edgecolor="white", linewidth=0.5)
            ax.set(aspect="equal", xticks=[], yticks=[])
        axes[i, 0].set_ylabel(MODE_LABELS.get(mode, mode))
        trial = trials[mode, "region"][pair]
        first_hit = int(trial["first_hit_step"])
        axes[i, 3].set_xlabel(f"Goal reached at {first_hit}" if first_hit >= 0 else "Goal not reached")
    for ax, title in zip(axes[0], ("Signed FB occupancy", "Measured occupancy", "Clipped DAB pose proxy",
                                   "Observed entry before goal")):
        ax.set_title(title)
    mass_ticks = [tick for tick in (-100, -10, -1, -0.1, 0, 0.1, 1, 10, 100) if abs(tick) <= mass_limit]
    fig.colorbar(mass_image, ax=axes[:, :2].ravel(), location="bottom", shrink=0.72,
                 ticks=mass_ticks, label="Discounted visits")
    fig.colorbar(hit_image, ax=axes[:, 2:].ravel(), location="bottom", shrink=0.72,
                 label="Discounted first-entry score")
    cohort = str(base["cohorts"][route, pose]).replace("_", " ")
    fig.suptitle(f"Region task · {cohort} · seed {summary['seed']} · start {trials[modes[0], 'region'][pair]['start_id']}\n"
                 f"White circle = start   Star = goal   DAB shown on {eligible.mean():.0%} shared stable cells")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Defaults to the run root")
    parser.add_argument("--modes", nargs="+", choices=MODE_LABELS, default=DEFAULT_MODES)
    parser.add_argument("--allow-partial", action="store_true", help="Skip seeds with unfinished modes")
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("modes must be distinct")
    try:
        runs = load_completed(args.run_root, args.modes, args.allow_partial)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    output = args.output_dir or args.run_root
    output.mkdir(parents=True, exist_ok=True)
    rows = write_cohorts(runs, args.modes, output / "cohort_metrics.csv")
    plot_success(rows, args.modes, output / "region_route_success.png")
    plot_maps(runs[0], args.modes, output / "region_successor_and_dab_example.png")
    print(f"Wrote metrics and figures for {len(runs)} seed(s) to {output}")


if __name__ == "__main__":
    main()
