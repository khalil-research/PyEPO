"""Detailed multi-seed plots for the TSP and CVRP benchmarks.

Run from the PyEPO root:
    .venv\\Scripts\\python.exe experiments\\plot_benchmark.py

The figures summarize the small benchmark stored under experiments/results.
They are descriptive summaries, not statistical evidence of method superiority.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
FIGURES = ROOT / "experiments" / "figures"


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _method_stats(rows, column):
    values = np.array([float(r[column]) for r in rows], dtype=float)
    return {
        "values": values,
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _draw_box_with_points(
    ax, position, values, color, width=0.62, point_seed=0
):
    ax.boxplot(
        [values],
        positions=[position],
        widths=width,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor=color, alpha=0.25, edgecolor=color),
        medianprops=dict(color=color, linewidth=2),
        whiskerprops=dict(color=color),
        capprops=dict(color=color),
    )
    rng = np.random.default_rng(point_seed + int(position * 100))
    jitter = rng.uniform(-0.16, 0.16, size=len(values))
    ax.scatter(
        np.full(len(values), position) + jitter,
        values,
        s=16,
        alpha=0.65,
        color=color,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )


def plot_tsp(rows):
    sizes = sorted({int(r["n"]) for r in rows})
    methods = [
        ("l2r_gap_pct", "L2R", "#1f77b4"),
        ("two_opt_gap_pct", "NN + 2-opt", "#ff7f0e"),
        ("nn_gap_pct", "NN", "#9467bd"),
    ]
    by_size = {
        n: [r for r in rows if int(r["n"]) == n] for n in sizes
    }
    stats = {
        n: {column: _method_stats(by_size[n], column) for column, _, _ in methods}
        for n in sizes
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    ax_mean, ax_dist, ax_seed, ax_time = axes.ravel()

    # (a) Mean gap with spread.
    x = np.arange(len(sizes))
    width = 0.25
    for idx, (column, label, color) in enumerate(methods):
        means = [stats[n][column]["mean"] for n in sizes]
        stds = [stats[n][column]["std"] for n in sizes]
        positions = x + (idx - 1) * width
        bars = ax_mean.bar(
            positions,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=label,
            color=color,
            alpha=0.88,
        )
        for bar, mean, std in zip(bars, means, stds):
            ax_mean.text(
                bar.get_x() + bar.get_width() / 2,
                mean + std + 0.25,
                f"{mean:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax_mean.set_xticks(x)
    ax_mean.set_xticklabels([f"n={n}" for n in sizes])
    ax_mean.set_ylabel("Optimality gap vs exact optimum (%)")
    ax_mean.set_title("(a) Mean gap with 1 SD error bars (20 seeds each)")
    ax_mean.grid(axis="y", alpha=0.25)
    ax_mean.legend(fontsize=8)
    ax_mean.set_ylim(
        0,
        1.3 * max(stats[n][c]["mean"] + stats[n][c]["std"]
                  for n in sizes for c, _, _ in methods) + 1.0,
    )

    # (b) Per-seed distributions of L2R vs 2-opt.
    tick_positions = []
    tick_labels = []
    for size_index, n in enumerate(sizes):
        for method_index, (label, color) in enumerate(
            [("L2R", "#1f77b4"), ("NN + 2-opt", "#ff7f0e")]
        ):
            column = "l2r_gap_pct" if label == "L2R" else "two_opt_gap_pct"
            pos = size_index * 3.0 + 1.0 + method_index
            _draw_box_with_points(
                ax_dist, pos, stats[n][column]["values"], color,
                point_seed=size_index * 10 + method_index,
            )
            tick_positions.append(pos)
            tick_labels.append(f"{label}\nn={n}")
    summary_lines = []
    for n in sizes:
        l2r = stats[n]["l2r_gap_pct"]["values"]
        two = stats[n]["two_opt_gap_pct"]["values"]
        wins = int(np.sum(l2r < two - 1e-9))
        ties = int(np.sum(np.abs(l2r - two) <= 1e-9))
        losses = int(np.sum(l2r > two + 1e-9))
        exact = int(sum(r["l2r_optimal"] == "True" for r in by_size[n]))
        summary_lines.append(
            f"n={n}: W/T/L={wins}/{ties}/{losses}, exact hits={exact}/{len(by_size[n])}"
        )
    ax_dist.text(
        0.99,
        0.97,
        "\n".join(summary_lines),
        transform=ax_dist.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9),
    )
    ax_dist.set_xticks(tick_positions)
    ax_dist.set_xticklabels(tick_labels, fontsize=8)
    ax_dist.set_ylabel("Optimality gap vs exact optimum (%)")
    ax_dist.set_title("(b) Per-seed gap distribution (L2R vs NN+2-opt)")
    ax_dist.grid(axis="y", alpha=0.25)
    top = max(
        float(np.max(stats[n][column]["values"]))
        for n in sizes
        for column in ("l2r_gap_pct", "two_opt_gap_pct")
    )
    ax_dist.set_ylim(0, top * 1.22 + 1.0)

    # (c) Per-seed L2R gap trajectories.
    for size_index, n in enumerate(sizes):
        subset = sorted(
            (int(r["seed"]), float(r["l2r_gap_pct"]))
            for r in by_size[n]
        )
        seeds = [s for s, _ in subset]
        gaps = [g for _, g in subset]
        color = "#1f77b4" if size_index == 0 else "#2ca02c"
        marker = "o" if size_index == 0 else "s"
        ax_seed.plot(
            seeds, gaps, marker=marker, markersize=5, linewidth=1.4,
            alpha=0.82, color=color, label=f"L2R, n={n}",
        )
        mean_gap = stats[n]["l2r_gap_pct"]["mean"]
        ax_seed.axhline(
            mean_gap, color=color, linestyle="--", linewidth=1,
            alpha=0.6, label=f"mean n={n}: {mean_gap:.2f}%",
        )
    demo = next(
        float(r["l2r_gap_pct"])
        for r in rows
        if int(r["n"]) == 10 and int(r["seed"]) == 7
    )
    ax_seed.scatter(
        [7], [demo], s=90, facecolors="none", edgecolors="red", zorder=5
    )
    ax_seed.annotate(
        f"demo seed=7 (n=10): {demo:.2f}%",
        xy=(7, demo),
        xytext=(8.0, demo + 1.0),
        fontsize=8,
        color="red",
        arrowprops=dict(arrowstyle="->", color="red", lw=1),
    )
    ax_seed.set_xlabel("Random seed")
    ax_seed.set_ylabel("L2R optimality gap (%)")
    ax_seed.set_title("(c) Every L2R seed (dashed = mean)")
    ax_seed.grid(alpha=0.25)
    ax_seed.legend(fontsize=7.5, loc="upper right")

    # (d) Runtime distributions (log scale).
    time_methods = [
        ("l2r_seconds", "L2R", "#1f77b4"),
        ("baseline_seconds", "NN + 2-opt", "#ff7f0e"),
        ("exact_seconds", "Exact solver", "#2ca02c"),
    ]
    time_positions = []
    time_ticks = []
    for size_index, n in enumerate(sizes):
        base = size_index * 4.0
        time_ticks.append(base + 2.0)
        for method_index, (column, label, color) in enumerate(time_methods):
            pos = base + 1.0 + method_index
            time_positions.append(pos)
            _draw_box_with_points(
                ax_time, pos, _method_stats(by_size[n], column)["values"],
                color, point_seed=size_index * 20 + method_index,
            )
    for label, color in [(label, color) for _, label, color in time_methods]:
        ax_time.scatter([], [], color=color, label=label, s=12)
    ax_time.set_yscale("log")
    ax_time.set_xticks(time_ticks)
    ax_time.set_xticklabels([f"n={n}" for n in sizes])
    ax_time.set_ylabel("Solve time per seed (seconds, log scale)")
    ax_time.set_title("(d) Solve time distribution by scale (box + seeds)")
    ax_time.grid(axis="y", alpha=0.25, which="both")
    ax_time.legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "TSP benchmark (20 seeds per scale): L2R vs exact optimum and baselines",
        fontsize=13,
    )
    fig.tight_layout()
    output = FIGURES / "fig_tsp_benchmark.png"
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"Saved {output}")


def plot_cvrp(rows):
    rows = sorted(rows, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in rows]
    baseline = np.array([float(r["baseline_obj"]) for r in rows])
    l2r = np.array([float(r["l2r_obj"]) for r in rows])
    diffs = np.array([float(r["l2r_gap_vs_baseline_pct"]) for r in rows])
    times = np.array([float(r["l2r_seconds"]) for r in rows])
    route_counts = [int(r["l2r_route_count"]) for r in rows]
    num_vehicle = int(rows[0]["num_vehicle"])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    ax_obj, ax_rel, ax_scatter, ax_time = axes.ravel()
    x = np.arange(len(seeds))

    # (a) Objective by seed.
    width = 0.38
    ax_obj.bar(
        x - width / 2, baseline, width, label="NN + 2-opt baseline",
        color="#ff7f0e", alpha=0.88,
    )
    for idx, value in enumerate(l2r):
        ax_obj.bar(
            idx + width / 2, value, width,
            label="L2R" if idx == 0 else None,
            color="#1f77b4", alpha=0.88,
        )
    ax_obj.set_xticks(x)
    ax_obj.set_xticklabels([str(s) for s in seeds])
    ax_obj.set_xlabel("Random seed")
    ax_obj.set_ylabel("CVRP objective (lower is better)")
    ax_obj.set_title("(a) Objective by seed (10 seeds)")
    ax_obj.grid(axis="y", alpha=0.25)
    ymax = float(max(baseline.max(), l2r.max()))
    ax_obj.set_ylim(0, ymax * 1.22)
    for idx, value in enumerate(l2r):
        ax_obj.text(
            idx + width / 2, value + 0.08, f"{value:.2f}",
            ha="center", va="bottom", fontsize=7,
        )
    ax_obj.legend(fontsize=8)

    # (b) Relative change vs baseline.
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))
    bars = ax_rel.bar(x, diffs, width=0.62, color="#1f77b4", alpha=0.88)
    ax_rel.axhline(0, color="black", linewidth=0.8)
    ax_rel.axhline(
        mean_diff, color="red", linestyle="--", linewidth=1.2,
        label=f"mean = {mean_diff:.2f}%",
    )
    ax_rel.axhline(
        median_diff, color="#2ca02c", linestyle=":", linewidth=1.2,
        label=f"median = {median_diff:.2f}%",
    )
    for idx, value in enumerate(diffs):
        ax_rel.text(
            idx, value - 0.8, f"{value:.1f}%",
            ha="center", va="top", fontsize=7.5,
        )
    ax_rel.set_xticks(x)
    ax_rel.set_xticklabels([str(s) for s in seeds])
    ax_rel.set_xlabel("Random seed")
    ax_rel.set_ylabel("L2R relative change vs baseline (%)")
    ax_rel.set_title("(b) Relative change per seed (negative = L2R cheaper)")
    ax_rel.grid(axis="y", alpha=0.25)
    ax_rel.set_ylim(float(np.min(diffs)) - 5.0, 5.0)
    ax_rel.legend(fontsize=8, loc="lower left")

    # (c) Paired baseline-vs-L2R scatter.
    lower = min(baseline.min(), l2r.min()) - 0.15
    upper = max(baseline.max(), l2r.max()) + 0.15
    ax_scatter.plot(
        [lower, upper], [lower, upper], linestyle="--", color="gray",
        linewidth=1, label="equal objective",
    )
    ax_scatter.scatter(
        baseline, l2r, color="#1f77b4", s=45, alpha=0.85, zorder=3,
        label="seed pair",
    )
    for seed, bx, ly in zip(seeds, baseline, l2r):
        ax_scatter.annotate(
            f"s{seed}", (bx, ly), xytext=(4, 3),
            textcoords="offset points", fontsize=7.5,
        )
    wins = int(np.sum(l2r < baseline - 1e-9))
    ax_scatter.text(
        0.03, 0.97,
        f"L2R cheaper in {wins}/{len(seeds)} seeds\n"
        f"mean L2R objective = {l2r.mean():.3f}\n"
        f"mean baseline = {baseline.mean():.3f}",
        transform=ax_scatter.transAxes, ha="left", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9),
    )
    ax_scatter.set_xlabel("NN + 2-opt baseline objective")
    ax_scatter.set_ylabel("L2R objective")
    ax_scatter.set_title("(c) Paired per-seed objective (diagonal = tie)")
    ax_scatter.set_xlim(lower, upper)
    ax_scatter.set_ylim(lower, upper)
    ax_scatter.grid(alpha=0.25)
    ax_scatter.legend(fontsize=8, loc="lower right")

    # (d) Route count (bars) and solve time (line) per seed.
    ax_time.bar(
        x, route_counts, width=0.55, color="#2ca02c", alpha=0.45,
        label="routes used",
    )
    ax_time.set_xticks(x)
    ax_time.set_xticklabels([str(s) for s in seeds])
    ax_time.set_xlabel("Random seed")
    ax_time.set_ylabel("Routes used", color="#2ca02c")
    ax_time.set_ylim(0, max(num_vehicle + 1, max(route_counts) + 2))
    ax_time.axhline(
        num_vehicle, color="#2ca02c", linestyle="--", linewidth=1,
        label=f"vehicle limit = {num_vehicle}",
    )
    ax_time.tick_params(axis="y", labelcolor="#2ca02c")
    ax_time.grid(axis="y", alpha=0.25)
    ax_time2 = ax_time.twinx()
    ax_time2.plot(
        x, times, color="#1f77b4", marker="o", linewidth=1.4,
        label="L2R solve time",
    )
    ax_time2.set_ylabel("L2R solve time (s)", color="#1f77b4")
    ax_time2.tick_params(axis="y", labelcolor="#1f77b4")
    mean_time = float(times.mean())
    ax_time2.axhline(
        mean_time, color="#1f77b4", linestyle=":", linewidth=1,
        label=f"mean time = {mean_time:.3f} s",
    )
    ax_time2.set_ylim(0, max(times) * 1.35)
    handles1, labels1 = ax_time.get_legend_handles_labels()
    handles2, labels2 = ax_time2.get_legend_handles_labels()
    ax_time.legend(
        handles1 + handles2, labels1 + labels2,
        fontsize=7.5, loc="upper left",
    )
    ax_time.set_title("(d) L2R route count and solve time by seed")

    fig.suptitle(
        "CVRP benchmark (20 nodes, capacity 50, 10 seeds): "
        "L2R vs NN+2-opt baseline (10/10 feasible)",
        fontsize=12.5,
    )
    fig.tight_layout()
    output = FIGURES / "fig_cvrp_benchmark.png"
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"Saved {output}")


def plot_cvrp_presentation(rows):
    """Standalone CVRP objective-by-seed chart for presentation slides."""
    rows = sorted(rows, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in rows]
    baseline = np.array([float(r["baseline_obj"]) for r in rows])
    l2r = np.array([float(r["l2r_obj"]) for r in rows])
    x = np.arange(len(seeds))

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    width = 0.38
    ax.bar(
        x - width / 2, baseline, width, label="NN + 2-opt baseline",
        color="#ff7f0e", alpha=0.88,
    )
    ax.bar(
        x + width / 2, l2r, width, label="L2R",
        color="#1f77b4", alpha=0.88,
    )
    for idx, value in enumerate(l2r):
        ax.text(
            idx + width / 2, value + 0.08, f"{value:.2f}",
            ha="center", va="bottom", fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("Random seed")
    ax.set_ylabel("CVRP objective (lower is better)")
    ax.set_title(
        "CVRP benchmark (20 nodes, capacity 50, 10 seeds): "
        "L2R vs NN+2-opt baseline",
    )
    ax.grid(axis="y", alpha=0.25)
    ymax = float(max(baseline.max(), l2r.max()))
    ax.set_ylim(0, ymax * 1.16)
    ax.legend(fontsize=9)
    fig.tight_layout()
    output = FIGURES / "fig_cvrp_objective.png"
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"Saved {output}")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    tsp_rows = read_csv(RESULTS / "tsp_benchmark.csv")
    cvrp_rows = read_csv(RESULTS / "cvrp_benchmark.csv")
    plot_tsp(tsp_rows)
    plot_cvrp(cvrp_rows)
    plot_cvrp_presentation(cvrp_rows)


if __name__ == "__main__":
    main()
