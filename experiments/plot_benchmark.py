"""Plot the small benchmark stored under experiments/results.

Run from the PyEPO root:
    .venv\\Scripts\\python.exe experiments\\plot_benchmark.py

The figures are descriptive summaries of one small run, not statistical
evidence of method superiority.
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


def plot_tsp(rows):
    sizes = sorted({int(r["n"]) for r in rows})
    methods = [
        ("l2r_gap_pct", "L2R", "#1f77b4"),
        ("two_opt_gap_pct", "NN + 2-opt", "#ff7f0e"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.7))
    x = np.arange(len(sizes))
    width = 0.34
    for idx, (column, label, color) in enumerate(methods):
        means, stds = [], []
        for n in sizes:
            values = [
                float(r[column]) for r in rows if int(r["n"]) == n
            ]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)))
        positions = x + (idx - 0.5) * width
        bars = ax1.bar(
            positions,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=label,
            color=color,
            alpha=0.88,
        )
        for bar, mean in zip(bars, means):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.06,
                f"{mean:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"n={n}" for n in sizes])
    ax1.set_ylabel("Optimality gap vs exact optimum (%)")
    ax1.set_title("(a) Mean gap (error bar = 1 SD across seeds)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=9)
    top = max(
        float(np.mean([float(r[c]) for r in rows if int(r["n"]) == n]))
        + float(np.std([float(r[c]) for r in rows if int(r["n"]) == n], ddof=1))
        for c, _, _ in methods
        for n in sizes
    )
    ax1.set_ylim(0, top * 1.35 + 0.5)

    colors = {sizes[0]: "#1f77b4", sizes[-1]: "#2ca02c"}
    markers = {sizes[0]: "o", sizes[-1]: "s"}
    for n in sizes:
        subset = sorted(
            (int(r["seed"]), float(r["l2r_gap_pct"]))
            for r in rows
            if int(r["n"]) == n
        )
        seeds = [s for s, _ in subset]
        gaps = [g for _, g in subset]
        ax2.plot(
            seeds,
            gaps,
            marker=markers[n],
            markersize=4,
            linewidth=1.2,
            alpha=0.7,
            color=colors[n],
            label=f"L2R, n={n}",
        )
        ax2.axhline(
            float(np.mean(gaps)), color=colors[n], linestyle="--",
            linewidth=1, alpha=0.55,
        )

    demo = next(
        float(r["l2r_gap_pct"])
        for r in rows
        if int(r["n"]) == 10 and int(r["seed"]) == 7
    )
    ax2.scatter([7], [demo], s=85, facecolors="none", edgecolors="red", zorder=5)
    ax2.annotate(
        "demo seed=7\n(+%.2f%%)" % demo,
        xy=(7, demo),
        xytext=(8.5, demo + 0.35),
        fontsize=8,
        color="red",
        arrowprops=dict(arrowstyle="->", color="red", lw=1),
    )
    ax2.set_xlabel("Random seed")
    ax2.set_ylabel("L2R optimality gap (%)")
    ax2.set_title("(b) Per-seed L2R gap (dashed = mean)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("TSP benchmark: L2R vs exact optimum (20 seeds per size)")
    fig.tight_layout()
    output = FIGURES / "fig_tsp_benchmark.png"
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"Saved {output}")


def plot_cvrp(rows):
    seeds = [int(r["seed"]) for r in rows]
    baseline = [float(r["baseline_obj"]) for r in rows]
    l2r = [
        float(r["l2r_obj"]) if r["ok"] == "True" else np.nan for r in rows
    ]
    diffs = [
        float(r["l2r_gap_vs_baseline_pct"]) if r["ok"] == "True" else np.nan
        for r in rows
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.7))

    x = np.arange(len(seeds))
    width = 0.38
    ax1.bar(
        x - width / 2, baseline, width, label="NN + 2-opt baseline",
        color="#ff7f0e", alpha=0.88,
    )
    ax1.bar(
        x + width / 2, l2r, width, label="L2R",
        color="#1f77b4", alpha=0.88,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(s) for s in seeds])
    ax1.set_xlabel("Random seed")
    ax1.set_ylabel("CVRP objective (lower is better)")
    ax1.set_title("(a) CVRP objective by seed")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=9)
    ymax = float(np.nanmax(np.concatenate([baseline, l2r])))
    ax1.set_ylim(0, ymax * 1.16)
    for s, value in zip(seeds, l2r):
        if np.isnan(value):
            ax1.text(
                s + width / 2, ymax * 1.02, "failed", ha="center",
                va="bottom", color="red", fontsize=7, rotation=90,
            )

    ax2.bar(
        x, diffs, width=0.62, color="#1f77b4", alpha=0.88,
    )
    ax2.axhline(0, color="black", linewidth=0.8)
    for s, value in zip(seeds, diffs):
        if np.isnan(value):
            ax2.text(
                s, 0.5, "failed", ha="center", va="bottom",
                color="red", fontsize=8,
            )
        else:
            ax2.text(
                s, value - 0.8, f"{value:.1f}%", ha="center",
                va="top", fontsize=8,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(s) for s in seeds])
    ax2.set_xlabel("Random seed")
    ax2.set_ylabel("L2R relative change vs baseline (%)")
    ax2.set_title("(b) Negative means L2R is cheaper")
    ax2.grid(axis="y", alpha=0.25)
    low = float(np.nanmin(diffs))
    ax2.set_ylim(low - 5.0, 4.0)

    failed = [int(r["seed"]) for r in rows if r["ok"] != "True"]
    title = "CVRP benchmark: 20 nodes, capacity 50, 10 seeds"
    if failed:
        title += f" (seed {', '.join(map(str, failed))} L2R failed)"
    fig.suptitle(title)
    fig.tight_layout()
    output = FIGURES / "fig_cvrp_benchmark.png"
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"Saved {output}")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    tsp_rows = read_csv(RESULTS / "tsp_benchmark.csv")
    cvrp_rows = read_csv(RESULTS / "cvrp_benchmark.csv")
    plot_tsp(tsp_rows)
    plot_cvrp(cvrp_rows)


if __name__ == "__main__":
    main()
