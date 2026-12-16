"""Plot the small SPO+ training experiment stored under experiments/results.

Run from the PyEPO root:
    .venv\\Scripts\\python.exe experiments\\plot_spo_plus.py

The figures describe one small deterministic run (CVRP8, seed=42).
They are not evidence of broad method superiority.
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

GROUPS = [
    ("A_mse_linear", "A: MSE + Linear", "#1f77b4"),
    ("B_spo_plus_exact", "B: SPO+ + Exact", "#ff7f0e"),
    ("C_spo_plus_l2r", "C: SPO+ + L2R", "#2ca02c"),
]


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_training(epoch_rows, result_rows):
    results = {row["experiment_id"]: row for row in result_rows}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    ax_loss, ax_val, ax_test, ax_final = axes.ravel()

    for group_id, label, color in GROUPS:
        rows = sorted(
            (row for row in epoch_rows if row["experiment_id"] == group_id),
            key=lambda row: int(row["epoch"]),
        )
        if not rows:
            continue
        epochs = [int(row["epoch"]) for row in rows]
        train_loss = [float(row["mean_train_loss"]) for row in rows]
        val_mse = [float(row["val_mse"]) for row in rows]
        test_mse = [float(row["test_mse"]) for row in rows]

        ax_loss.plot(
            epochs, train_loss, marker="o", markersize=4, linewidth=1.6,
            color=color, label=label,
        )
        ax_val.plot(
            epochs, val_mse, marker="o", markersize=4, linewidth=1.6,
            color=color, label=label,
        )
        ax_test.plot(
            epochs, test_mse, marker="o", markersize=4, linewidth=1.6,
            color=color, label=label,
        )

    ax_loss.set_yscale("log")
    ax_loss.set_title("(a) Mean training loss by epoch (log scale)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Mean training loss")
    ax_loss.grid(alpha=0.25)
    ax_loss.legend(fontsize=8)

    ax_val.set_title("(b) Validation MSE by epoch")
    ax_val.set_xlabel("Epoch")
    ax_val.set_ylabel("Validation MSE")
    ax_val.grid(alpha=0.25)
    ax_val.legend(fontsize=8)

    ax_test.set_title("(c) Test MSE by epoch")
    ax_test.set_xlabel("Epoch")
    ax_test.set_ylabel("Test MSE")
    ax_test.grid(alpha=0.25)
    ax_test.legend(fontsize=8)

    metric_specs = [
        ("test_regret_exact_percent", "Test Regret (Exact eval)"),
        ("test_regret_l2r_percent", "Test Regret (L2R eval)"),
        ("oracle_gap_mean_percent", "Oracle Gap (mean)"),
    ]
    x = np.arange(len(metric_specs))
    width = 0.25
    for idx, (group_id, label, color) in enumerate(GROUPS):
        values = []
        for column, _ in metric_specs:
            value = results.get(group_id, {}).get(column, "")
            values.append(float(value) if value not in ("", None) else np.nan)
        positions = x + (idx - 1) * width
        bars = ax_final.bar(
            positions, values, width, label=label, color=color, alpha=0.88
        )
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax_final.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.7,
                    f"{value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    ax_final.set_xticks(x)
    ax_final.set_xticklabels([title for _, title in metric_specs])
    ax_final.set_ylabel("Percent (%)")
    ax_final.set_title("(d) Final test comparison (lower is better)")
    ax_final.grid(axis="y", alpha=0.25)
    ax_final.legend(fontsize=8)
    top = max(
        (
            float(results[group_id][column])
            for group_id, _, _ in GROUPS
            if group_id in results
            for column, _ in metric_specs
            if results[group_id].get(column) not in ("", None)
        ),
        default=1.0,
    )
    ax_final.set_ylim(0, top * 1.22 + 1.0)

    fig.suptitle(
        "SPO+ small CVRP experiment: CVRP8, seed=42, 10 epochs (single run)"
    )
    fig.tight_layout()
    output = FIGURES / "fig_spo_plus_training.png"
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"Saved {output}")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    epoch_rows = read_csv(RESULTS / "spo_plus_epoch_losses.csv")
    result_rows = read_csv(RESULTS / "spo_plus_results.csv")
    plot_training(epoch_rows, result_rows)


if __name__ == "__main__":
    main()
