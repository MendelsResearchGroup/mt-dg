"""Plot the 200 ns starting-condition comparison for the SI."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
CONDITIONS = [
    ("original_both_200", "Both starts (reference)", "#276A86", "o"),
    ("original_plus_replica_folded_200", "Folded only", "#B56128", "s"),
    ("original_plus_replica_unfolded_200", "Unfolded only", "#7849A0", "^"),
]


def main():
    with (HERE / "data/starting_condition_scores.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    plt.rcParams.update({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35), sharex=True)
    for ax, metric, ylabel in zip(
        axes, ["R2", "MAE_kJ_mol"], [r"Held-out $R^2$", r"MAE (kJ mol$^{-1}$)"]
    ):
        for arm, label, color, marker in CONDITIONS:
            scores = [row for row in rows if row["arm"] == arm]
            ax.plot(
                [int(row["temperature_K"]) for row in scores],
                [float(row[metric]) for row in scores],
                label=label, color=color, marker=marker,
                markersize=3.4, linewidth=1.5,
            )
        ax.set(xlabel="Target temperature (K)", ylabel=ylabel, xticks=[340, 400, 460, 520])
        ax.grid(axis="y", color="0.9", linewidth=0.7)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, ncol=3, loc="upper center", frameon=False, columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.23, top=0.82, wspace=0.35)
    fig.savefig(HERE / "figures/starting_conditions.pdf")


if __name__ == "__main__":
    main()
