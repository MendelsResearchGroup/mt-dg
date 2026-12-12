"""Plot folding midpoints from the held-out ensemble and its simulation references."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figure_style import BLUE, RUST, GREY, print_style

print_style()
HERE = Path(__file__).resolve().parent


def midpoint(temperature, energy):
    crossings = list(temperature[energy == 0])
    for i in np.flatnonzero(np.sign(energy[:-1]) * np.sign(energy[1:]) < 0):
        fraction = -energy[i] / (energy[i + 1] - energy[i])
        crossings.append(temperature[i] + fraction * (temperature[i + 1] - temperature[i]))
    if len(crossings) > 1:
        raise ValueError("Multiple folding midpoints within the temperature range")
    return crossings[0] if crossings else np.nan


def main():
    with (HERE / "data/figure2_predictions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    names = sorted({row["mutant"] for row in rows})
    pairs = []
    for name in names:
        curve = sorted((r for r in rows if r["mutant"] == name), key=lambda r: int(r["temperature_K"]))
        temp = np.array([int(r["temperature_K"]) for r in curve])
        np.testing.assert_array_equal(temp, np.arange(340, 521, 20))
        pairs.append([midpoint(temp, np.array([float(r[key]) for r in curve]))
                      for key in ("reference", "ten_temperatures_all_labels")])
    ref, pred = np.array(pairs).T
    a, b = np.isfinite(ref), np.isfinite(pred)
    both = a & b
    print("Both, reference only, prediction only, neither:",
          *(np.count_nonzero(mask) for mask in (both, a & ~b, b & ~a, ~a & ~b)))
    print("Pearson r and MAE (K):", np.corrcoef(ref[both], pred[both])[0, 1],
          np.mean(np.abs(ref[both] - pred[both])))
    fig, ax = plt.subplots(figsize=(3.8, 3.5), constrained_layout=True)
    ax.plot([340, 520], [340, 520], "--", lw=0.9, color=GREY, zorder=0)
    ax.scatter(ref[both], pred[both], s=28, color=BLUE, edgecolor="white", linewidth=0.4)
    wt = names.index("WT")
    ax.scatter(ref[wt], pred[wt], s=34, marker="D", color=RUST)
    ax.annotate("WT", (ref[wt], pred[wt]), xytext=(6, -9), textcoords="offset points", fontsize=10)
    ticks = [340, 380, 420, 460, 500, 520]
    ax.set(aspect="equal", xlim=(336, 524), ylim=(336, 524), xticks=ticks, yticks=ticks,
           xlabel="Reference melting temperature (K)", ylabel="Predicted melting temperature (K)")
    ax.tick_params(labelsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "figures/melting_temperatures.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
