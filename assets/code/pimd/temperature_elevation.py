"""Run with Python, NumPy and Matplotlib. Output: temperature-elevation.png."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


GAP_K = 5134.0


def measures(temperature):
    inverse = GAP_K / np.asarray(temperature)
    population = np.exp(-inverse)
    total = 1 / np.tanh(inverse / 2)
    centroid = 2 / inverse
    return population, total, centroid, total - centroid


def check_modes(temperature, count=100000):
    inverse = GAP_K / temperature
    indices = np.arange(1, count + 1, dtype=float)
    partial = np.sum(4 * inverse / (inverse**2 + (2 * np.pi * indices)**2))
    residual = measures(temperature)[3] - partial
    bound = inverse / (np.pi**2 * count)
    if not 0 < residual < bound:
        raise ArithmeticError((temperature, residual, bound))
    return residual, bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("temperature-elevation.png"))
    args = parser.parse_args()
    markers = np.array([150., 600.])
    for temperature in markers:
        print(f"{temperature:g} K: p1/p0, total, centroid, internal (variance in ground-state units)")
        print(*(f"{value:.10g}" for value in measures(temperature)))
        print("mode sum residual and upper bound:", *check_modes(temperature))
    internal = measures(markers)[3]
    print(f"Change in quartic curvature correction: {100 * (internal[1] / internal[0] - 1):.4f}%")

    grid = np.linspace(125, 675, 551)
    teal, rust, ink = "#00766e", "#ad502c", "#21364b"
    plt.rcParams.update({"font.size": 14, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#9aaeb7"})
    figure, (upper, lower) = plt.subplots(2, 1, figsize=(8, 7.7), sharex=True)
    figure.subplots_adjust(left=.145, right=.965, top=.92, bottom=.105, hspace=.36)
    for axis in (upper, lower):
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_xlim(grid[0], grid[-1])
        axis.set_xticks([150, 300, 450, 600])
        for temperature in markers:
            axis.axvline(temperature, color="#bbcad0", lw=1, ls=":")
    upper.set_title("A   Very few excited oscillators", loc="left", weight="bold", pad=10)
    upper.semilogy(grid, measures(grid)[0], color=teal, lw=2.8)
    upper.scatter(markers, measures(markers)[0], color=teal, zorder=3)
    upper.set_ylabel(r"$p_1/p_0$")
    upper.set_yticks([1e-16, 1e-12, 1e-8, 1e-4])
    upper.set_ylim(1e-19, 1e-2)
    for index, temperature in enumerate(markers):
        ratio = measures(temperature)[0]
        mantissa, power = f"{ratio:.2e}".split("e")
        upper.annotate(rf"${mantissa}\times10^{{{int(power)}}}$", (temperature, ratio),
                       xytext=[(10, -12), (-9, -26)][index], ha=["left", "right"][index],
                       textcoords="offset points", color=teal)
    lower.set_title("B   The same spread, shared differently", loc="left", weight="bold", pad=10)
    lower.set_ylabel("Variance / ground-state variance", fontsize=12)
    lower.set_xlabel("Temperature (K)")
    lower.set_ylim(0, 1.1)
    for index, label, color, style in [(1, "Total", ink, "-"), (3, "Internal", teal, "-"),
                                         (2, "Centroid", rust, "--")]:
        lower.plot(grid, measures(grid)[index], color=color, ls=style, lw=2.6)
        lower.scatter(markers, measures(markers)[index], color=color, zorder=3)
        level = {1: 1.025, 3: .635, 2: .24}[index]
        lower.text(300, level, label, color=color, va="bottom", weight="bold", fontsize=13)
    figure.savefig(args.out, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
