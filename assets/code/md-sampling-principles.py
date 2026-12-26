"""Check harmonic NVT sampling times and write a CSV and a figure in the output directory."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from scipy.linalg import block_diag, solve_continuous_lyapunov

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def drift(frequency, friction):
    return np.array([[0.0, frequency], [-frequency, -friction]])


def correlation_time(generator, observable):
    integral = solve_continuous_lyapunov(generator.T, -observable)
    return np.trace(integral @ observable) / np.trace(observable @ observable)


def square_time(frequency, friction):
    return 0.5 / friction + 0.5 * friction / frequency**2


def compute(friction_grid):
    square = np.diag([1.0, 0.0, 0.0, 0.0])
    energy = np.diag([1.0, 1.0, 0.0, 0.0])
    potential = np.diag([1.0, 0.0, 1.0, 0.0])
    rows = []
    for friction in friction_grid:
        for first, second in [(1.0, 100.0), (100.0, 1.0)]:
            generator = block_diag(drift(first, friction), drift(second, friction))
            noise = np.diag([0.0, 2 * friction, 0.0, 2 * friction])
            covariance = solve_continuous_lyapunov(generator, -noise)
            np.testing.assert_allclose(covariance, np.eye(4), rtol=0, atol=1e-10)
            times = [correlation_time(generator, readout) for readout in (square, energy, potential)]
            expected = [
                square_time(first, friction),
                1 / friction + friction / (4 * first**2),
                (square_time(first, friction) + square_time(second, friction)) / 2,
            ]
            np.testing.assert_allclose(times, expected, rtol=1e-10, atol=0)
            rows.append([friction, first, second, *times, first * times[0]])
    return np.array(rows)


def plot(rows, destination):
    figure, axes = plt.subplots(figsize=(7.2, 4.7), layout="constrained")
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(0.49, 205)
    axes.set_ylim(0.76, 132)
    ticks = [1, 2, 5, 10, 20, 50, 100]
    axes.set_xticks(ticks, labels=ticks)
    axes.set_yticks(ticks, labels=ticks)
    axes.minorticks_off()
    axes.tick_params(labelsize=13, length=0, pad=7, colors="#354659")
    axes.grid(axis="y", color="#dde4ea", linewidth=0.8)
    axes.set_axisbelow(True)
    for side in axes.spines.values():
        side.set_visible(False)
    axes.set_xlabel(r"Friction rate  $\gamma\,/\,\omega_{\rm low}$", fontsize=14, labelpad=8)
    axes.set_ylabel("Variance / minimum variance", fontsize=14, labelpad=8)
    axes.axvline(10, color="#82909d", linewidth=1.2, linestyle=":")
    for first, color, style, label in [
        (1, "#126e70", "-", r"Soft $x$"),
        (100, "#ad4b21", "--", r"Stiff $x$"),
    ]:
        selected = rows[rows[:, 1] == first]
        rates = selected[:, 0]
        axes.plot(rates, first * square_time(first, rates), color=color, linestyle=style,
                  linewidth=2.6, label=label)
        checks = selected[10::20]
        axes.scatter(checks[:, 0], checks[:, -1], facecolor="white", edgecolor=color,
                     linewidth=1.6, s=29, zorder=3)
        axes.scatter(first, 1, color=color, s=64, zorder=4)
    axes.scatter(10, 5.05, color="#25344c", s=51, zorder=5)
    axes.annotate("5.05×", xy=(10, 5.05), xytext=(0, 25), textcoords="offset points",
                  color="#25344c", ha="center", fontsize=14, weight="bold",
                  bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    axes.legend(loc="upper center", frameon=False, ncol=2, fontsize=13,
                bbox_to_anchor=(0.5, 1.12), handlelength=2.2, columnspacing=1.8)
    figure.savefig(destination, dpi=210, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    destination = parser.parse_args().output
    destination.mkdir(parents=True, exist_ok=True)
    rates = 10.0 ** (np.arange(-30, 231) / 100)
    rows = compute(rates)
    soft, stiff = rows[::2, -1], rows[1::2, -1]
    worst = np.maximum(soft, stiff)
    best = [rates[np.argmin(values)] for values in (soft, stiff, worst)]
    np.testing.assert_allclose(best, [1, 100, 10])
    np.testing.assert_allclose([worst.min(), soft[stiff.argmin()]], [5.05, 50.005])
    with (destination / "md-sampling-principles.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["gamma", "omega_x", "omega_y", "tau_x_squared", "tau_H_x", "tau_U", "relative_variance_x_squared"])
        writer.writerows(rows)
    plot(rows, destination / "md-sampling-principles.png")
    print(f"{len(rows)} cases verified. Best rates: soft x = {best[0]:g}, stiff x = {best[1]:g}, minimax = {best[2]:g}.")
    print(f"Worst relative variance at the compromise: {worst.min():.3f}.")


if __name__ == "__main__":
    main()
