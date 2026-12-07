"""Reproduce the two-level population comparison with NumPy, SciPy and Matplotlib."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


def explicit_solution(time, gamma):
    result = solve_ivp(
        lambda t, state: (state[1], -state[0] - gamma * state[1]),
        (0, time[-1]), (1, 0), t_eval=time,
        method="DOP853", rtol=1e-12, atol=1e-14, max_step=0.04,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[0]


def memory_solution(time, gamma):
    """Propagate the history integral with trapezoidal quadrature."""
    step = time[1] - time[0]
    kernel = -np.exp(-gamma * time)
    population = np.empty_like(time)
    population[0] = 1
    previous_slope = 0
    denominator = 1 - step**2 * kernel[0] / 4
    for index in range(1, time.size):
        interior = kernel[1:index] @ population[index-1:0:-1]
        known_history = step * (kernel[index] / 2 + interior)
        population[index] = (
            population[index-1] + step * (previous_slope + known_history) / 2
        ) / denominator
        previous_slope = known_history + step * kernel[0] * population[index] / 2
    return population


def plot_case(output, name, gamma, time, explicit, memory, markov):
    fig, ax = plt.subplots(figsize=(5.4, 3.5), layout="constrained")
    ax.plot(time, explicit, color="#174b75", linewidth=2.3, label="Explicit")
    ax.plot(
        time, memory, "o", color="#168575", markerfacecolor="white",
        markersize=4.8, markeredgewidth=1.2, markevery=round(time.size / 23),
        label="GQME",
    )
    ax.plot(time, markov, "--", color="#b84331", linewidth=1.9, label="Markov")
    ax.axhline(0, color="#8d98a2", linewidth=0.8, zorder=0)
    ax.set(
        title=rf"$\gamma/\Omega = {gamma:g}$",
        xlabel=r"Dimensionless time $\Omega t$",
        ylabel=r"Population difference $P_1-P_2$",
        xlim=(0, time[-1]), ylim=(-0.55, 1.06),
    )
    ax.grid(axis="y", color="#e1e6eb", linewidth=0.8)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    path = output / f"gqme-{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n",
                    encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("gqme-output"))
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "svg.hashsalt": "two-level-gqme",
    })

    for name, gamma, end in (("slow", 0.5, 12), ("fast", 10.0, 25)):
        errors = []
        for step in (0.008, 0.004, 0.002):
            time = np.linspace(0, end, round(end / step) + 1)
            explicit = explicit_solution(time, gamma)
            memory = memory_solution(time, gamma)
            errors.append(np.max(np.abs(explicit - memory)))
        markov = np.exp(-time / gamma)
        first_min = np.argmin(explicit)
        print(f"{name}: max GQME errors by step = " +
              ", ".join(f"{error:.8g}" for error in errors))
        print(f"  max Markov error = {np.max(np.abs(explicit - markov)):.8g}; "
              f"min x = {explicit[first_min]:.8g} at Omega*t = {time[first_min]:g}")
        np.savetxt(
            output / f"gqme-{name}.csv",
            np.column_stack((time, explicit, memory, markov)),
            delimiter=",", header="omega_t,x_explicit,x_gqme,x_markov",
            comments="", newline="\n",
        )
        plot_case(output, name, gamma, time, explicit, memory, markov)


if __name__ == "__main__":
    main()
