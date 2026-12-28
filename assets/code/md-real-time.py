"""Compare three Hamiltonian flows at fixed and moving time origins."""

import numpy as np
from scipy.linalg import expm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def moments(generator, phases):
    flow = np.stack([expm(phase * generator) for phase in phases])
    position = flow[:, 0, :]
    variance = np.sum(position**2, axis=1)
    fixed = position[:, 0]
    starts = flow[:-1]
    covariance = np.mean(starts @ starts.transpose(0, 2, 1), axis=0)
    moving = position @ covariance[:, 0]
    return np.stack([variance, fixed, moving])


def main():
    cycles = np.linspace(0.0, 1.0, 401)
    phases = 2 * np.pi * cycles
    rotation = np.array([[0.0, 1.0], [-1.0, 0.0]])
    physical = moments(rotation, phases)
    fast = moments(2 * rotation, phases)
    squeezed = moments(np.array([[0.0, 0.5], [-2.0, 0.0]]), phases)
    cosine = np.cos(phases)
    double = np.cos(2 * phases)
    unity = np.ones_like(phases)
    expected = np.array([[unity, cosine, cosine], [unity, double, double],
                         [0.25 + 0.75 * cosine**2, cosine, 0.625 * cosine]])
    values = np.array([physical, fast, squeezed])
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)
    print(f"Maximum absolute error: {np.max(np.abs(values - expected)):.3g}")
    columns = ["time_over_T"] + [f"{name}_{test}" for name in ("H", "fast", "squeezed")
                                for test in ("variance", "fixed", "moving")]
    with open("md-real-time.csv", "w", encoding="utf-8", newline="") as output:
        np.savetxt(output, np.column_stack([cycles, *physical, *fast, *squeezed]),
                   delimiter=",", header=",".join(columns), comments="", fmt="%.15g")

    plt.rcParams.update({"font.size": 12, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": "#96a3ae"})
    figure, axes = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True)
    titles = ["A   Position variance", "B   Correlation from the initial ensemble",
              "C   Correlation averaged over time origins"]
    for index, axis in enumerate(axes):
        axis.plot(cycles, fast[index], color="#266296", lw=2, ls="--", label=r"Fast: $2H$")
        axis.plot(cycles, squeezed[index], color="#b64b23", lw=2.5, label=r"Squeezed: $H_s$")
        axis.plot(cycles[::16], physical[index, ::16], color="#18293b", ls="none",
                  marker="o", ms=5, mfc="white", mew=1.4, label=r"Physical: $H$")
        axis.set_title(titles[index], loc="left", fontsize=13, pad=9)
        axis.set_xlim(-0.012, 1.012)
        axis.set_ylim((0, 1.14) if index == 0 else (-1.16, 1.16))
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1] if index == 0 else [-1, -0.5, 0, 0.5, 1])
        axis.set_ylabel([r"$V(t)$", r"$C_0(t)$", r"$\overline{C}(t)$"][index])
        axis.grid(color="#e4e8ec", lw=0.8)
        axis.set_axisbelow(True)
    axes[-1].set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[-1].set_xlabel(r"Elapsed time $t/T$")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                  frameon=False, bbox_to_anchor=(0.52, 0.998))
    figure.subplots_adjust(top=0.91, left=0.13, right=0.965, bottom=0.08, hspace=0.39)
    figure.savefig("md-real-time.png", dpi=180)


if __name__ == "__main__":
    main()
