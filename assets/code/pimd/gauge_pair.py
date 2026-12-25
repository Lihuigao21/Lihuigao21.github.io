"""Free ring-polymer pair: branch frequencies and connected width memory."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, h, k
from scipy.linalg import expm


BEADS, MODE, TEMPERATURE = 32, 4, 109.0
SPRING = 2 * BEADS * k * TEMPERATURE / (h * c * 100) * np.sin(np.pi * MODE / BEADS)
PHASE = 2 * np.pi * c * 1e-13
GAUGES = (0, 200, 1000)


def branches(gauge):
    shift = MODE * gauge
    center = np.hypot(SPRING, shift)
    return center - shift, center + shift, 2 * center


def connected_width(gauge, time_fs):
    center = np.hypot(SPRING, MODE * gauge)
    return 1 - (SPRING / center * np.sin(center * PHASE * time_fs)) ** 2


def check(gauge):
    """Propagate coordinates and velocities scaled to unit thermal variance."""
    rotation = np.array([[0., -1.], [1., 0.]])
    unit = np.eye(2)
    generator = PHASE * np.block([[np.zeros((2, 2)), SPRING * unit],
                                  [-SPRING * unit, -2 * MODE * gauge * rotation]])
    frequencies = np.sort(np.abs(np.linalg.eigvals(generator).imag)) / PHASE
    np.testing.assert_allclose(frequencies, np.repeat(branches(gauge)[:2], 2), rtol=1e-12)
    times = np.linspace(0, 30, 121)
    step = expm(generator * (times[1] - times[0]))
    propagators = np.array([np.linalg.matrix_power(step, index) for index in range(len(times))])
    np.testing.assert_allclose(propagators @ propagators.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(4), propagators.shape), atol=1e-12, rtol=0)
    measured = np.sum(propagators[:, :2, :2] ** 2, axis=(1, 2)) / 2
    error = np.max(np.abs(measured - connected_width(gauge, times)))
    assert error < 1e-12
    return error


def main(output):
    colors = ("#195886", "#b85519", "#117365")
    styles = ("-", "--", ":")
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    figure, (spectrum, memory) = plt.subplots(2, 1, figsize=(8, 8.6), layout="constrained")
    grid = np.linspace(0, 1000, 501)
    names = ("Lower branch", "Upper branch", "Branch sum")
    for values, name, color, style in zip(branches(grid), names, colors, styles):
        spectrum.plot(grid, values, style, color=color, label=name, lw=2.6)
    spectrum.scatter(GAUGES, branches(np.array(GAUGES))[2], color=colors[2], zorder=5)
    spectrum.set(xlim=(-15, 1015), ylim=(0, 9600), ylabel=r"Wavenumber (cm$^{-1}$)",
                 xlabel=r"Gauge $\Gamma$ (cm$^{-1}$)")
    spectrum.set_title("A    Two circular motions, one width frequency", loc="left", pad=12)
    spectrum.legend(frameon=False, loc="upper left", fontsize=11)
    times = np.linspace(0, 30, 1501)
    print("Gamma   lower    upper      sum     cosine weight   max error")
    for gauge, color, style in zip(GAUGES, colors, styles):
        low, high, total = branches(gauge)
        weight = 2 * (SPRING / total) ** 2
        print(f"{gauge:5} {low:8.2f} {high:8.2f} {total:8.2f} {weight:14.6f}   {check(gauge):.2e}")
        memory.plot(times, connected_width(gauge, times), style, color=color,
                    label=rf"$\Gamma={gauge}$", lw=2.4)
    memory.set(xlim=(0, 30), ylim=(-0.04, 1.22), yticks=np.arange(0, 1.01, .25),
               xlabel="Time (fs)", ylabel="Normalized width correlation")
    memory.set_title("B    A faster oscillation carries less weight", loc="left", pad=12)
    memory.legend(ncol=3, loc="upper center", frameon=False, fontsize=11)
    for axis in (spectrum, memory):
        axis.grid(axis="y", color="#dce3e6", linewidth=.8)
        axis.set_axisbelow(True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("gauge-pair.png"))
