"""Add finite-time TCL2 to the eight Part V reference curves (hbar = 1)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

G = 0.60
DELTA = 1.10
OMEGA = 1.0
FLIP_RATE = 0.40
KICK_RATE = 0.40
KICK_ANGLE = 1.20

PANELS = (
    ("rt", "A. Symmetric telegraph noise", r"$p_0(t)$"),
    ("mix", "B. Commuting bath spin", r"$p_0(t)$"),
    ("spin", "C. Precessing bath spin", r"$f(t)$"),
    ("gauss", "D. Gaussian white noise", r"$f(t)$"),
    ("poisson", "E. Poisson white noise", r"$f(t)$"),
    ("jc_coh", "F. Jaynes–Cummings coherence", r"$f(t)$"),
    ("jc_pop", "G. Jaynes–Cummings population", r"$p_e(t)$"),
    ("osc", "H. Harmonic pure dephasing", r"$f(t)$"),
)


def driven_population(time, gamma):
    """TCL2 from |0> for H_S = Delta X/2 and Z noise with C(u) = g^2 exp(-gamma u)."""
    exponent = -gamma + 1j * DELTA

    def rhs(t, state):
        y, z = state
        # Free backward rotation Z(-u) = Z cos(Delta u) - Y sin(Delta u).
        # The real and imaginary parts are the finite cosine and sine integrals.
        rate = 4 * G**2 * np.expm1(exponent * t) / exponent
        return [-rate.real * y - (DELTA + rate.imag) * z, DELTA * y]

    solution = solve_ivp(rhs, (0, time[-1]), [0.0, 1.0], t_eval=time,
                         method="DOP853", rtol=2e-12, atol=2e-14)
    if not solution.success:
        raise RuntimeError(solution.message)
    return (1 + solution.y[1]) / 2


def tcl2(time):
    # Spin C and oscillator H share the same vacuum two-point correlation.
    phase = np.exp(-4 * (G / OMEGA)**2 * (1 - np.cos(OMEGA * time)))
    white = np.exp(-2 * KICK_RATE * KICK_ANGLE**2 * time)
    return {
        "rt": driven_population(time, 2 * FLIP_RATE),
        "mix": driven_population(time, 0.0),
        "spin": phase,
        "gauss": white,
        "poisson": white,
        "jc_coh": np.exp(-0.5 * (G * time)**2),
        "jc_pop": np.exp(-(G * time)**2),
        "osc": phase,
    }


def compare(source):
    original = np.genfromtxt(source, names=True, delimiter=",")
    time = original["t"]
    np.testing.assert_allclose(time, np.linspace(0, 14, 1401), rtol=0, atol=1e-13)
    local = tcl2(time)
    columns = {"t": time}
    print("case   max |NZ2 - NZ|   max |TCL2 - NZ|")
    for case, title, _ in PANELS:
        exact = original[f"{case}_nz"]
        born = original[f"{case}_nz2"]
        curves = np.stack([exact, born, local[case]])
        if not np.isfinite(curves).all():
            raise ValueError(f"Nonfinite values in {title}")
        np.testing.assert_allclose(curves[:, 0], 1, rtol=0, atol=1e-12)
        for method, curve in zip(("nz", "nz2", "tcl2"), curves):
            columns[f"{case}_{method}"] = curve
        nz_gap = np.max(np.abs(born - exact))
        tcl_gap = np.max(np.abs(local[case] - exact))
        print(f"{title[0]:>4s}   {nz_gap:15.9g}   {tcl_gap:16.9g}")

    # H in Part V was propagated numerically by Volterra quadrature.
    np.testing.assert_allclose(original["osc_nz"], local["osc"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(original["spin_nz"], original["osc_nz2"], atol=6e-7, rtol=0)
    for case in ("poisson", "gauss"):
        np.testing.assert_allclose(original[f"{case}_nz2"], local[case], atol=1e-12, rtol=0)
    return columns


def draw(columns, panels, target):
    time = columns["t"]
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    figure.subplots_adjust(left=0.085, right=0.975, top=0.85, bottom=0.115,
                           hspace=0.47, wspace=0.26)
    for axis, (case, title, label) in zip(axes.flat, panels):
        exact, = axis.plot(time, columns[f"{case}_nz"], color="#192a3b", lw=0.75,
                           marker="o", ms=4, mfc="white", mew=1.05, markevery=35,
                           label="Strict NZ", zorder=3)
        born, = axis.plot(time, columns[f"{case}_nz2"], color="#d85417", lw=3.1,
                          ls=(0, (5, 2.6)), label="NZ2", zorder=2)
        local, = axis.plot(time, columns[f"{case}_tcl2"], color="#00768a", lw=3.1,
                           label="TCL2", zorder=1)
        axis.set_title(title, loc="left", fontsize=13, color="#192a3b", pad=9)
        axis.set_ylabel(label, fontsize=13)
        axis.set_xlim(0, 14)
        axis.set_xticks(np.arange(0, 15, 2))
        if case in ("jc_coh", "jc_pop"):
            axis.set_yticks([-1, -0.5, 0, 0.5, 1])
            axis.set_ylim(-1.1, 1.1)
        elif case in ("spin", "osc"):
            axis.set_yticks([-0.2, 0, 0.4, 0.8, 1])
            axis.set_ylim(-0.26, 1.07)
        else:
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
            axis.set_ylim(-0.06, 1.06)
        axis.grid(axis="y", color="#d9e1e5", lw=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors="#3c4b59", labelsize=10, length=3)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            axis.spines[side].set_color("#97a6ae")
    figure.legend(handles=[exact, born, local], loc="upper center", ncol=3,
                  handlelength=3.3, frameon=False, fontsize=13)
    figure.supxlabel(r"Time $t$ (model units)", fontsize=13, y=0.023)
    figure.savefig(target, dpi=200, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("traces.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = compare(args.input)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / "eight.csv").open("w", encoding="utf-8", newline="\n") as stream:
        np.savetxt(stream, np.column_stack(list(data.values())), delimiter=",",
                   comments="", header=",".join(data), fmt="%.15g")
    draw(data, PANELS[:4], output / "eight-ad.png")
    draw(data, PANELS[4:], output / "eight-eh.png")


if __name__ == "__main__":
    main()
