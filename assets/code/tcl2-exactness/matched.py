"""Compute normalized coherence for three pairs of matched second-order equations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


TIME = np.linspace(0, 14, 1401)
G = 0.60
OMEGA = 1.0
GAMMA = 0.80
FREQUENCIES = np.array([0.8, 1.7])
COUPLINGS = np.array([0.50, 0.33])
SIZES = np.array([1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
INK, ORANGE, TEAL = "#192a3b", "#d85417", "#00768a"


def check(actual, reference):
    np.testing.assert_allclose(actual, reference, atol=1e-9, rtol=0)


def evolve(rhs, initial):
    solution = solve_ivp(rhs, (0, TIME[-1]), initial, method="DOP853",
                         t_eval=TIME, rtol=2e-12, atol=2e-14)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y


def second_order(amplitudes, exponents):
    """Propagate NZ2 and TCL2 for k(u) = sum a_j exp(b_j u), all b_j nonzero."""
    a = np.asarray(amplitudes, complex)
    b = np.asarray(exponents, complex)

    def rhs(time, state):
        nz, tcl = state[:2]
        # Each auxiliary stores int_0^t exp(b_j (t-s)) f_NZ2(s) ds.
        auxiliary = state[2:]
        memory = -np.dot(a, auxiliary)
        local = -np.dot(a, np.expm1(b * time) / b) * tcl
        return np.r_[memory, local, nz + b * auxiliary]

    curves = evolve(rhs, np.r_[1+0j, 1+0j, np.zeros_like(b)])[:2]
    check(curves.imag, 0)
    return curves.real


def harmonics(frequencies, couplings):
    """Expand 4 sum g_j^2 cos(omega_j u) in conjugate pairs."""
    return second_order(np.repeat(2 * couplings**2, 2),
                        np.outer(frequencies, [1j, -1j]).ravel())


def spin(n):
    """Product of N identical single-spin overlaps."""
    rate = np.sqrt(OMEGA**2 + 4 * G**2 / n)
    return (1 - 4 * G**2 / (n * rate**2) * (1 - np.cos(rate * TIME)))**n


def direct_spin(n):
    """Independent check by propagating the two conditional spin wavefunctions."""
    z = np.diag([1., -1.])
    x = np.array([[0., 1.], [1., 0.]])

    def state(sign):
        h = OMEGA * z / 2 + sign * G * x / np.sqrt(n)
        return evolve(lambda _, y: -1j * h @ y, [0j, 1+0j])

    return np.sum(state(-1).conj() * state(1), axis=0)**n


def noise_pair():
    # Stationary fields with covariance G^2 exp(-GAMMA |u|).
    nz, tcl = second_order([4 * G**2], [-GAMMA])
    flip = GAMMA / 2
    generator = np.array([[-flip - 2j*G, flip], [flip, -flip + 2j*G]])
    telegraph = evolve(lambda _, y: generator @ y, [0.5+0j, 0.5+0j]).sum(axis=0)
    phase_variance = 8 * G**2 * (GAMMA * TIME + np.expm1(-GAMMA * TIME)) / GAMMA**2
    gaussian = np.exp(-phase_variance / 2)
    check(telegraph, nz)
    check(gaussian, tcl)
    return {"rtn": (telegraph.real, nz, tcl), "ou": (gaussian, nz, tcl)}


def mode_pair():
    nz, tcl = harmonics(FREQUENCIES, COUPLINGS)
    # In the frame rotating at the qubit gap 3, the four modes have detunings
    # +/-0.8 and +/-1.7. Diagonalize the one-excitation Hamiltonian.
    detuning = np.outer(FREQUENCIES, [1., -1.]).ravel()
    h = np.diag(np.r_[0., detuning])
    h[0, 1:] = h[1:, 0] = np.repeat(np.sqrt(2) * COUPLINGS, 2)
    energies, vectors = np.linalg.eigh(h)
    exchange = vectors[0]**2 @ np.exp(-1j * np.outer(energies, TIME))

    # Two independent vacuum oscillators under opposite conditional forces.
    displacement = (COUPLINGS / FREQUENCIES)[:, None] * np.expm1(-1j * np.outer(FREQUENCIES, TIME))
    phonon = np.exp(-2 * np.sum(np.abs(displacement)**2, axis=0))
    check(exchange, nz)
    check(phonon, tcl)
    return {"exchange": (exchange.real, nz, tcl), "phonon": (phonon, nz, tcl)}


def calculate():
    nz, tcl = harmonics(np.array([OMEGA]), np.array([G]))
    check(nz, spin(1))
    check(tcl, np.exp(-4 * G**2 * (1 - np.cos(OMEGA * TIME)) / OMEGA**2))
    curves = {}
    for size in (3, 64):
        reference = spin(size)
        check(direct_spin(size), reference)
        curves[f"spin{size}"] = (reference, nz, tcl)
    errors = np.array([[np.max(np.abs(spin(n) - curve)) for curve in (nz, tcl)]
                       for n in SIZES])
    curves.update(noise_pair())
    curves.update(mode_pair())
    return curves, errors


def write_tables(output, curves, errors):
    values = {"t": TIME}
    for model, traces in curves.items():
        for method, trace in zip(("exact", "nz2", "tcl2"), traces):
            if not np.isfinite(trace).all() or abs(trace[0] - 1) > 1e-12:
                raise ValueError(f"Invalid trace for {model} {method}")
            values[f"{model}_{method}"] = trace
    with (output / "matched.csv").open("w", encoding="utf-8", newline="") as stream:
        np.savetxt(stream, np.column_stack(list(values.values())), fmt="%.15g",
                   header=",".join(values), comments="", delimiter=",")
    with (output / "scan.csv").open("w", encoding="utf-8", newline="") as stream:
        np.savetxt(stream, np.column_stack((SIZES, errors)), fmt=["%d", "%.15g", "%.15g"],
                   header="N,max_error_nz2,max_error_tcl2", comments="", delimiter=",")


def style_axes(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce3ea", linewidth=.75)
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        axis.spines[side].set_color("#94a4b3")
    axis.tick_params(colors="#425467", length=3, labelsize=10)


def draw_scan(axis, errors):
    style_axes(axis)
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_ylim(.003, 2.)
    axis.set_xticks(2 ** np.arange(11), [str(2**i) for i in range(11)])
    axis.set_xlabel(r"Number of spins $N$", fontsize=12)
    axis.set_ylabel("Max. absolute error", fontsize=12)
    # The NZ2 error at N=1 vanishes analytically. Its numerical residual stays in scan.csv.
    axis.plot(SIZES[1:], errors[1:, 0], "o--", color=ORANGE, lw=2, ms=4)
    axis.plot(SIZES, errors[:, 1], "o-", color=TEAL, lw=2, ms=4)
    axis.plot(SIZES[5:-1], 2 / SIZES[5:-1], ":", color=INK, lw=1.6)
    axis.text(33, .028, r"$2/N$", fontsize=11, color=INK, ha="center")


def draw_pair(path, models, curves, errors=None):
    include_scan = errors is not None
    fig = plt.figure(figsize=(9.1, 7.1 if include_scan else 3.9))
    grid = fig.add_gridspec(2 if include_scan else 1, 2, wspace=.25, hspace=.57,
                            left=.095, right=.975, top=.83 if include_scan else .72,
                            bottom=.105 if include_scan else .175)
    for index, (model, title) in enumerate(models):
        axis = fig.add_subplot(grid[0, index])
        style_axes(axis)
        axis.set_title(title, fontsize=13, loc="left", pad=10, color=INK)
        axis.set_xlim(0, TIME[-1])
        axis.set_xticks(np.arange(0, 15, 2))
        axis.set_ylim(-.38, 1.08)
        axis.set_yticks([-.25, 0, .25, .5, .75, 1])
        axis.set_xlabel(r"Time $t$", fontsize=12)
        axis.set_ylabel(r"$f(t)$", fontsize=13)
        exact, nz, tcl = curves[model]
        axis.plot(TIME, nz, "--", color=ORANGE, lw=2.2, label="NZ2")
        axis.plot(TIME, tcl, color=TEAL, lw=2.2, label="TCL2")
        axis.plot(TIME, exact, color=INK, lw=.85, marker="o", ms=4, markevery=40,
                  mec=INK, mfc="white", label="Exact")
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=12, handlelength=3, columnspacing=2.5)
    if include_scan:
        draw_scan(fig.add_subplot(grid[1, :]), errors)
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    curves, errors = calculate()
    write_tables(output, curves, errors)
    draw_pair(output / "spin.png", [("spin3", "Three bath spins"),
                                    ("spin64", "64 bath spins")], curves, errors)
    draw_pair(output / "noise.png", [("rtn", "Symmetric telegraph noise"),
                                     ("ou", "Gaussian Ornstein–Uhlenbeck noise")], curves)
    draw_pair(output / "modes.png", [("exchange", "Four modes, excitation exchange"),
                                     ("phonon", "Two modes, pure dephasing")], curves)


if __name__ == "__main__":
    main()
