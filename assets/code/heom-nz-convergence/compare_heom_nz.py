"""Four exact dephasing models and hard-truncated standard bosonic HEOM."""

import argparse
import json
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply

from nz_volterra import propagate, recover_kernel


DURATION = 14.0
PLOT_STEP = 0.02
NZ_STEPS = (0.01, 0.005, 0.0025, 0.00125)
LEVELS = (1, 2, 4, 6, 8, 12, 16, 20, 24)
FULL_LEVELS = (2, 4, 6, 8, 12, 16, 20, 24)
SINGLE = ((1.0, 0.6),)
QUADRATIC_BATH = (0.5, 0.30)
QUADRATIC_SURROGATE = ((2 * QUADRATIC_BATH[0], QUADRATIC_BATH[1]),)
DOUBLE = (*SINGLE, (0.62, 0.24))


def gaussian_exact(time, modes):
    log_value = np.zeros_like(time)
    log_prime = np.zeros_like(time)
    log_second = np.zeros_like(time)
    for frequency, amplitude in modes:
        phase = frequency * time
        strength = 4 * (amplitude / frequency)**2
        log_value -= strength * (1 - np.cos(phase))
        log_prime -= strength * frequency * np.sin(phase)
        log_second -= strength * frequency**2 * np.cos(phase)
    value = np.exp(log_value)
    return value, log_prime * value, (log_second + log_prime**2) * value


def spin_exact(time, frequency, amplitude):
    precession = np.hypot(frequency / 2, amplitude)
    phase = 2 * precession * time
    value = 1 - (amplitude / precession)**2 * (1 - np.cos(phase))
    first = -2 * amplitude**2 / precession * np.sin(phase)
    second = -4 * amplitude**2 * np.cos(phase)
    return value, first, second


def quadratic_exact(time, frequency, amplitude):
    frequency_shifted = np.sqrt(frequency**2 - 2 * amplitude**2)
    scale = 4 * (amplitude / frequency_shifted)**2
    inner = 1 + scale * np.sin(frequency_shifted * time)**2
    first = scale * frequency_shifted * np.sin(2 * frequency_shifted * time)
    second = 2 * scale * frequency_shifted**2 * np.cos(2 * frequency_shifted * time)
    return inner**(-0.5), -0.5 * inner**(-1.5) * first, (
        0.75 * inner**(-2.5) * first**2 - 0.5 * inner**(-1.5) * second
    )


def compositions(total, width):
    if width == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, width - 1):
            yield (first, *rest)


def hierarchy_matrix(modes, depth):
    """Real symmetric H governing the scaled off-diagonal ADO: u' = -i H u.

    Each physical vacuum mode contributes the +i omega pole of C and the
    -i omega pole of C*. For S = sigma_z and the 01 component, similarity
    scaling of the unscaled HEOM gives adjacent-tier factors
    sqrt(2) * g * sqrt(n_k + 1). Tiers above depth are deleted.
    """
    frequencies = np.array([value for omega, _ in modes for value in (omega, -omega)])
    links = np.array([np.sqrt(2) * g for _, g in modes for _ in range(2)])
    width = len(frequencies)
    multi_indices = [
        state for tier in range(depth + 1) for state in compositions(tier, width)
    ]
    if len(multi_indices) != comb(depth + width, width):
        raise RuntimeError("Unexpected hierarchy size")
    state_index = {state: index for index, state in enumerate(multi_indices)}
    rows, columns, entries = [], [], []
    for index, state in enumerate(multi_indices):
        diagonal = np.dot(frequencies, state)
        rows.append(index)
        columns.append(index)
        entries.append(diagonal)
        if sum(state) == depth:
            continue
        for axis, n in enumerate(state):
            neighbor = state[:axis] + (n + 1,) + state[axis + 1:]
            other = state_index[neighbor]
            value = links[axis] * np.sqrt(n + 1)
            rows.extend((index, other))
            columns.extend((other, index))
            entries.extend((value, value))
    size = len(multi_indices)
    return coo_matrix((entries, (rows, columns)), shape=(size, size)).tocsr()


def heom_coherence(time, modes, depth):
    matrix = hierarchy_matrix(modes, depth)
    generator = -1j * matrix
    state = np.zeros(matrix.shape[0])
    state[0] = 1
    output = np.empty(len(time), dtype=np.complex128)
    output[0] = 1
    step = time[1] - time[0]
    # On each block compute the level-0 amplitude as psi(t/2)^T psi(t/2).
    # The transpose without conjugation follows because H is real symmetric.
    for start in range(1, len(time), 128):
        stop = min(start + 128, len(time))
        count = stop - start
        vectors = expm_multiply(
            generator, state, start=0, stop=count * step / 2,
            num=count + 1, traceA=0.0,
        )
        output[start:stop] = np.einsum("ij,ij->i", vectors[1:], vectors[1:])
        state = vectors[-1]
    if np.max(np.abs(output.imag)) > 5e-10 or abs(np.linalg.norm(state) - 1) > 5e-9:
        raise RuntimeError("Scaled hierarchy failed reality or norm check")
    return output.real


def reference_on_grids(evaluate, exact_kernel=None):
    diagnostics = []
    for step in NZ_STEPS:
        time = np.linspace(0, DURATION, round(DURATION / step) + 1)
        exact, first, second = evaluate(time)
        kernel = recover_kernel(time, first, second)
        computed = propagate(time, kernel)
        row = {
            "dt": step,
            "coherence_max_error": float(np.max(np.abs(exact - computed))),
        }
        if exact_kernel is not None:
            row["kernel_max_error"] = float(np.max(np.abs(kernel - exact_kernel(time))))
        diagnostics.append(row)
    errors = [row["coherence_max_error"] for row in diagnostics]
    ratio = errors[-2] / errors[-1]
    if not 3.5 < ratio < 4.5 or errors[-1] > 3e-5:
        raise RuntimeError(f"NZ propagation refinement failed: {diagnostics}")
    stride = round(PLOT_STEP / NZ_STEPS[-1])
    return time[::stride], exact[::stride], computed[::stride], kernel[::stride], diagnostics


def quadratic_fock_check():
    frequency, amplitude = QUADRATIC_BATH
    time = np.linspace(0, DURATION, 141)
    exact = quadratic_exact(time, frequency, amplitude)[0]
    errors = {}
    for dimension in (64, 96, 160, 192):
        n = np.arange(dimension)
        free = np.diag(frequency * n)
        pair = np.diag(amplitude / np.sqrt(2) * np.sqrt((n[:-2] + 1) * (n[:-2] + 2)), 2)
        pair += pair.T
        energy_plus, basis_plus = eigh(free + pair)
        energy_minus, basis_minus = eigh(free - pair)
        plus = basis_plus @ (basis_plus[0, :, None] * np.exp(-1j*energy_plus[:, None]*time))
        minus = basis_minus @ (basis_minus[0, :, None] * np.exp(-1j*energy_minus[:, None]*time))
        fock = np.sum(minus.conj()*plus, axis=0)
        errors[dimension] = float(np.max(np.abs(fock - exact)))
    if errors[192] > 1e-8:
        raise RuntimeError(f"Quadratic bath analytic/Fock check failed: {errors}")
    return errors


def tracerow(reference, curves, surrogate):
    time, exact, nz, kernel, diagnostics = reference
    return {
        "time": time, "exact": exact, "nz": nz, "kernel": kernel,
        "nz_checks": diagnostics, "heom": curves, "surrogate": surrogate,
        "heom_error_physical": {L: float(np.max(np.abs(y-exact))) for L, y in curves.items()},
        "heom_error_input": {L: float(np.max(np.abs(y-surrogate))) for L, y in curves.items()},
        "input_bias": float(np.max(np.abs(surrogate-exact))),
    }


def save_traces(output, traces, complete):
    for case, row in traces.items():
        columns = {
            "time": row["time"], "strict_nz_continuum": row["exact"],
            "nz_independent_convolution_step": row["nz"],
            "nz_kernel": row["kernel"], "exact_for_heom_input": row["surrogate"],
        }
        columns.update({f"heom_L{L}": y for L, y in row["heom"].items()})
        if case == "D":
            columns.update({f"restored_input_heom_L{L}": y for L, y in complete.items()})
        with (output / f"trace-{case}.csv").open("w", encoding="utf-8", newline="") as file:
            np.savetxt(file, np.column_stack(tuple(columns.values())), delimiter=",",
                       header=",".join(columns), comments="", fmt="%.12e")


def plot_comparison(output, traces, full):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0), sharex=True, sharey=True)
    titles = {
        "A": "A. Linear oscillator",
        "B": "B. Spin bath",
        "C": "C. Quadratic oscillator coupling",
        "D": "D. Second mode omitted",
    }
    colors = {2: "#c4822c", 6: "#2a8d77", 24: "#315da4"}
    styles = {2: (0, (5, 3)), 6: (0, (2, 2)), 24: "-"}
    for (case, row), ax in zip(traces.items(), axes.flat):
        time = row["time"]
        ax.plot(time, row["nz"], color="#1c222b", linewidth=2.9, label="NZ (numerical)")
        for depth in colors:
            if case == "A" and depth == 24:
                ax.plot(time, row["heom"][depth], "o", markersize=3.2, markevery=29,
                        fillstyle="none", color=colors[depth])
            else:
                ax.plot(time, row["heom"][depth], color=colors[depth], linestyle=styles[depth],
                        linewidth=1.45, label=f"HEOM $L={depth}$")
        if case == "B":
            ax.plot(time, row["heom"][1], "s", markersize=3.9, markevery=26,
                    fillstyle="none", color="#a13538", label="B, HEOM $L=1$")
        if case == "D":
            ax.plot(time, full[max(full)], "D", markersize=3.4, markevery=28,
                    fillstyle="none", color="#885296", label="D restored, HEOM $L=24$")
        ax.set_title(titles[case], loc="left", pad=9)
        ax.set_ylim(-0.31, 1.06)
        ax.set_xlim(0, DURATION)
        ax.grid(axis="y", color="#dce3eb", linewidth=0.7)
        ax.set_yticks((-0.25, 0, 0.25, 0.50, 0.75, 1.0))
    axes[0, 0].set_ylabel(r"Normalized coherence $f(t)$")
    axes[1, 0].set_ylabel(r"Normalized coherence $f(t)$")
    for ax in axes[1, :]:
        ax.set_xlabel(r"Time $t$ (model units)")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    b_handles, b_labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles + [b_handles[-1]], labels + [b_labels[-1]],
               loc="upper center", bbox_to_anchor=(0.5, 0.965),
               frameon=False, ncol=3, columnspacing=1.6)
    fig.subplots_adjust(left=0.087, right=0.98, bottom=0.10, top=0.83, hspace=0.30, wspace=0.12)
    fig.savefig(output / "heom-nz-dynamics.png", dpi=180, facecolor="white")
    plt.close(fig)


def plot_errors(output, traces, full):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.65), layout="constrained")
    colors = dict(zip(traces, ("#315da4", "#a13538", "#2a8d77", "#c4822c")))
    symbols = dict(zip(traces, ("o", "s", "^", "v")))
    labels = {"A": "A. Linear oscillator", "B": "B. Spin bath",
              "C": "C. Quadratic coupling", "D": "D. One mode omitted"}
    for name, row in traces.items():
        errors = dict(row["heom_error_physical"])
        if name == "B":
            special = errors.pop(1)
            axes[0].scatter([1], [special], facecolors="none", edgecolors=colors[name],
                            marker="s", s=31, linewidths=1.3, zorder=5)
            axes[0].annotate("B, $L=1$", (1, special), xytext=(3.2, 1.5e-13),
                             color=colors[name], fontsize=9.5,
                             arrowprops={"arrowstyle": "-", "color": colors[name], "lw": 0.8})
        axes[0].semilogy(list(errors), list(errors.values()), color=colors[name],
                        marker=symbols[name], linewidth=1.4, markersize=4.5, label=labels[name])
    axes[0].semilogy(list(full), list(full.values()), color="#885296", marker="D",
                    linestyle="--", linewidth=1.4, markersize=4.0, label="D. Second mode restored")
    for name, label in (("A", "A, B, D: shared input"), ("C", "C: linear surrogate")):
        errors = traces[name]["heom_error_input"]
        axes[1].semilogy(list(errors), list(errors.values()), color=colors[name],
                        marker=symbols[name], linewidth=1.4, markersize=4.5, label=label)
    axes[0].set_title("Error against the physical bath", loc="left")
    axes[1].set_title("Error against the supplied bath model", loc="left")
    for side, ax in enumerate(axes):
        ax.set_xlabel(r"Hierarchy cutoff $L$")
        ax.set_ylabel(r"Maximum absolute error $\max_t|\Delta f|$")
        ax.set_xticks((1, 4, 8, 12, 16, 20, 24))
        ax.set_ylim(5e-16, 6)
        ax.grid(axis="y", color="#dce3eb", linewidth=0.7)
        ax.legend(frameon=False, fontsize=9.3, loc="lower right" if side == 0 else "lower left")
    fig.savefig(output / "heom-nz-convergence.png", dpi=180, facecolor="white")
    plt.close(fig)


def configure_figures():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "mathtext.fontset": "dejavusans",
    })


def check_curve(values, reference, reported_error):
    error = np.max(np.abs(values - reference))
    if not np.isclose(error, reported_error, rtol=0, atol=2e-12):
        raise ValueError(f"Retained curve maximum error {error} != {reported_error}")


def load_retained(run):
    """Verify the archived curves and use them directly to regenerate the figures."""
    report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    duration = report["time_window"][1]
    step = report["heom_output_step"]
    expected_grid = np.linspace(0, duration, round(duration / step) + 1)
    data = {case: np.genfromtxt(run / f"trace-{case}.csv", delimiter=",", names=True)
            for case in ("A", "B", "C", "D")}
    traces = {}
    for case, columns in data.items():
        if not np.allclose(columns["time"], expected_grid, rtol=0, atol=2e-12):
            raise ValueError(f"Time grid does not match the archive metadata for {case}")
        if any(not np.all(np.isfinite(columns[name])) for name in columns.dtype.names):
            raise ValueError(f"Nonfinite values in case {case}")
        trace = {
            "time": columns["time"],
            "nz": columns["nz_independent_convolution_step"],
            "heom": {depth: columns[f"heom_L{depth}"] for depth in LEVELS},
        }
        for key, reference_name in (
            ("heom_error_physical", "strict_nz_continuum"),
            ("heom_error_input", "exact_for_heom_input"),
        ):
            errors = {depth: report["cases"][case][key][str(depth)] for depth in LEVELS}
            for depth, values in trace["heom"].items():
                check_curve(values, columns[reference_name], errors[depth])
            trace[key] = errors
        traces[case] = trace

    columns = data["D"]
    complete = {depth: columns[f"restored_input_heom_L{depth}"] for depth in FULL_LEVELS}
    full_errors = {depth: report["full_D_error"][str(depth)] for depth in FULL_LEVELS}
    for depth, values in complete.items():
        check_curve(values, columns["strict_nz_continuum"], full_errors[depth])
    return traces, complete, full_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--from-results", type=Path,
                        help="render from a directory containing the retained CSVs and metrics")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    configure_figures()
    if args.from_results is not None:
        traces, complete, full_errors = load_retained(args.from_results)
        plot_comparison(output, traces, complete)
        plot_errors(output, traces, full_errors)
        print("Validated retained HEOM curve errors and rendered both figures.")
        return

    references = {
        "A": reference_on_grids(lambda t: gaussian_exact(t, SINGLE)),
        "B": reference_on_grids(lambda t: spin_exact(t, *SINGLE[0]),
                                lambda t: 4 * SINGLE[0][1]**2 * np.cos(SINGLE[0][0] * t)),
        "C": reference_on_grids(lambda t: quadratic_exact(t, *QUADRATIC_BATH)),
        "D": reference_on_grids(lambda t: gaussian_exact(t, DOUBLE)),
    }
    time = references["A"][0]
    if not all(np.array_equal(time, ref[0]) for ref in references.values()):
        raise RuntimeError("NZ and HEOM output grids disagree")
    fock_errors = quadratic_fock_check()
    print(f"NZ step and Fock checks passed: {fock_errors}", flush=True)

    curves_single = {L: heom_coherence(time, SINGLE, L) for L in LEVELS}
    curves_quadratic = {L: heom_coherence(time, QUADRATIC_SURROGATE, L) for L in LEVELS}
    complete = {L: heom_coherence(time, DOUBLE, L) for L in FULL_LEVELS}
    print("Finished the one-mode, surrogate and full two-mode HEOM runs.", flush=True)
    gaussian_single = gaussian_exact(time, SINGLE)[0]
    quadratic_surrogate = gaussian_exact(time, QUADRATIC_SURROGATE)[0]
    traces = {
        "A": tracerow(references["A"], curves_single, gaussian_single),
        "B": tracerow(references["B"], curves_single, gaussian_single),
        "C": tracerow(references["C"], curves_quadratic, quadratic_surrogate),
        "D": tracerow(references["D"], curves_single, gaussian_single),
    }
    complete_errors = {
        L: float(np.max(np.abs(y - traces["D"]["exact"]))) for L, y in complete.items()
    }
    if (traces["A"]["heom_error_input"][24] > 1e-6
            or traces["C"]["heom_error_input"][24] > 1e-6
            or complete_errors[24] > 1e-4):
        raise RuntimeError("High-tier HEOM did not reach the Gaussian analytical control")
    if min(traces[key]["input_bias"] for key in ("B", "C", "D")) < 0.1:
        raise RuntimeError("A model mismatch is too small to demonstrate the intended contrast")

    save_traces(output, traces, complete)
    numerical_keys = ("nz_checks", "heom_error_physical", "heom_error_input", "input_bias")
    diagnostic = {
        "time_window": [0, DURATION], "heom_output_step": PLOT_STEP,
        "single_bath_modes": SINGLE, "quadratic_bath_frequency_and_amplitude": QUADRATIC_BATH,
        "quadratic_bath_linear_surrogate_modes": QUADRATIC_SURROGATE, "full_D_modes": DOUBLE,
        "cases": {case: {key: row[key] for key in numerical_keys} for case, row in traces.items()},
        "full_D_error": complete_errors, "quadratic_fock_error": fock_errors,
    }
    (output / "metrics.json").write_text(
        json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    plot_comparison(output, traces, complete)
    plot_errors(output, traces, complete_errors)
    print(json.dumps(diagnostic), flush=True)


if __name__ == "__main__":
    main()
