"""Reproduce the exact NZ vs Born NZ2 benchmarks (hbar=1)."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from nz_volterra import propagate, recover_kernel


ID2 = np.eye(2, dtype=complex)
SYZ = np.diag([1, -1]).astype(complex)
SYX = np.array([[0, 1], [1, 0]], dtype=complex)
LOWER = np.array([[0, 0], [1, 0]], dtype=complex)
EXCITED = np.diag([1, 0]).astype(complex)
VACUUM_SPIN = np.diag([0, 1]).astype(complex)
VACUUM_MODE = EXCITED
IA = np.eye(4, dtype=complex)
E01 = IA[:, 1]
RHO_E = EXCITED.ravel()
G = 0.60
OMEGA = 1.0
DELTA = 1.1
GAMMA = 0.8
KICK_RATE = 0.4
KICK_ANGLE = 1.2
DT = 0.01
TMAX = 14


def commutator_generator(hamiltonian):
    identity = np.eye(len(hamiltonian))
    return -1j * (np.kron(hamiltonian, identity) - np.kron(identity, hamiltonian.T))


def integrate(generator, initial, time):
    rows, cols = initial.shape
    result = solve_ivp(
        lambda _, state: (generator @ state.reshape(rows, cols)).ravel(),
        (0, time[-1]), initial.astype(complex).ravel(),
        t_eval=time, method="DOP853", rtol=2e-12, atol=2e-14,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T.reshape(len(time), rows, cols)


def max_error(first, second):
    return float(np.max(np.abs(first - second)))


def compare_generators(l0, li, embed, read, time):
    """Apply exact and free Q propagation, then check exact against full evolution."""
    liouville = l0 + li
    q = np.eye(len(l0)) - embed @ read
    np.testing.assert_allclose(read @ embed, IA, atol=1e-14)
    np.testing.assert_allclose(read @ li @ embed, 0, atol=1e-14)
    np.testing.assert_allclose(q @ l0 @ embed, 0, atol=1e-14)
    np.testing.assert_allclose(read @ l0 @ q, 0, atol=1e-14)
    feedback = read @ liouville @ q
    drive = q @ liouville @ embed
    current = read @ liouville @ embed
    exact_internal = q @ liouville @ q
    free_internal = q @ l0 @ q
    initial = np.vstack((IA, np.zeros_like(embed)))
    propagated, kernels = [], []
    for internal in (exact_internal, free_internal):
        lifted = np.block([[current, feedback], [drive, internal]])
        dynamics = integrate(lifted, initial, time)[:, :4]
        kernels.append(-feedback @ integrate(internal, drive, time))
        propagated.append(dynamics)
    strict, born = propagated
    direct = read @ integrate(liouville, embed, time)
    checks = dict(
        exact_nz_vs_full_map=max_error(strict, direct),
        nz_vs_nz2_full_map=max_error(strict, born),
        kernel_gap_full_map=max_error(*kernels),
    )
    assert checks["exact_nz_vs_full_map"] < 5e-10, checks
    for dynamics in (strict, born):
        np.testing.assert_allclose(dynamics[:, 0] + dynamics[:, 3],
                                   np.tile([1, 0, 0, 1], (len(time), 1)), atol=2e-10)
    return strict, born, *kernels, checks


def quantum_model(h0, hi, bath_state, time):
    embed = np.column_stack([np.kron(unit.reshape(2, 2), bath_state).ravel() for unit in IA])
    read = np.column_stack([
        np.trace(unit.reshape(2, 2, 2, 2), axis1=1, axis2=3).ravel()
        for unit in np.eye(16)
    ])
    return compare_generators(
        commutator_generator(h0), commutator_generator(hi), embed, read, time,
    )


def random_telegraph(time):
    system = commutator_generator(DELTA / 2 * SYX)
    coupling = commutator_generator(G * SYZ)
    flip = GAMMA / 2 * IA
    l0 = np.block([[system - flip, flip], [flip, system - flip]])
    li = np.block([[coupling, np.zeros_like(coupling)],
                   [np.zeros_like(coupling), -coupling]])
    return compare_generators(l0, li, 0.5 * np.vstack([IA, IA]), np.hstack([IA, IA]), time)


def harmonic_oscillator(time):
    diagnostics = []
    for subdivisions in (1, 2, 4, 8, 16):
        fine = np.linspace(0, TMAX, (len(time) - 1) * subdivisions + 1)
        minus_log_f = (4 * G**2 / OMEGA**2) * (1 - np.cos(OMEGA * fine))
        exact = np.exp(-minus_log_f)
        slope = -(4 * G**2 / OMEGA) * np.sin(OMEGA * fine)
        curvature = -4 * G**2 * np.cos(OMEGA * fine)
        kernel = recover_kernel(fine, exact * slope, exact * (curvature + slope**2))
        born_kernel = 4 * G**2 * np.cos(OMEGA * fine)
        strict = propagate(fine, kernel)
        born = propagate(fine, born_kernel)
        diagnostics.append({
            "dt": float(fine[1] - fine[0]),
            "exact_nz_vs_analytic": max_error(strict, exact),
            "nz2_vs_analytic": max_error(born, spin_formula(fine)),
        })
    error = diagnostics[-1]
    assert max(error["exact_nz_vs_analytic"], error["nz2_vs_analytic"]) < 2e-6, error
    for previous, current in zip(diagnostics, diagnostics[1:]):
        assert 3.8 < previous["exact_nz_vs_analytic"] / current["exact_nz_vs_analytic"] < 4.2
        assert 3.8 < previous["nz2_vs_analytic"] / current["nz2_vs_analytic"] < 4.2
    stride = slice(None, None, subdivisions)
    return strict[stride], born[stride], kernel[stride], born_kernel[stride], diagnostics


def spin_formula(time):
    frequency_squared = OMEGA**2 + 4 * G**2
    return (OMEGA**2 + 4 * G**2 * np.cos(np.sqrt(frequency_squared) * time)) / frequency_squared


def main(output):
    time = np.linspace(0, TMAX, round(TMAX / DT) + 1)
    trials, checks, kernels = {}, {}, {"t": time}
    trials["rt"] = random_telegraph(time)
    trials["mix"] = quantum_model(
        DELTA / 2 * np.kron(SYX, ID2) + OMEGA / 2 * np.kron(ID2, SYZ),
        G * np.kron(SYZ, SYZ), ID2 / 2, time,
    )
    trials["spin"] = quantum_model(
        OMEGA / 2 * np.kron(ID2, SYZ), G * np.kron(SYZ, SYX), VACUUM_SPIN, time,
    )
    photon_lower = LOWER.T
    exchange = np.kron(LOWER.T, photon_lower) + np.kron(LOWER, photon_lower.T)
    trials["jc"] = quantum_model(np.zeros_like(exchange), G * exchange, VACUUM_MODE, time)
    for label, values in trials.items():
        checks[label] = values[-1]
    for label in ("rt", "mix", "spin"):
        assert checks[label]["nz_vs_nz2_full_map"] < 5e-10, checks[label]
        assert checks[label]["kernel_gap_full_map"] < 5e-10, checks[label]

    curves = {}
    for label in ("rt", "mix"):
        curves[label] = [(evolution @ RHO_E)[:, 0].real for evolution in trials[label][:2]]
    curves["spin"] = [(evolution @ E01)[:, 1].real for evolution in trials["spin"][:2]]
    for values in curves["spin"]:
        np.testing.assert_allclose(values, spin_formula(time), atol=1e-10)
    for name, suffix in (("jc_coh", 1), ("jc_pop", 0)):
        state = E01 if name == "jc_coh" else RHO_E
        curves[name] = [(evolution @ state)[:, suffix].real for evolution in trials["jc"][:2]]
        for method, kernel in zip(("nz", "nz2"), trials["jc"][2:4]):
            kernels[f"{name}_{method}"] = (kernel @ state)[:, suffix].real
    np.testing.assert_allclose(curves["jc_coh"][0], np.cos(G * time), atol=1e-10)
    np.testing.assert_allclose(curves["jc_coh"][1], np.cos(G * time), atol=1e-10)
    np.testing.assert_allclose(curves["jc_pop"][0], np.cos(G * time)**2, atol=1e-10)
    np.testing.assert_allclose(curves["jc_pop"][1], np.cos(np.sqrt(2) * G * time), atol=1e-10)
    np.testing.assert_allclose(kernels["jc_pop_nz"], 2 * G**2 * np.cos(np.sqrt(2) * G * time), atol=1e-10)
    np.testing.assert_allclose(kernels["jc_pop_nz2"], 2 * G**2, atol=1e-10)

    # Covariance kappa*delta(t-s). For Pauli Z, the unitary phase difference is twice the kick.
    kappa = KICK_RATE * KICK_ANGLE**2
    born_white = np.exp(-2 * kappa * time)
    curves["gauss"] = [np.exp(-0.5 * (4 * kappa * time)), born_white]
    curves["poisson"] = [np.exp(KICK_RATE * time * (np.cos(2 * KICK_ANGLE) - 1)), born_white]
    oscillator = harmonic_oscillator(time)
    curves["osc"] = oscillator[:2]
    kernels["osc_nz"], kernels["osc_nz2"] = oscillator[2:4]
    checks["oscillator_dt_refinement"] = oscillator[-1]

    traces = {"t": time}
    metrics = {}
    for label in ("rt", "mix", "spin", "gauss", "poisson", "jc_coh", "jc_pop", "osc"):
        exact, born = curves[label]
        traces[f"{label}_nz"], traces[f"{label}_nz2"] = exact, born
        index = np.argmax(np.abs(exact - born))
        metrics[label] = {
            "max_absolute_difference": max_error(exact, born), "time_of_max": float(time[index]),
            "min_nz": float(exact.min()), "min_nz2": float(born.min()),
        }
    for label in ("poisson", "jc_pop", "osc"):
        assert metrics[label]["max_absolute_difference"] > 0.1, metrics[label]
    payload = dict(
        parameters=dict(g=G, omega=OMEGA, Delta=DELTA, gamma=GAMMA, kick_rate=KICK_RATE,
                        kick_angle=KICK_ANGLE, white_covariance_strength=kappa, dt=DT, t_max=TMAX),
        metrics=metrics, checks=checks,
    )
    for filename, columns in (("traces.csv", traces), ("kernels.csv", kernels)):
        np.savetxt(output / filename, np.column_stack(list(columns.values())),
                   delimiter=",", header=",".join(columns), comments="", fmt="%.15g")
    (output / "metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    for label, values in metrics.items():
        print(f"{label:8s} {values['max_absolute_difference']:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    main(args.output_dir)
