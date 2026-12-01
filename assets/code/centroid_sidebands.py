"""Reproduce the principal two-bead centroid, electronic, and barrier checks."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from scipy.signal import find_peaks


A = D = 0.5
TIME = np.linspace(0.0, 64 * np.pi, 32769)


def stable_well(strength, mass, width="dynamic"):
    def force(_, state):
        centroid, velocity, internal, internal_velocity = state
        width_squared = D**2 / 2 if width == "static" else internal**2
        acceleration = -centroid - 4 * strength * centroid**3 - 12 * strength * centroid * width_squared
        internal_force = -9 * internal - 4 * strength * internal**3 - 12 * strength * centroid**2 * internal
        if width == "dynamic":
            return velocity, acceleration, internal_velocity, internal_force / mass
        return velocity, acceleration, 0.0, 0.0

    sol = solve_ivp(
        force, (0, TIME[-1]), [A, 0, D if width == "dynamic" else 0, 0],
        t_eval=TIME, method="DOP853", rtol=2e-12, atol=2e-14, max_step=0.05,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


def first_order(time, internal_frequency, width="dynamic"):
    effective_width = 0.0 if width == "zero" else D
    shape = -(3 * A**3 + 6 * A * effective_width**2) * time * np.sin(time) / 2
    shape += A**3 / 8 * (np.cos(3 * time) - np.cos(time))
    if width == "dynamic":
        for sideband in (2 * internal_frequency - 1, 2 * internal_frequency + 1):
            shape += 3 * A * D**2 / (sideband**2 - 1) * (np.cos(sideband * time) - np.cos(time))
    return shape


def cycle_end(trace):
    centroid, velocity = trace[:2]
    if abs(velocity[-1]) < 1e-10 and centroid[-1] > 0:
        return TIME[-1]
    maxima = np.flatnonzero((velocity[:-1] > 0) & (velocity[1:] <= 0) & (centroid[:-1] > 0))
    index = maxima[31]
    fraction = velocity[index] / (velocity[index] - velocity[index + 1])
    return TIME[index] + fraction * (TIME[index + 1] - TIME[index])


def line_power(trace, duration, bin_index):
    interior = TIME < duration
    time = np.r_[TIME[interior], duration]
    position = np.r_[trace[0, interior], np.interp(duration, TIME, trace[0])]
    transformed = np.trapezoid(position * np.exp(-2j * np.pi * bin_index * time / duration), time)
    return 2 * abs(transformed / duration)**2


def electronic_population(trace, gap, coupling):
    trajectory = CubicHermiteSpline(TIME, trace[0], trace[1])
    duration = TIME[-1]

    def rhs(time, amplitudes):
        phase = np.exp(1j * gap * time)
        off_diagonal = coupling * np.sin(np.pi * time / duration)**2 * trajectory(time)
        return -1j * off_diagonal * np.array([phase.conjugate() * amplitudes[1], phase * amplitudes[0]])

    sol = solve_ivp(
        rhs, (0, duration), [1.0 + 0j, 0j], t_eval=[duration],
        method="DOP853", rtol=2e-12, atol=2e-17, max_step=0.02,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return abs(sol.y[1, -1])**2


def barrier(mass, width="dynamic", step=0.0005, quartic=0.25):
    time = np.linspace(0.0, 12.0, 6001)
    state = np.array([1e-7, 0.0, 0.0 if width == "zero" else 0.2, 0.0])
    trace = np.empty((len(time), 4))
    trace[0] = state
    stride = round((time[1] - time[0]) / step)

    def rhs(value):
        centroid, velocity, internal, internal_velocity = value
        width_squared = 0.2**2 / 2 if width == "static" else internal**2
        acceleration = (1 - 3 * quartic * width_squared) * centroid - quartic * centroid**3
        internal_force = -3 * internal - quartic * (internal**3 + 3 * centroid**2 * internal)
        if width == "dynamic":
            return np.array([velocity, acceleration, internal_velocity, internal_force / mass])
        return np.array([velocity, acceleration, 0.0, 0.0])

    for index in range(1, (len(time) - 1) * stride + 1):
        slope1 = rhs(state)
        slope2 = rhs(state + 0.5 * step * slope1)
        slope3 = rhs(state + 0.5 * step * slope2)
        slope4 = rhs(state + step * slope3)
        state += step * (slope1 + 2 * slope2 + 2 * slope3 + slope4) / 6
        if index % stride == 0:
            trace[index // stride] = state
    return time, trace


def barrier_readout(time, trace):
    centroid, velocity, internal = trace[:, :3].T
    fit = time >= 2.0
    centered = time[fit] - 7.0
    denominator = np.trapezoid(centered**2, time[fit])

    def slope_error(rate):
        logarithm = np.log(centroid[fit] + velocity[fit] / rate)
        return np.trapezoid(centered * logarithm, time[fit]) / denominator - rate

    rate = brentq(slope_error, 0.9, 1.05)
    residual = (centroid / (centroid[0] * np.cosh(rate * time)) - 1)[:-1]
    window = np.hanning(len(time))[:-1]
    window /= window.sum()
    size = len(window) * 64
    amplitude = 2 * abs(np.fft.rfft(window * (residual - np.dot(window, residual)), n=size))
    raw = abs(np.fft.rfft(window * centroid[:-1], n=size))**2
    omega = 2 * np.pi * np.fft.rfftfreq(size, time[1] - time[0])
    band = (omega >= 2.0) & (omega <= 6.5)
    peak = np.flatnonzero(band)[amplitude[band].argmax()]
    candidates, metrics = find_peaks(raw[band], prominence=0)
    prominent = np.count_nonzero(metrics["prominences"] >= 0.05 * raw[band][candidates])
    idx = np.flatnonzero(internal[:-1] * internal[1:] < 0)
    zeroes = time[idx] - internal[idx] * (time[1] - time[0]) / (internal[idx + 1] - internal[idx])
    twice_frequency = 2 * np.pi / np.mean(np.diff(zeroes)) if len(zeroes) > 1 else np.nan
    return rate, twice_frequency, omega[peak], 100 * amplitude[peak], prominent


def main():
    strength = 4e-4
    weak = 2.5e-5
    harmonic = A * np.cos(TIME)
    static_trace = stable_well(weak, 1.0, "static")
    for mass in (1.0, 9 / 16):
        frequency = 3 / np.sqrt(mass)
        trace = stable_well(strength, mass)
        duration = cycle_end(trace)
        carrier = line_power(trace, duration, 32)
        leading_trace = stable_well(weak, mass)
        first = first_order(TIME, frequency)
        response = (leading_trace[0] - harmonic) / weak
        sidebands = (2 * frequency - 1, 2 * frequency + 1)
        basis = np.column_stack(
            [np.cos(TIME), TIME * np.sin(TIME), np.cos(3 * TIME)]
            + [np.cos(sideband * TIME) for sideband in sidebands]
        )
        coefficients = np.linalg.lstsq(basis, response, rcond=None)[0][-2:]
        print(f"well mass={mass:g}, carrier={64*np.pi/duration:.9f}, "
              f"weak response error={np.linalg.norm(response-first)/np.linalg.norm(first):.4%}")
        for sideband, coefficient in zip(sidebands, coefficients):
            position_ratio = line_power(trace, duration, round(32 * sideband)) / carrier
            theory_ratio = (3 * strength * D**2 / (sideband**2 - 1))**2
            population = electronic_population(leading_trace, sideband, 0.01)
            background = electronic_population(static_trace, sideband, 0.01)
            drive = np.sin(np.pi * TIME / TIME[-1])**2 * (harmonic + weak * first)
            theory_population = abs(0.01 * np.trapezoid(drive * np.exp(1j * sideband * TIME), TIME))**2
            print(f"  s={sideband:g}, power ratio={position_ratio:.8e} (theory {theory_ratio:.8e}), "
                  f"c_s={coefficient:.9f}, electronic={population:.8e}, "
                  f"perturbation={theory_population:.8e}, static={background:.3e}")

    time, zero = barrier(1.0, "zero")
    fit = (time >= 2) & (time <= 8)
    pole = np.median(np.arccosh(zero[fit, 0] / zero[0, 0]) / time[fit])
    print(f"barrier no-width growth={pole:.7f}")
    for mass in (1.0, 0.5):
        rate, twice_frequency, peak, percent, raw_peak_count = barrier_readout(*barrier(mass))
        print(f"barrier mass={mass:g}, growth={rate:.6f}, 2nu={twice_frequency:.4f}, "
              f"modulation peak={peak:.3f} ({percent:.4f}%), prominent raw peaks={raw_peak_count}")


if __name__ == "__main__":
    main()
