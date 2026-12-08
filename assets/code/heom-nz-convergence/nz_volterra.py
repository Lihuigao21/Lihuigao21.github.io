"""Scalar Nakajima-Zwanzig equation on a uniform time grid."""

import numpy as np


def _grid_step(time):
    grid = np.asarray(time, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)):
        raise ValueError("time must be a finite one-dimensional grid with at least two points")
    step = grid[1] - grid[0]
    if grid[0] != 0 or step <= 0 or not np.allclose(np.diff(grid), step, rtol=1e-10, atol=0):
        raise ValueError("time must start at zero and have a positive uniform step")
    return grid.size, step


def _validated_values(values, size, name):
    array = np.asarray(values)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite array matching time")
    return array


def recover_kernel(time, phi_prime, phi_second):
    """Solve K = -phi_second - K * phi_prime with trapezoid quadrature.

    The relation follows from phi' = -K * phi and phi(0) = 1,
    where * denotes a causal convolution. For a centered bath phi'(0) = 0.
    """
    size, step = _grid_step(time)
    phi_prime = _validated_values(phi_prime, size, "phi_prime")
    phi_second = _validated_values(phi_second, size, "phi_second")
    kernel = np.empty(size, dtype=np.result_type(phi_prime, phi_second, np.float64))
    kernel[0] = -phi_second[0]

    # The upper endpoint of the convolution is proportional to K(t).
    endpoint_factor = 1 + 0.5 * step * phi_prime[0]
    for index in range(1, size):
        history = np.dot(kernel[1:index], phi_prime[index - 1:0:-1])
        lower_endpoint = 0.5 * kernel[0] * phi_prime[index]
        kernel[index] = (-phi_second[index] - step * (lower_endpoint + history)) / endpoint_factor
    return kernel


def propagate(time, kernel):
    """Solve c' = -K * c with c(0) = 1 by trapezoid quadrature and integration."""
    size, step = _grid_step(time)
    kernel = _validated_values(kernel, size, "kernel")
    correlation = np.empty(size, dtype=np.result_type(kernel, np.float64))
    correlation[0] = 1
    derivative = 0.0

    # The upper convolution endpoint contains the new c(t), solved implicitly.
    endpoint_coefficient = 0.5 * step * kernel[0]
    endpoint_factor = 1 + 0.5 * step * endpoint_coefficient
    for index in range(1, size):
        history = np.dot(correlation[1:index], kernel[index - 1:0:-1])
        lower_endpoint = 0.5 * kernel[index] * correlation[0]
        partial_derivative = -step * (lower_endpoint + history)
        correlation[index] = (
            correlation[index - 1] + 0.5 * step * (derivative + partial_derivative)
        ) / endpoint_factor
        derivative = partial_derivative - endpoint_coefficient * correlation[index]
    return correlation
