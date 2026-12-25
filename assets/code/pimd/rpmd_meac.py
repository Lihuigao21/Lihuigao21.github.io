"""PIMD XII. Run with Python, NumPy and Matplotlib. No trajectory input.

Unit oscillator, connected q^2. Spectral masses are cosine coefficients.
Output: two figures in the current directory and diagnostics on stdout.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


BETA = 8.0
FRACTIONS = np.linspace(0, 0.5, 17)
STATIC = 0.25 / np.sinh(BETA / 2)**2
LINE = 0.5 / (BETA * np.tanh(BETA / 2))
TOTAL = STATIC + LINE


def kernel(fractions, frequencies):
    """Imaginary-time response to unit Kubo cosine masses, including DC."""
    scaled = BETA * np.asarray(frequencies)[None, :]
    position = np.asarray(fractions)[:, None]
    factor = np.divide(scaled, -2 * np.expm1(-scaled),
                       out=np.full_like(scaled, 0.5), where=scaled != 0)
    return factor * (np.exp(-position * scaled) + np.exp((position - 1) * scaled))


def imaginary(fractions):
    """Independent quantum input from the Gaussian position correlator."""
    position = np.cosh(BETA * (0.5 - fractions)) / (2 * np.sinh(BETA / 2))
    return 2 * position**2


def prior(cutoff):
    indices = np.arange(cutoff + 1)
    squared = 1 + (2 * np.pi * indices / BETA)**2
    masses = np.where(indices == 0, 1., 2.) / (BETA * squared)**2
    frequencies = np.r_[0., 2 * np.sqrt(squared)]
    weights = np.r_[masses.sum(), masses]
    assert 0 <= TOTAL - weights.sum() <= 4 * BETA**2 / (3 * (2*np.pi)**4 * cutoff**3)
    return frequencies, weights / weights.sum()


def fit(matrix, target, model):
    """Newton solve of the normalized entropy dual with alpha=1."""
    identity = np.eye(len(target))
    log_model = np.log(model)

    def evaluate(dual):
        logits = log_model + matrix.T @ dual
        maximum = np.max(logits)
        factors = np.exp(logits - maximum)
        probabilities = factors / factors.sum()
        objective = maximum + np.log(factors.sum()) + dual @ (0.5 * dual - target)
        return objective, probabilities

    dual = np.zeros_like(target)
    for iteration in range(100):
        objective, probabilities = evaluate(dual)
        prediction = matrix @ probabilities
        gradient = dual + prediction - target
        if np.max(np.abs(gradient)) < 1e-7:
            return probabilities
        centered = matrix - prediction[:, None]
        hessian = identity + (centered * probabilities) @ centered.T
        step = np.linalg.solve(hessian, gradient)
        scale = 1.
        while scale > 1e-14:
            trial = dual - scale * step
            if evaluate(trial)[0] <= objective - 1e-4 * scale * (gradient @ step) + 1e-13:
                dual = trial
                break
            scale *= 0.5
        else:
            raise RuntimeError('Line search failed')
    raise RuntimeError('Stationarity tolerance not reached')


def correlation(times, frequencies, weights):
    return np.cos(np.outer(times, frequencies)) @ weights


def plot_pair(name, panels):
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), layout='constrained')
    for axis, (title, xlabel, ylabel, curves) in zip(axes, panels):
        for values, ordinate, label, style, color in curves:
            axis.plot(values, ordinate, style, color=color, lw=2, ms=5, label=label)
        axis.set_title(title, loc='left', weight='bold', fontsize=12)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.margins(x=0.015)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=0.22)
        axis.legend(frameon=False, fontsize=9, ncol=3, loc='upper center',
                    bbox_to_anchor=(0.5, 1.01))
        lower, upper = axis.get_ylim()
        axis.set_ylim(lower, upper + (upper - lower) * 0.21)
    figure.savefig(Path(name + '.png'), dpi=220)
    plt.close(figure)


def main():
    data = imaginary(FRACTIONS)
    np.testing.assert_allclose(data, kernel(FRACTIONS, [0., 2.]) @ [STATIC, LINE], atol=1e-14)
    times = np.linspace(0, 2 * np.pi, 801)
    exact = STATIC + LINE * np.cos(2 * times)
    print('Exact: DC, line, quarter period, G(0)', STATIC, LINE, exact[200], data[0])
    for cutoff in (64, 128, 256):
        frequencies, model = prior(cutoff)
        design = TOTAL * kernel(FRACTIONS, frequencies)
        raw = correlation(times, frequencies, TOTAL * model)
        for tolerance in (1e-2, 1e-3):
            sigma = data[0] * tolerance
            fitted = fit(design / sigma, data / sigma, model)
            recovered = correlation(times, frequencies, TOTAL * fitted)
            np.testing.assert_allclose(recovered[0], TOTAL, atol=1e-14, rtol=0)
            print(f'cutoff={cutoff} tolerance={tolerance:g}')
            for name, weights, curve in [('prior', model, raw), ('fit', fitted, recovered)]:
                discrepancy = np.max(np.abs(design @ weights - data)) / data[0]
                error = np.max(np.abs(curve - exact))
                print(f'{name} DC={TOTAL*weights[0]:.8f} line={TOTAL*weights[1]:.8f} '
                      f'quarter={curve[200]:.8f} max_G_rel={discrepancy:.8g} max_C_abs={error:.8g}')
    blue, orange, green = '#225b8b', '#c05215', '#00806a'
    plot_pair('rpmd-meac', [
        ('A   Equilibrium input', r'Imaginary-time fraction $\lambda/\beta$', r'$G(\lambda)$', [
            (FRACTIONS, design @ model, 'RPMD prediction', '--', orange),
            (FRACTIONS, design @ fitted, 'Entropy fit', '-', green),
            (FRACTIONS, data, 'Input', '.', blue)]),
        ('B   Real time, withheld from the fit', r'Time $t/\pi$', r'$C_K(t)$', [
            (times/np.pi, raw, 'RPMD', '--', orange),
            (times/np.pi, recovered, 'Entropy fit', '-', green),
            (times[::20]/np.pi, exact[::20], 'Quantum', '.', blue)])])
    shift = 0.02
    split = kernel(FRACTIONS, [0., 2-shift, 2+shift]) @ [STATIC, LINE/2, LINE/2]
    difference = (split - data) / data[0]
    cycles = np.arange(51)
    single = STATIC + LINE * np.ones_like(cycles)
    double = STATIC + LINE * np.cos(shift * np.pi * cycles)
    np.testing.assert_allclose(double, correlation(cycles * np.pi, [0., 2-shift, 2+shift],
                                                   [STATIC, LINE/2, LINE/2]), atol=1e-13)
    print('Split: max_G_rel, scaled L2, single and split at 50 pi:',
          abs(difference).max(), np.linalg.norm(difference)/1e-3, single[-1], double[-1])
    plot_pair('meac-doublet', [
        ('A   What the 17 samples can see', r'Imaginary-time fraction $\lambda/\beta$',
         r'$10^6\,\Delta G/G(0)$', [(FRACTIONS, 1e6*difference, 'Doublet minus single line', 'o-', green)]),
        ('B   Once per period of the original line', r'Period number $n$  ($t=n\pi$)', r'$C_K(n\pi)$', [
            (cycles, single, 'Single line', '-', blue),
            (cycles, double, 'Doublet', '--', orange)])])


if __name__ == '__main__':
    main()
