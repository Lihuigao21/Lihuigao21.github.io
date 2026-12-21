"""Eight-bead oscillator test of Zeng & Manolopoulos, Eqs. (14)-(17).
Requires NumPy, SciPy and Matplotlib. Writes eco-springs.png and .csv in cwd.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = 8
modes = np.arange(1, P // 2 + 1)
copies = np.array([2., 2., 2., 1.])
trotter = 2 * P * np.sin(np.pi * modes / P)


def exact(x):
    """Mean squared radius in units of beta*hbar**2/m, including x=0."""
    x = np.asarray(x, dtype=float)
    safe = np.where(np.abs(x) < 0.05, 1., x)
    regular = (0.5 * safe / np.tanh(0.5 * safe) - 1) / safe**2
    small = 1/12 - x**2/720 + x**4/30240 - x**6/1209600
    return np.where(np.abs(x) < 0.05, small, regular)


def error(x, y):
    return (1 / (x[:, None]**2 + y**2)) @ copies / exact(x) - 1


def fit(limit):
    t, w = roots_legendre(128)
    x = (1 + t) * limit / 2
    # Positive ordered frequencies via nonnegative gaps. Ties are allowed.
    def residual(gaps):
        return np.sqrt(w/2) * error(x, np.cumsum(gaps))

    result = least_squares(residual, np.diff(np.r_[0., trotter]),
                           bounds=(0., np.inf), ftol=1e-14, xtol=1e-14,
                           gtol=1e-14, max_nfev=3000)
    assert result.success
    return np.cumsum(result.x)


def check_matrix(y):
    # Kappa = K/(m*omega_P**2), assembled in bead coordinates.
    full = np.r_[0., y, y[-2::-1]]
    row = np.fft.ifft((full / P)**2).real
    K = np.array([np.roll(row, j) for j in range(P)])
    assert np.max(np.abs(K.sum(axis=1))) < 1e-12
    np.testing.assert_allclose(np.linalg.eigvalsh(K), np.sort((full/P)**2),
                               atol=1e-12)
    # Independently use a projected bead covariance at finite omega.
    for x in (1., 4., 8., 12.):
        G = np.linalg.inv(x*x*np.eye(P) + P*P*K)
        radius = np.trace((np.eye(P) - np.ones((P, P))/P) @ G)
        np.testing.assert_allclose(radius, (1 + error(np.array([x]), y))[0]
                                   * exact(x), rtol=1e-12)
    return row


def main():
    curves = {"Trotter": trotter, "Fit to 8": fit(8), "Fit to 12": fit(12)}
    grid = np.linspace(0, 12, 1201)
    data = [grid, exact(grid)]
    fig, ax = plt.subplots(figsize=(7.1, 4.6), layout="constrained")
    ax.axvspan(8, 12, color="#edf1f5")
    ax.axhline(0, color="#788693", lw=0.9)
    ax.axvline(8, color="#98a4af", lw=0.9)
    for (label, y), color, style in zip(curves.items(),
                                       ["#41546b", "#007b72", "#bf5523"],
                                       ["--", "-", "-."]):
        print(label, "y =", np.round(y, 6), "row =", np.round(check_matrix(y), 6))
        for upper in (8, 12):
            x = (np.arange(32768) + 0.5) * upper / 32768
            print(f"  [0,{upper}]: RMS {100*np.mean(error(x,y)**2)**0.5:.6f}%")
        print("  Errors (%) at 0, 8, 12:", 100 * error(np.array([0, 8, 12]), y))
        values = 100 * error(grid, y)
        data.append(values)
        ax.plot(grid, values, style, color=color, lw=2.3, label=label)
    ax.set(xlim=(0, 12), xticks=range(0, 13, 2), ylim=(-27, 6))
    ax.set_xlabel(r"Physical frequency  $x=\beta\hbar\omega$", fontsize=13)
    ax.set_ylabel(r"Relative error in $R_g^2$  (%)", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=12)
    fig.savefig("eco-springs.png", dpi=220)
    with open("eco-springs.csv", "w", encoding="utf-8", newline="") as stream:
        np.savetxt(stream, np.column_stack(data), delimiter=",",
                   fmt="%.12g", comments="",
                   header="x,exact_scaled_Rg2,trotter_pct,fit8_pct,fit12_pct")


if __name__ == "__main__":
    main()
