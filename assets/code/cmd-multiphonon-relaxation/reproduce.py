"""Shi & Geva, J. Chem. Phys. 119, 9030 (2003), Sec. IV A.
Run with Python 3.10+, NumPy and Matplotlib. All frequencies are in units of
omega_c. The connected ordered spectrum uses exp(+i omega t). Conventional
matrix-element factors and the system-bath coupling are outside the spectra.
"""
import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def series(f, dz, orders):
    """Rows are f, f*f/2!, ... . A convolution includes the integration step."""
    terms = [f]
    for n in range(2, orders + 1):
        terms.append(np.convolve(terms[-1], f, mode="same") * (dz / n))
    return np.array(terms)


def periodic(f, dz):
    """Sum all orders by exponentiation on a periodic Fourier grid."""
    time = dz * np.fft.fft(np.fft.ifftshift(f))
    return np.fft.fftshift(np.fft.ifft(np.expm1(time))).real / dz


def calculate(dz, limit, orders):
    m = round(limit / dz)
    z = np.arange(-m, m + 1) * dz
    p = z[m + 1:]
    gamma = 0.4 * p**3 * np.exp(-p**2)
    # B(t) = integral b(z) exp(-iz omega_c t) dz. D(t) uses d(z).
    plus = gamma / (-np.expm1(-4 * p))
    b = np.r_[(plus * np.exp(-4 * p))[::-1], 0., plus]
    d = np.r_[(gamma / (4 * p))[::-1], 0., gamma / (4 * p)]
    V, D0 = b.sum() * dz, d.sum() * dz
    zeta = np.exp((V - D0) / 2)
    L = np.ones_like(z)
    nz = z != 0
    L[nz] = -np.expm1(-4 * z[nz]) / (4 * z[nz])
    np.testing.assert_allclose(b * L, d, rtol=2e-13, atol=1e-100)
    scale = 2 * np.pi * np.exp(V)
    quantum = scale * series(b, dz, orders)
    cmd = scale * series(d, dz, orders)
    S = quantum.sum(axis=0)
    K = S * L
    C = cmd.sum(axis=0)
    view = np.flatnonzero((z >= 0) & (z <= 8))
    err = max(np.max(abs(scale * periodic(f, dz)[view] / y[view] - 1))
              for f, y in [(b, S), (d, C)])
    assert np.all(S[view] > 0) and np.all(C[view] > 0)
    print(f"dz={dz}, half-width={limit}, orders={orders}, Fourier difference={err:.2e}")
    return dict(z=z, dz=dz, V=V, D0=D0, zeta=zeta, b=b, quantum=quantum,
                cmd=cmd, ordered=S, reconstructed=C/L, K=K, C=C, view=view, err=err)


def time_traces(r):
    # The left-to-right transform has +i omega t, so inversion uses -i omega t.
    t = np.linspace(0, 8, 401)
    traces = []
    data = np.array([r["b"], r["ordered"]/(2*np.pi), r["reconstructed"]/(2*np.pi)])
    for s in np.array_split(t, 12):
        traces.append(np.exp(-1j * np.outer(s, r["z"])) @ data.T * r["dz"])
    B, inverted, reconst = np.vstack(traces).T
    direct = np.exp(r["V"]) * np.expm1(B)
    err = np.max(np.abs(direct - inverted))
    print(f"Maximum absolute time-domain inversion error: {err:.3e}")
    assert err < 1e-11
    return t, direct, reconst


def export_csv(r, out):
    # Sample the computed grid every 0.1. The site reads these exact rows.
    indices = r["view"][::round(0.1 / r["dz"])]
    assert len(indices) == 81
    with NamedTemporaryFile("w", encoding="utf-8", dir=out, delete=False, newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        header = ["z", "ordered", "ordered_cmd", "kubo", "cmd", "ratio", "printed_ratio"]
        header += [f"exact_n{i}" for i in range(1, 21)] + [f"cmd_n{i}" for i in range(1, 21)]
        writer.writerow(header)
        for j in indices:
            # Order columns are fractions of each method's own total at that z.
            ratio = r["K"][j] / r["C"][j]
            values = [r[k][j] for k in ["ordered", "reconstructed", "K", "C"]]
            values += [ratio, ratio / r["zeta"]**2]
            values.extend(r["quantum"][:, j] / r["ordered"][j])
            values.extend(r["cmd"][:, j] / r["C"][j])
            writer.writerow([f"{r['z'][j]:.1f}", *(f"{x:.15g}" for x in values)])
    Path(f.name).replace(out / "spectra.csv")


def plot_pair(out, name, title, x, y, approx, xlabel, ylabel, limits, log=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    ink, blue, red = "#243846", "#185d82", "#b3451c"
    fig, ax = plt.subplots(figsize=(4.75, 3.85), dpi=220)
    fig.subplots_adjust(left=.205, right=.955, bottom=.185, top=.77)
    fig.text(.065, .916, title, color=ink, fontsize=13, weight="bold")
    ax.plot(x, y, color=blue, lw=2.3, label="Quantum")
    ax.plot(x, approx, color=red, lw=2.0, dashes=(4, 2), label="CMD estimate")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-8, 1, 2)))
        ax.minorticks_off()
        ax.plot([8.0, 8.0], [approx[-1], y[-1]], color=ink, lw=1)
        ax.text(8.0, 3.25e-8, f"{y[-1]/approx[-1]:.0f}×", ha="right",
                va="center", fontsize=11, color=ink)
    elif limits[0] < 0:
        ax.axhline(0, color="#98aab4", lw=.8, zorder=0)
    for a in (y, approx):
        assert np.all(np.isfinite(a)) and np.min(a) >= limits[0] and np.max(a) <= limits[1]
    ax.set(xlim=(0, 8.09), xticks=[0, 2, 4, 6, 8], ylim=limits)
    ax.set_xlabel(xlabel, fontsize=12, color=ink, labelpad=3)
    ax.set_ylabel(ylabel, fontsize=12, color=ink, labelpad=3)
    ax.tick_params(colors=ink, labelsize=10.5, length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe5e8", lw=.75)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#a1adb4")
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(.052, .908), ncol=2, frameon=False,
               labelcolor=ink, handlelength=2.35, columnspacing=1.5, fontsize=10.7)
    with NamedTemporaryFile(dir=out, suffix=".png", delete=False) as tmp:
        path = Path(tmp.name)
    fig.savefig(path, dpi=220, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    path.replace(out / (name + ".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("cmd-results"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    grids = [calculate(*cfg) for cfg in [(.02, 12, 12), (.01, 16, 16), (.005, 18, 20)]]
    r = grids[-1]
    for prev in grids[:-1]:
        err = max(np.max(np.abs(prev[k][prev["view"]] /
                    r[k][r["view"][::round(prev["dz"] / r["dz"])]] - 1)) for k in ["K", "C"])
        print(f"Maximum relative grid change from dz={prev['dz']}: {err:.3e}")
        assert err < 1e-7
    assert r["err"] < 1e-6
    np.testing.assert_allclose(r["D0"], np.sqrt(np.pi) / 20, rtol=1e-13)
    t, exact, approx = time_traces(r)
    export_csv(r, out)
    for name, title, fn, limits, label in [
        ("real", "Real part", np.real, (-.17, .33), r"$\mathrm{Re}\,C^{>}(t)$"),
        ("imaginary", "Imaginary part", np.imag, (-.26, .085), r"$\mathrm{Im}\,C^{>}(t)$")]:
        plot_pair(out, name, title, t, fn(exact), fn(approx), r"$\omega_c t$", label, limits)
    v = r["view"]
    for name, title, limits, log in [
        ("linear", "Linear scale", (0, 1.43), False),
        ("log", "Logarithmic scale", (1e-8, 3.5), True)]:
        plot_pair(out, name, title, r["z"][v], r["ordered"][v], r["reconstructed"][v],
                  r"$\omega/\omega_c$", r"$\omega_c\,S^{>}(\omega)$", limits, log)
    print(f"V={r['V']:.10f}, D(0)={r['D0']:.10f}, zeta={r['zeta']:.10f}")
    for j in v[::round(1 / r["dz"])]:
        print(f"z={r['z'][j]:.1f}, Kubo={r['K'][j]:.8g}, CMD={r['C'][j]:.8g}, "
              f"ratio={r['K'][j]/r['C'][j]:.6g}")


if __name__ == "__main__":
    main()
