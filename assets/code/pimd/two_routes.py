"""PIMD X. Run python two_routes.py with NumPy and Matplotlib.
Connected q^2 Kubo correlation. Units m = hbar = omega_0 = 1.
No trajectories, fitting, windowing or normalization by C(0).
"""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np


def levels(b, count=64):
    """Sum diagonal and n <-> n+2 matrix elements in the energy basis."""
    n = np.arange(count, dtype=float)
    p = np.exp(-b * n)
    p /= p.sum()
    diagonal = n + 0.5
    dc = p @ (diagonal - p @ diagonal)**2
    # Two directions, energy difference 2, squared matrix element (n+1)(n+2)/4.
    line = (p[:-2] - p[2:]) @ ((n[:-2]+1)*(n[:-2]+2)/4) / b
    return dc, line


def modes(b, cutoff):
    """n >= 0 in real Fourier coordinates. Count sine/cosine partners once each."""
    nu = 2*np.pi*np.arange(cutoff+1)/b
    r = 1 + nu**2
    weight = 1/(b*r)**2
    weight[1:] *= 2
    return np.sqrt(r), weight


def main():
    b = 8.0
    d, a = levels(b)
    np.testing.assert_allclose((d, a), levels(b, 32), atol=1e-14, rtol=0)
    np.testing.assert_allclose((d, a), (0.25/np.sinh(b/2)**2,
                                      0.5/b/np.tanh(b/2)), rtol=1e-13)
    s = (d+a)/2
    print("method     C(0)       DC          2w line     -C''(0)")
    for label, line, curvature in [('exact', a, 4*a), ('RPMD', b**-2, 4*a),
                                   ('retuned', s, 4*s)]:
        print(f'{label:8s} {2*s:.9f} {d if label=="exact" else s:.9f} '
              f'{line:.9f} {curvature:.9f}')
    t = np.linspace(0, 2*np.pi, 1201)
    for cutoff in (64, 512, 4096):
        omega, w = modes(b, cutoff)
        rp = w @ (1+np.cos(2*omega[:, None]*t))
        # Uniform absolute bound on the omitted cosine + offset tail.
        bound = 4*b**2/(3*(2*np.pi)**4*cutoff**3)
        assert abs(rp[0] - (a+d)) <= bound + 1e-15
        # Phase term adds nu^2 w to the line and subtracts it from the DC.
        # Its tail converges much more slowly. Use the level sum in the plot.
        line = w @ omega**2
        assert 0 < a-line <= 2/((2*np.pi)**2*cutoff)
        print(f'K={cutoff:4d}  max RPMD tail <= {bound:.3g}  '
              f'Matsubara line deficit = {a-line:.6g}')
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8.4, 4.65), layout="constrained")
    ax.axhline(0, color="#9daab5", lw=1)
    ax.plot(t/np.pi, d+a*np.cos(2*t), color="#12385a", lw=2.6,
            label="Quantum")
    ax.plot(t/np.pi, rp, color="#bb521e", lw=2.3, ls=(0,(5,2)), label="RPMD")
    ax.plot(t/np.pi, s*(1+np.cos(2*t)), color="#008374", lw=2.6,
            ls=(0,(1.1,1.8)), label="Retuned masses")
    ax.set(xlim=(0,2), ylim=(-0.072,0.073), xticks=np.arange(0,2.1,0.5))
    ax.set_xlabel(r'$\omega_0 t\,/\,\pi$', fontsize=15)
    ax.set_ylabel(r'Connected $C^K_{q^2 q^2}(t)$', fontsize=14)
    ax.spines[['right','top']].set_visible(False)
    ax.tick_params(labelsize=12)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5,1.0), ncol=3,
              frameon=False, fontsize=12, columnspacing=1.3)
    ax.plot([.5,.5],[d-a,0],color="#83949c", lw=1, ls='--',zorder=0)
    ax.scatter([.5,.5],[d-a,0],color=['#12385a','#008374'],s=35,zorder=5)
    path = Path('two-routes.png')
    with NamedTemporaryFile(dir='.', suffix='.png',delete=False) as f:
        tmp = Path(f.name)
    fig.savefig(tmp, dpi=200, facecolor="white")
    plt.close(fig)
    tmp.replace(path)
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
