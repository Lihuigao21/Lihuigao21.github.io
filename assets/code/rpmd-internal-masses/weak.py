"""Quartic weak-coupling limit of the signed error (RPMD minus Kubo).
No time power is fitted into the integrand. All delta values denote changes from t=0.
For g -> 0+, divide q and v errors by g^2. See the article for the exact response identity.
"""
from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.fft import irfft
from scipy.special import roots_legendre

B = 4.0


def exact(n=80):
    b = np.sqrt(0.5 * np.arange(1, n + 3))
    x = np.diag(b, 1) + np.diag(b, -1)
    X = (x @ x @ x)[:n, :n]
    m = np.arange(n)
    p = np.exp(-B * m)
    p /= p.sum()
    gap = m[None, :] - m[:, None]
    w = np.divide(p[:, None] - p[None, :], B * gap, out=np.diag(p), where=gap != 0)
    # Combine equal spectral gaps. q^3 connects delta n = 1 and 3 only.
    return np.array([np.sum((w * X**2)[abs(gap) == j]) for j in [1, 3]])


def response(P, r, order, times):
    k = np.arange(P // 2 + 1)
    w2 = 1 + (2 * P / B * np.sin(np.pi * k / P)) ** 2
    omega = np.sqrt(w2 / r)
    omega[0] = 1.0

    def cov(a):
        return irfft(a, n=P, norm="forward") / B

    v = cov(1.0 / w2)
    sig2 = v[0]
    quant = exact()
    gaps = np.array([1.0, 3.0])

    def D(s):
        # Wick's theorem, with ring separation j averaged over all P beads.
        dc = cov(-2 * np.sin(0.5 * omega * s) ** 2 / w2)
        dr = 9 * sig2**2 * (-2 * np.sin(s / 2) ** 2 / B) + 6 * np.mean(
            dc * (3 * v * (v + dc) + dc * dc)
        )
        dq = -2 * np.dot(quant, np.sin(0.5 * gaps * s) ** 2)
        return dr - dq

    z, w = roots_legendre(order)
    rows = []
    for t in times:
        s = (1 + z) * t / 2
        h = t - s
        y = np.array([D(a) for a in s])
        wt = w * t / 2
        G = 0.5 * (np.sin(h) - h * np.cos(h))
        G2 = 0.5 * (np.sin(h) + h * np.cos(h))
        rows.append(
            dict(
                P=P,
                r=r,
                nint=order,
                t=t,
                d33=D(t),
                q_g2=16 * np.dot(wt, G * y),
                v_g2=-16 * np.dot(wt, G2 * y),
            )
        )
    return rows


def run(smoke):
    configs = [(8192, 16)] if smoke else [(32768, 32), (131072, 24), (131072, 48)]
    times = 2.0 ** np.arange(-10, -4, dtype=float)
    rows = []
    slopes = []
    for P, n in configs:
        for r in [1.0, 4.0]:
            block = response(P, r, n, times)
            rows += block
            for key in ["d33", "q_g2", "v_g2"]:
                values = [a[key] for a in block]

                def fit(i):
                    return float(
                        np.polyfit(
                            np.log(times[i : i + 4]), np.log(np.abs(values[i : i + 4])), 1
                        )[0]
                    )

                slopes.append(
                    dict(P=P, r=r, nint=n, obs=key, slope=fit(0), larger_window=fit(1))
                )
            print(P, n, r, [round(x["slope"], 8) for x in slopes[-3:]], flush=True)
    for path, data in [("weak.csv", rows), ("weak-slopes.csv", slopes)]:
        with open(path, "x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    diag = dict(
        spectral_gap_weight_check=float(np.max(abs(exact(40) - exact(80)))),
        basis=80,
        C33_curvature_residual=float(
            abs(exact() @ np.array([1.0, 9.0]) - 27 * (0.5 / np.tanh(B / 2)) ** 2 / B)
        ),
    )
    if not smoke:
        for key, start in [("P_change", 0), ("integration_change", 6)]:
            diag[key] = max(
                abs(slopes[i + start]["slope"] - slopes[i + 12]["slope"]) for i in range(6)
            )
    Path("weak-checks.json").write_text(json.dumps(diag, indent=2), encoding="utf8")
    print(diag, flush=True)
    return diag


if __name__ == "__main__":
    run("--smoke" in sys.argv)
