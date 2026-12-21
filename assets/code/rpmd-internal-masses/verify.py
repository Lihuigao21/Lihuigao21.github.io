"""Independent Kubo spectra, path-integral transfer matrix and direct 2-bead time evolution.
Reduced units m = hbar = omega = 1, beta = 4. All correlations are uncentered.
Run python verify.py (full) or python verify.py --smoke in an empty directory.
"""
import os, sys, csv, json, math, time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.integrate import DOP853
from scipy.special import roots_legendre, roots_hermitenorm

B = 4.0
ratios = (1.0, 4.0, 0.25)
model = {0.0: "SHO", 0.1: "quartic"}
labels = "q0 q2 q4 q6 v0 v2 v4 a0 a2".split()


def table(name, rows):
    with open(name + ".csv", "x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def moments(q, v, a):
    return dict(zip(labels, list(q) + list(v) + list(a)))


def spectrum(g, n):
    # Pad x^4 before taking the finite section. Evaluate uncentered Kubo weights directly.
    b = np.sqrt(np.arange(1, n + 4) * 0.5)
    x = np.diag(b, 1) + np.diag(b, -1)
    x2 = x @ x
    x4 = x2 @ x2
    E, U = eigh(np.diag(np.arange(n) + 0.5) + g * x4[:n, :n], driver="evd")
    e = E - E[0]
    p = np.exp(-B * e)
    p /= p.sum()
    de = e[None, :] - e[:, None]
    w = np.divide(p[:, None] - p[None, :], B * de, out=np.diag(p), where=de != 0)
    # Thermal eigenstates and high-frequency transitions are retained. No time-difference stencil.
    X = U.T @ x[:n, :n] @ U
    A = U.T @ x2[:n, :n] @ U
    b = np.sqrt(np.arange(1, n) * 0.5)
    v = U.T @ (np.diag(b, 1) - np.diag(b, -1)) @ U

    def series(O, maxk):
        return [float(np.sum(w * O**2 * (-(de**2)) ** k)) for k in range(maxk + 1)]

    k = moments(series(X, 3), series(v, 2), series(A, 1))
    m2 = float(p @ np.diag(A))
    m4 = float(p @ np.diag(U.T @ x4[:n, :n] @ U))
    h1 = 1 + 12 * g * m2
    h2 = 1 + 24 * g * m2 + (12 * g) ** 2 * m4
    identities = [
        k["q2"] + 1 / B,
        k["q4"] - h1 / B,
        k["q6"] + h2 / B,
        k["a2"] + 4 * m2 / B,
    ] + [k["q" + str(i + 2)] + k["v" + str(i)] for i in (0, 2, 4)]
    return dict(
        model=model[g], basis=n, **k, x2=m2, x4=m4, sumrule_error=max(map(abs, identities))
    )


def transfer(g, N, beads):
    # Symmetric primitive kernel. Trace(T^P) gives the discrete ring weight.
    x = np.linspace(-7.0, 7.0, N)
    dx = x[1] - x[0]
    a = x * x
    v = 0.5 * a + g * a * a
    F = -x - 4 * g * x * a
    H = 1 + 12 * g * a
    out = []
    for P in beads:
        tau = B / P
        t = np.exp(-0.5 / tau * (x[:, None] - x) ** 2 - 0.5 * tau * (v[:, None] + v))
        t *= dx / np.sqrt(2 * np.pi * tau)
        lam, u = eigh(t, driver="evd")
        lam = lam[::-1] / lam[-1]
        u = u[:, ::-1]
        p = lam**P
        Z = p.sum()
        # Symmetrized average of lambda_i^s lambda_j^(P-s) over bead separation s.
        left = lam[:, None]
        right = lam[None, :]
        gap = left - right
        equal = np.abs(gap) < 1.0e-12
        w = (
            np.divide(
                (p[:, None] - p[None, :]) * (left + right) / (2 * P),
                gap,
                out=np.broadcast_to(p, (N, N)).copy(),
                where=~equal,
            )
            / Z
        )
        prob = (u * u) @ (p / Z)

        def bar2(y):
            return float(np.sum(w * (u.T @ (y[:, None] * u)) ** 2))

        Q2 = bar2(x)
        A2 = bar2(a)
        F2 = bar2(F)
        Hbar2 = bar2(H)
        H2 = prob @ (H**2)
        x2 = prob @ a
        x4 = prob @ (a * a)
        for r in ratios:
            # Normalized centroid direction and orthogonal complement, after Gaussian p integration.
            jerk2 = (Hbar2 + (H2 - Hbar2) / r) / B
            adot2 = 4 * (Q2 + (x2 - Q2) / r) / B
            C = moments([Q2, -1 / B, F2, -jerk2], [1 / B, -F2, jerk2], [A2, -adot2])
            out.append(
                dict(
                    model=model[g],
                    grid=N,
                    P=P,
                    r=r,
                    **C,
                    D1=x2 - Q2,
                    D2=x4 - A2,
                    force_ibp_error=abs(F2 - prob @ H / B)
                )
            )
    return out


def paths(g, r, nq, nv, h, end=0.2):
    # Symmetry under (Q,V)->(-Q,-V), (d,u)->(-d,-u) allows both positions to be positive.
    z, w = roots_legendre(nq)
    b, y = roots_hermitenorm(nv)
    Q, d, v, u = np.meshgrid(
        (1 + z) * 1.93, (1 + z) * 1.4, b / np.sqrt(B), b / np.sqrt(B * r), indexing="ij"
    )
    Q, d, v, u = [a.ravel() for a in (Q, d, v, u)]

    def potential(q, d):
        return 0.5 * q * q + d * d + g * (q**4 + 6 * q * q * d * d + d**4)

    e = potential(Q, d)
    wt = (np.einsum("i,j,k,l->ijkl", w, w, y, y)).ravel() * np.exp(-B * e)
    wt /= wt.sum()
    keep = wt > 1e-32
    Q, d, v, u, wt = [a[keep] for a in (Q, d, v, u, wt)]
    S0 = np.array([Q, d, v, u])
    S = S0.copy()
    E0 = potential(Q, d) + 0.5 * (v * v + r * u * u)
    A0 = Q * Q + d * d

    def rhs(s):
        q, d, v, u = s
        x = q * q
        y = d * d
        return np.array(
            [v, u, -q * (1 + 4 * g * (x + 3 * y)), -d * (2 + 4 * g * (3 * x + y)) / r]
        )

    # Explicit DOP853 fixed-step integrator, accumulating position and velocity increments
    # for direct paired correlations. No coefficients or short-time ansatz enter propagation.
    K = np.empty((12, 4, wt.size))
    ds = np.zeros_like(S)
    out = {}
    maxE = 0.0
    for i in range(1, round(end / h) + 1):
        K[0] = rhs(S)
        for j in range(1, 12):
            K[j] = rhs(S + h * (DOP853.A[j, :j] @ K[:j].reshape(j, -1)).reshape(S.shape))
        ds += h * (DOP853.B @ K.reshape(12, -1)).reshape(S.shape)
        S = S0 + ds
        if i % round(0.025 / h) == 0:
            t = round(h * i, 7)
            q1, d1, v1, u1 = S
            err = abs(potential(q1, d1) + 0.5 * (v1 * v1 + r * u1 * u1) - E0)
            maxE = max(maxE, float(wt @ err))
            out[t] = (ds.copy(), wt, Q, d, v, A0)
    return out, maxE


def trajectory(g, nq, nv, h):
    s0, e = paths(g, 1.0, nq, nv, h)
    rows = []
    for r in ratios[1:]:
        sr, er = paths(g, r, nq, nv, h)
        e = max(e, er)
        for t, (ds, wt, Q, d, v, A) in sr.items():
            base = s0[t][0]
            qdiff = ds[0] - base[0]
            ddiff = ds[1] - base[1]
            vdiff = ds[2] - base[2]
            adiff = qdiff * (2 * Q + ds[0] + base[0]) + ddiff * (2 * d + ds[1] + base[1])

            def mean(arr):
                return float(np.sum(wt * arr, dtype=np.longdouble))

            rows.append(
                dict(
                    model=model[g],
                    r=r,
                    nq=nq,
                    nv=nv,
                    h=h,
                    t=t,
                    dq=mean(Q * qdiff),
                    dv=mean(v * vdiff),
                    da=mean(A * adiff),
                )
            )
    return rows, e


def continuum():
    # Exact SHO normal modes, subtract the common intercept. A=q^2, not Q^2.
    times = 2.0 ** np.arange(-11, -1, dtype=float)
    rows = []
    x2 = 0.5 / np.tanh(B / 2)
    for P in [16, 128, 1024, 32768, 131072]:
        k = np.arange(P)
        w2 = 1 + (2 * P / B * np.sin(np.pi * k / P)) ** 2
        for t in times:
            qdiff = -(2 * x2 / B) * np.sin(t) ** 2
            for r in (1.0, 4.0):
                phase = t * np.sqrt(w2 / r)
                phase[0] = t
                delta = -2 / B**2 * np.sum((np.sin(phase) / w2) ** 2)
                remainder = delta + 2 * t * t / B**2 * np.sum(
                    1 / (w2 * np.where(k == 0, 1, r))
                )
                rows.append(
                    dict(
                        P=P,
                        r=r,
                        t=t,
                        quantum_change=qdiff,
                        rpmd_change=delta,
                        error_change=delta - qdiff,
                        after_local_t2=remainder,
                    )
                )
    return rows


def run(smoke):
    t0 = time.perf_counter()
    quantum = []
    M = []
    tr = []
    fits = []
    diagn = {}
    Pset = [2, 8, 32, 128] if smoke else [2, 4, 8, 16, 32, 64, 128, 256, 512]
    configs = (
        [(18, 4, 0.025)] if smoke else [(24, 5, 0.0125), (32, 6, 0.0125), (32, 6, 0.00625)]
    )
    for g in (0.0, 0.1):
        name = model[g]
        qq = [spectrum(g, n) for n in ([40, 64] if smoke else [48, 80, 128])]
        quantum += qq
        print("Quantum", name, qq[-1], flush=True)
        qm = qq[-1]
        grid = 321 if smoke else 561
        rows = transfer(g, grid, Pset)
        M += rows
        if not smoke:
            M += transfer(g, 761, [2, 128, 256, 512])

        def at(P, r):
            return next(v for v in rows if v["P"] == P and v["r"] == r)

        res = at(Pset[-1], 1)
        print("Highest P", name, res, flush=True)
        d = dict(
            basis_max_diff=max(abs(qq[-2][k] - qm[k]) for k in labels),
            bead_max_diff=max(abs(res[k] - qm[k]) for k in labels),
        )
        if not smoke:
            d["crossgrid_max_diff"] = max(
                abs(a[k] - at(a["P"], a["r"])[k])
                for a in M
                if a["model"] == name and a["grid"] == 761
                for k in labels
            )
            d["P_extrapolation_max_error"] = max(
                abs((4 * res[k] - at(256, 1.0)[k]) / 3 - qm[k]) for k in labels
            )
        energy = []
        for nq, nv, h in configs:
            tt, E = trajectory(g, nq, nv, h)
            energy.append(E)
            tr += tt
            for r in ratios[1:]:
                for key, j, col in [("dq", 6, "q6"), ("dv", 4, "v4"), ("da", 2, "a2")]:
                    data = [x for x in tt if x["r"] == r]
                    pred = (at(2, r)[col] - at(2, 1.0)[col]) / math.factorial(j)
                    t = np.array([x["t"] for x in data])
                    y = np.array([x[key] for x in data])
                    n = 4
                    if key in ("dq", "dv") and not g:
                        fits.append(
                            dict(
                                model=name,
                                r=r,
                                nq=nq,
                                nv=nv,
                                h=h,
                                obs=key,
                                order="",
                                lead_pred=0.0,
                                slope="",
                                lead_fit="",
                                relative_error="",
                                max_abs_difference=max(abs(y)),
                            )
                        )
                        continue
                    power = np.polyfit(np.log(t[:n]), np.log(abs(y[:n])), 1)[0]
                    intercept = np.polyfit(t[:n] ** 2, y[:n] / t[:n] ** j, 2)[-1]
                    fits.append(
                        dict(
                            model=name,
                            r=r,
                            nq=nq,
                            nv=nv,
                            h=h,
                            obs=key,
                            order=j,
                            lead_pred=pred,
                            slope=power,
                            lead_fit=intercept,
                            relative_error=abs(intercept / pred - 1),
                            max_abs_difference=max(abs(y)),
                        )
                    )
            print(
                "Paths",
                name,
                nq,
                nv,
                h,
                "weighted energy abs drift",
                E,
                "elapsed",
                round(time.perf_counter() - t0, 2),
                flush=True,
            )
        d["max_mean_abs_energy_drift"] = max(energy)
        diagn[name] = d
    table("quantum", quantum)
    table("moments", M)
    table("dynamics", tr)
    table("slopes", fits)
    table("sho-continuum", continuum())
    sub = [x for x in fits if (x["nq"], x["nv"], x["h"]) == configs[-1]]
    for row in sub:
        print(
            row["model"],
            row["r"],
            row["obs"],
            row["slope"],
            row["lead_pred"],
            row["lead_fit"],
            row["relative_error"],
        )
    diag = diagn["direct"] = {}
    diag["max_slope_error"] = max(abs(x["slope"] - x["order"]) for x in sub if x["order"])
    diag["max_sho_qv_difference"] = max(
        x["max_abs_difference"] for x in sub if not x["order"]
    )
    diag["max_relative_prefactor_error"] = max(
        x["relative_error"] for x in sub if x["order"]
    )
    if not smoke:
        for field, start, end in [("refine_quadrature", 0, 6), ("halve_dt", 6, 12)]:
            pairs = [
                (fits[g0 + start + j], fits[g0 + end + j])
                for g0 in (0, 18)
                for j in range(6)
                if fits[g0 + start + j]["order"]
            ]
            diag[field + "_slope_change"] = max(
                abs(a["slope"] - b["slope"]) for a, b in pairs
            )
            diag[field + "_lead_rel_change"] = max(
                abs(a["lead_fit"] / b["lead_fit"] - 1) for a, b in pairs
            )
    print(diagn, flush=True)
    Path("checks.json").write_text(json.dumps(diagn, indent=2), encoding="utf8")
    return diagn


if __name__ == "__main__":
    run("--smoke" in sys.argv)
