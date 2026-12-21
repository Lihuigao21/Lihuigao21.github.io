"""Read archived outputs, independently fit slopes and check numerical consistency."""
import csv, json, math
from pathlib import Path
import numpy as np


def select(name, **filters):
    with open(name + ".csv", encoding="utf-8-sig") as fp:
        return [
            r
            for r in csv.DictReader(fp)
            if all(
                r[k] == v if isinstance(v, str) else float(r[k]) == v
                for k, v in filters.items()
            )
        ]


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def power(rows, key):
    return float(
        np.polyfit(np.log(values(rows, "t")), np.log(abs(values(rows, key))), 1)[0]
    )


summary = {}
res = {}
for name in ("SHO", "quartic"):
    for r in [4, 0.25]:
        d = select("dynamics", model=name, r=r, nq=32, nv=6, h=0.00625)
        assert len(d) == 8
        for obs, j in [("dq", 6), ("dv", 4), ("da", 2)]:
            y = values(d, obs)
            key = f"{name}_r{r}_{obs}"
            if name == "SHO" and obs != "da":
                assert (y == 0).all()
                res[key] = {"max_abs": float(np.max(abs(y)))}
                continue
            s = power(d[:4], obs)
            assert abs(s - j) < 0.03
            rep = select("slopes", model=name, r=r, nq=32, nv=6, h=0.00625, obs=obs)[0]
            assert (
                abs(s - float(rep["slope"])) < 1e-9 and float(rep["relative_error"]) < 1e-5
            )
            res[key] = {
                "slope": s,
                "doubling": float(y[1] / y[0]),
                "two_point_slope": float(np.log2(abs(y[1] / y[0]))),
            }
summary["direct"] = res
for model in ("SHO", "quartic"):
    Q = select("quantum", model=model, basis=128)[0]
    assert float(Q["sumrule_error"]) < 1e-10
    fit = {}
    x2 = float(Q["x2"])
    x4 = float(Q["x4"])
    g = 0.1 if model == "quartic" else 0.0
    for r in [1.0, 4.0, 0.25]:
        m = select("moments", model=model, r=r, grid=561)
        assert len(m) == 9
        z = {
            k: (4 * float(m[-1][k]) - float(m[-2][k])) / 3
            for k in "q0 q2 q4 q6 v0 v2 v4 a0 a2".split()
        }
        d6 = (1 - 1 / r) * (12 * g) ** 2 * (x4 - float(Q["a0"])) / 4
        d2 = (1 - 1 / r) * (x2 - float(Q["q0"]))
        diff = {k: z[k] - float(Q[k]) for k in z}
        expected = {"q6": d6, "v4": -d6, "a2": d2}
        maxerr = max(abs(diff[k] - expected.get(k, 0)) for k in z)
        assert maxerr < 1e-8
        fit[str(r)] = dict(
            continuum_shift_q6=d6,
            continuum_shift_a2=d2,
            extrapolated=z,
            max_residual=maxerr,
        )
    summary[model + "_extrapolation"] = fit
summary["SHO_AA"] = {}
for p in [16, 128, 1024, 32768, 131072]:
    for r in [1, 4]:
        rows = [
            a
            for a in select("sho-continuum", P=p, r=r)
            if 2**-10 <= float(a["t"]) <= 2**-7
        ]
        assert len(rows) == 4
        slopes = {k: power(rows, k) for k in ["after_local_t2", "error_change"]}
        if p == 16:
            assert abs(slopes["after_local_t2"] - 4) < 0.001
        if p == 131072:
            assert abs(slopes["error_change"] - (3 if r == 1 else 2)) < 0.003
        summary["SHO_AA"][f"{p}_r{r}"] = slopes
summary["weak"] = {}
for r in (1, 4):
    rows = select("weak", P=131072, nint=48, r=r)
    assert len(rows) == 6
    for key, n in [("d33", 3), ("q_g2", 7), ("v_g2", 5)]:
        s = power(rows[:4], key)
        assert abs(s - (n if r == 1 else n - 1)) < 0.005
        summary["weak"][f"{r}_{key}"] = s
summary["status"] = "PASS"
print(json.dumps(summary, indent=2))
