"""Redraw the eight panels of Mass Tuning II using the CSV files in the working directory.
Run `python figures.py` after verify.py and weak.py, or in the unpacked archive.
"""
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

ink, blue, rust, teal, gray = "#172e42", "#175d9a", "#ae4d1b", "#087568", "#516778"
plt.rcParams.update(
    {
        "font.size": 11.2,
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#a7b8c5",
        "axes.axisbelow": True,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.titlepad": 11,
        "axes.titlesize": 12.4,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "legend.fontsize": 10.1,
        "legend.handlelength": 1.4,
        "legend.columnspacing": 1.0,
        "legend.handletextpad": 0.45,
        "legend.frameon": False,
    }
)


def rows(name, **where):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return [
            a
            for a in csv.DictReader(f)
            if all(
                a[k] == v if isinstance(v, str) else float(a[k]) == v
                for k, v in where.items()
            )
        ]


def col(r, key):
    return np.array([float(x[key]) for x in r])


def panel(title, ylabel, xlabel="Lag $t$"):
    fig, ax = plt.subplots(figsize=(4.58, 3.64), dpi=240)
    fig.subplots_adjust(left=0.195, right=0.953, bottom=0.168, top=0.865)
    ax.set_title(title)
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_ylabel(ylabel, labelpad=5)
    ax.grid(axis="y", color="#dce5eb", lw=0.68)
    return ax


def line(ax, x, y, c, m, label=""):
    ax.plot(x, y, marker=m, mfc="white", mew=1.25, color=c, label=label)


def save(ax, name):
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.figure.savefig(
        Path(name + ".png"), facecolor="white", metadata={"Software": "Matplotlib"}
    )
    plt.close(ax.figure)


def time_axis(ax, t, labels=None):
    ax.set_xscale("log")
    ax.set_xlim(0.9 * t[0], 1.12 * t[-1])
    ax.set_yscale("log")
    if labels:
        ax.set_xticks([0.025, 0.05, 0.1, 0.2], labels)
    else:
        ax.set_xticks(t, [rf"$2^{{{int(np.log2(x))}}}$" for x in t])
    ax.axvspan(t[0], t[3], color="#edf4f8", zorder=-1)


def show_slope(ax, t, y, style, tag, height):
    c, m = style
    y = abs(y)
    a = np.polyfit(np.log(t[:4]), np.log(y[:4]), 1)[0]
    line(ax, t, y, c, m)
    ax.text(
        t[0] * 1.02,
        y[0] * height,
        rf"${tag}$  {a:.3f}",
        color=c,
        va="bottom",
        fontsize=10.5,
    )


def direct(r, name):
    d = rows("dynamics", model="quartic", r=r, nq=32, nv=6, h=0.00625)
    t = col(d, "t")
    ax = panel(
        "Heavier modes   $r=4$" if r == 4 else "Lighter modes   $r=1/4$",
        r"$|C_r(t)-C_1(t)|$",
    )
    time_axis(ax, t, ["0.025", "0.05", "0.10", "0.20"])
    ax.set_ylim(1e-15, 3.1e-2)
    ax.set_yticks(10.0 ** np.arange(-14, 0, 3))
    for k, tag, sty, height in [
        ("dq", "qq", (blue, "o"), 45),
        ("dv", "vv", (rust, "s"), 18),
        ("da", "AA", (teal, "^"), 8),
    ]:
        show_slope(ax, t, col(d, k), sty, tag, height)
    save(ax, name)


def convergence():
    K = float(rows("quantum", model="quartic", basis=128)[0]["q6"])
    a = panel("Sixth derivative", r"$C_{qq}^{(6)}(0)$", "Beads $P$")
    b = panel(
        "Distance from Kubo", r"$|C_{qq}^{(6)}(0)-C_{qq,\mathrm{K}}^{(6)}(0)|$", "Beads $P$"
    )
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
        ax.set_xlim(1.64, 656)
    for r, label, c, m in [
        (1, "1", blue, "o"),
        (4, "4", rust, "s"),
        (0.25, "1/4", teal, "^"),
    ]:
        d = rows("moments", model="quartic", grid=561, r=r)
        x = col(d, "P")
        y = col(d, "q6")
        line(a, x, y, c, m, "$r=" + label + "$")
        line(b, x, abs(y - K), c, m)
    a.axhline(K, ls="--", lw=1.2, color=ink, zorder=1)
    a.text(120, K - 0.05, "Kubo", color=ink, fontsize=10)
    a.set_ylim(-1.02, -0.33)
    a.set_yticks([-0.4, -0.55, -0.7, -0.85, -1])
    a.legend(ncol=3, loc="upper right", borderaxespad=0.16)
    b.set_yscale("log")
    b.set_ylim(2.7e-6, 1.32)
    b.set_yticks([1, 0.1, 0.01, 0.001, 0.0001, 0.00001])
    b.text(90, 0.43, "$r=1/4$", color=teal)
    b.text(95, 0.022, "$r=4$", color=rust)
    b.text(48, 0.0026, "$r=1$", color=blue)
    save(a, "sixth")
    save(b, "distance")


def harmonic():
    a = panel("After the quadratic term", r"$R_P(t)/t^3$")
    a.set_xscale("log", base=2)
    a.set_ylim(-0.005, 0.225)
    a.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    a.set_xticks(
        [2.0**u for u in [-11, -9, -7, -5, -3]],
        [rf"$2^{{{u}}}$" for u in [-11, -9, -7, -5, -3]],
    )
    for p, c, m in [
        (16, gray, "D"),
        (128, teal, "^"),
        (1024, rust, "s"),
        (131072, blue, "o"),
    ]:
        d = rows("sho-continuum", r=1, P=p)
        t = col(d, "t")
        line(a, t, col(d, "after_local_t2") / t**3, c, m, str(p))
    a.legend(
        ncol=4,
        loc="upper center",
        fontsize=9.3,
        columnspacing=0.7,
        handlelength=1.22,
        borderaxespad=0.1,
    )
    a.axvspan(2**-10, 2**-7, color="#edf4f8", zorder=-1)
    save(a, "remainder")
    b = panel("Harmonic $q^2$ vs. Kubo", r"$|\delta C_{AA,r}-\delta C_{AA,\mathrm{K}}|$")
    for r, sty, ht in [(1, (blue, "o"), 52), (4, (rust, "s"), 18)]:
        d = [
            q
            for q in rows("sho-continuum", r=r, P=131072)
            if 2**-10 <= float(q["t"]) <= 2**-5
        ]
        t = col(d, "t")
        if r == 1:
            time_axis(b, t)
            b.set_ylim(5e-11, 3.8e-4)
            b.set_yticks(10.0 ** np.arange(-10, -3, 2))
        show_slope(b, t, col(d, "error_change"), sty, "r=" + str(r) + r"\,:", ht)
    save(b, "square")


def weak(r, name):
    d = rows("weak", r=r, P=131072, nint=48)
    t = col(d, "t")
    a = panel(
        "Standard RPMD   $r=1$" if r == 1 else "Heavier modes   $r=4$",
        r"Absolute error coefficient",
    )
    time_axis(a, t)
    a.set_ylim(1.7e-24, 8e-3)
    a.set_yticks(10.0 ** np.arange(-23, 0, 4))
    for k, tag, sty, ht in [
        ("q_g2", "qq", (blue, "o"), 1500),
        ("v_g2", "vv", (rust, "s"), 350),
        ("d33", "D_{33}", (teal, "^"), 64),
    ]:
        show_slope(a, t, col(d, k), sty, tag, ht)
    save(a, name)


if __name__ == "__main__":
    direct(4, "heavy")
    direct(0.25, "light")
    convergence()
    harmonic()
    weak(1, "standard")
    weak(4, "modified")
