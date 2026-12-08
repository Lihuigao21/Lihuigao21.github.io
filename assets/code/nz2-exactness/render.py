"""Redraw the eight NZ and NZ2 time series from retained traces."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


TIME_LIMIT = 14
PANELS = (
    ("rt", "A. Telegraph noise", "p_0"),
    ("mix", "B. Commuting spin", "p_0"),
    ("spin", "C. Precessing spin", "f"),
    ("gauss", "D. Gaussian white noise", "f"),
    ("poisson", "E. Poisson white noise", "f"),
    ("jc_coh", "F. JC coherence", "f"),
    ("jc_pop", "G. JC population", "p_e"),
    ("osc", "H. Harmonic bath", "f"),
)
FIGURES = (
    ("nz2-dynamics-a-d.png", PANELS[:4]),
    ("nz2-dynamics-e-h.png", PANELS[4:]),
)
TRACE_COLUMNS = ["t"] + [
    f"{prefix}_{method}" for prefix, *_ in PANELS for method in ("nz", "nz2")
]


def read_traces(input_dir):
    columns = np.genfromtxt(input_dir / "traces.csv", delimiter=",", names=True)
    missing = set(TRACE_COLUMNS).difference(columns.dtype.names or ())
    if missing:
        raise ValueError(f"Missing trace columns: {', '.join(sorted(missing))}")
    data = {name: np.atleast_1d(columns[name]) for name in TRACE_COLUMNS}
    if any(not np.all(np.isfinite(values)) for values in data.values()):
        raise ValueError("Traces contain nonfinite values")
    time = data["t"]
    if not np.all(np.diff(time) > 0):
        raise ValueError("Time points must increase strictly")
    in_window = (time >= 0) & (time <= TIME_LIMIT)
    if np.count_nonzero(in_window) < 2:
        raise ValueError("The plot window needs at least two time points")
    return {name: values[in_window] for name, values in data.items()}


def render(traces, panels, out_path):
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(8.8, 6.4))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.80,
                        hspace=0.59, wspace=0.28)
    fig.supxlabel(r"Time $t$ (model units)", y=0.025, fontsize=13)

    time = traces["t"]
    for ax, (prefix, title, observable) in zip(axes.flat, panels):
        exact = traces[f"{prefix}_nz"]
        born = traces[f"{prefix}_nz2"]
        ax.plot(time, exact, color="#171717", linewidth=2.45, label="Strict NZ")
        ax.plot(time, born, color="#cc560d", linewidth=1.65, linestyle=(0, (5, 3)),
                label="NZ2")
        ax.set_title(title, loc="left", fontsize=14, pad=19)
        ax.set_ylabel("$" + observable + "(t)$", fontsize=13)

        max_gap = np.max(np.abs(exact - born))
        ax.text(0, 1.029, f"Max. difference  {max_gap:.3g}", transform=ax.transAxes,
                fontsize=10.5, color="#454d57", ha="left", va="bottom")
        low = min(exact.min(), born.min())
        high = max(exact.max(), born.max())
        padding = max(0.067 * (high - low), 0.005)
        ax.set_ylim(low - padding, high + padding)
        ax.set_xlim(0, TIME_LIMIT)
        ax.set_xticks(np.arange(0, TIME_LIMIT + 1, 2))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", color="#dfe3e8", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=11, length=3, color="#9299a1")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9299a1")

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.985), ncol=2, frameon=False, fontsize=14,
               handlelength=2.9, columnspacing=2.6)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        traces = read_traces(args.input_dir)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, panels in FIGURES:
            output = args.output_dir / name
            render(traces, panels, output)
            print(output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
