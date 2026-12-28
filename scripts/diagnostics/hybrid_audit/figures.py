"""Draw the Hybrid audit figures from published trajectory-balanced CSV only."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

STYLE = {"font.family": "DejaVu Serif", "mathtext.fontset": "stix",
         "font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
         "axes.linewidth": 0.9, "axes.titleweight": "normal", "axes.titlesize": 12,
         "axes.titlepad": 12, "axes.labelpad": 6, "axes.labelsize": 11,
         "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
         "savefig.dpi": 300, "pdf.fonttype": 42}
TASKS = [("draw", "FR3 Draw", "#3A8B3A", "o"),
         ("dispense", "FR3 Dispense", "#3B6BB5", "s"),
         ("recog07", "TacMind Recog 07", "#B35A26", "^")]


def load(data, name):
    with (data/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def select(data, **kw):
    return [r for r in data if all(r[k] == v for k, v in kw.items())]


def save(fig, dest, name, pdf):
    dest.mkdir(exist_ok=True, parents=True)
    for kind in (["png", "pdf"] if pdf else ["png"]):
        with (dest/(name+"."+kind)).open("xb") as f:
            meta = dict(CreationDate=None, ModDate=None) if kind == "pdf" else None
            fig.savefig(f, format=kind, facecolor="white", metadata=meta)
    plt.close(fig)


def band(ax, rows, metric, axis="tau"):
    for task, label, color, marker in TASKS:
        group = sorted(select(rows, task=task, metric=metric, axis=axis), key=lambda r: float(r["x"]))
        x, mean, lo, hi = np.array([[float(r[k]) for k in ("x", "mean", "lo", "hi")] for r in group]).T
        np.testing.assert_array_equal(x, np.linspace(0, 1, 5) if axis == "tau" else np.arange(1, 17))
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(x, mean, color=color, lw=1.8, label=label, marker=marker, ms=5.4 if axis == "tau" else 4)
    if axis == "tau":
        ax.set_xticks(x, ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel(r"Flow time  $\tau$")
    else:
        ax.set_xticks([1, 4, 8, 12, 16])
    ax.tick_params(length=4, width=1)
    ax.grid(False)


def legend(fig, axis):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1),
               fontsize=11, columnspacing=2.1, handlelength=2)


def flow(rows, dest, pdf):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.95))
    points = [("gate_t_over_rv", "a   Forward fusion", r"$\|gT\|\,/\,\|R_v\|$", (.82, 1.16)),
              ("t_d_over_q", "b   Tactile readout  " + r"$T$", "Direct / query gradient norm", (0, 10)),
              ("p_d_over_q", "c   Shared projections  " + r"$P$", "Direct / query gradient norm", (0, 10))]
    for ax, (key, title, ylabel, extent) in zip(axes, points):
        ax.axhline(1, color="#999999", ls="--", lw=1, zorder=-3)
        band(ax, rows, key)
        ax.set(title=title, ylabel=ylabel, ylim=extent)
    axes[0].set_yticks([.85, .9, .95, 1, 1.05, 1.1, 1.15])
    legend(fig, axes[0])
    fig.subplots_adjust(left=.069, right=.985, bottom=.185, top=.775, wspace=.36)
    save(fig, dest, "flow", pdf)


def horizon(rows, dest, pdf):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.75), sharey=True)
    for ax, (key, title, xlabel) in zip(axes, [
        ("t_total_d_over_q_h", "a   One output loss, all readout slots", r"Predicted action index  $h$"),
        ("t_total_d_over_q_slot", "b   All output losses, one readout slot", r"Action query slot  $j$")]):
        band(ax, rows, key, "h")
        ax.set(title=title, xlabel=xlabel, ylim=(4.5, 9.5))
    axes[0].set_ylabel("Direct / query gradient norm")
    legend(fig, axes[0])
    fig.subplots_adjust(left=.081, right=.978, bottom=.185, top=.75, wspace=.09)
    save(fig, dest, "horizon", pdf)


def intervals(ax, y, item, key, color, marker, name=None):
    v, lo, hi = [float(item[key+suffix]) for suffix in ("", "_lo", "_hi")]
    ax.hlines(y, lo, hi, color=color, lw=1.6)
    ax.vlines([lo, hi], y-.045, y+.045, color=color, lw=1)
    ax.plot(v, y, marker=marker, color=color, markersize=5.3, label=name)


def conflict(data, dest, pdf):
    rows = load(data, "gradient_routes")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.35))
    labels = ["Readout " + r"$T$", "All maps " + r"$P$", "q_act", "k_tac", "v_tac"]
    for ax, k, title in zip(axes, ("negative", "against_q"),
                            ("a   Negative branch dot product", "b   Sum opposed to query gradient")):
        for i, space in enumerate(("t", "p", "q_act", "k_tac", "v_tac")):
            if i in (1, 2):
                ax.axhline(4.5-i, color="#E1E1E1", lw=.9, zorder=0)
            for j, (task, name, color, marker) in enumerate(TASKS):
                r, = select(rows, task=task, split="val", loss="total", space=space)
                intervals(ax, 4-i+.21*(1-j), r, k, color, marker, name if not i else None)
        ax.set_yticks(range(5), labels[::-1])
        ax.tick_params(axis="y", length=0, pad=7)
        ax.set(title=title, xlim=(-.015, .85), ylim=(-.48, 4.48), xlabel="Trajectory-balanced frequency")
        ax.set_xticks(np.arange(5)/5)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend(fig, axes[0])
    fig.subplots_adjust(left=.11, right=.98, bottom=.16, top=.79, wspace=.38)
    save(fig, dest, "conflict", pdf)


def phase(data, dest, pdf):
    rows = load(data, "phase_pairs")
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.65))
    transitions = [(0, "approach", "transfer", "Approach → transfer"),
                   (0, "transfer", "at_bottle", "Transfer → at bottle"),
                   (1, "withdraw", "over_to_release", "Withdraw → over gauze"),
                   (2, "before", "contact", "Before → contact"),
                   (2, "contact", "between", "Contact → gaps"),
                   (2, "contact", "after", "Contact → after")]
    for ax, key, title, xlabel in zip(axes, ["gate_t_share_y", "d_over_q"],
            ["a   Direct projection on the sum", "b   Direct / query gradient norm in " + r"$P$"],
            [r"Change in $\langle gT,Y\rangle/\|Y\|^2$", "Change in norm ratio"]):
        ax.axvline(0, ls="--", lw=1, color="#999999")
        labels, shown = [], set()
        for j, (i, a, b, text) in enumerate(transitions):
            task, name, color, marker = TASKS[i]
            r, = select(rows, task=task, before=a, after=b, metric=key)
            labels.append(text + "  ("+r["episodes"]+")")
            intervals(ax, 5-j, {"v": r["mean"], "v_lo": r["lo"], "v_hi": r["hi"]},
                      "v", color, marker, name if name not in shown else None)
            shown.add(name)
        ax.set(title=title, ylim=(-.55, 5.55), xlabel=xlabel)
        ax.set_yticks(range(6), labels[::-1] if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0, pad=7)
    axes[0].set_xlim(-.18, .28)
    axes[1].set_xlim(-2.5, 2.5)
    legend(fig, axes[0])
    fig.subplots_adjust(left=.245, right=.985, bottom=.21, top=.75, wspace=.2)
    save(fig, dest, "phase", pdf)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--pdf", action="store_true", help="also write vector copies")
    args = p.parse_args()
    with plt.rc_context(STYLE):
        rows = load(args.data, "curves")
        flow(rows, args.dest, args.pdf)
        conflict(args.data, args.dest, args.pdf)
        phase(args.data, args.dest, args.pdf)
        horizon(rows, args.dest, args.pdf)


if __name__ == "__main__":
    main()
