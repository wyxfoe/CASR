"""Replot the six verified requests from the anonymous tables alone, without PyTorch."""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.lines import Line2D
import numpy as np

from scripts.adaptive_plan import read, require, sha
from .evidence import BRANCHES, SELECTION, TICKS, seal

CASES = [(s, t) for s in TICKS for t in TICKS[s]]
EVENTS = (("First readable touch", "History only"), ("Withdrawal", "No sighting"),
          ("Turn to target at 121", "Visible now"), ("Correct choice", "Visible now"),
          ("First readable touch", "History only"), ("Wrong choice at 66", "Past uncertain"))
INK, MUTED, RULE = "#162E40", "#465E70", "#CCD7DE"
BLUE, ORANGE = "#196BA9", "#CE5715"
TOUCH = ("YlGnBu", PowerNorm(.5, 0, 50))
HISTORY = ("BuPu", PowerNorm(.5, 0, 40))
SLOTS = ("BuPu", Normalize(0, 80))
GATE = ("viridis", Normalize(0, 1))


def load(folder):
    """Validate the ordered complete Cartesian product and all probability axes."""
    path = folder / "manifest.json"
    meta = read(path)
    require(meta["kind"] == "NF attention tables" and meta["selection_sha256"] == SELECTION
            and meta["action_rows"] == 1920 and meta["sdpa_calls"] == 360
            and (folder / "READY").read_text().strip() == sha(path), "unsealed tables")
    file = folder / "attention.csv.gz"
    require(sha(file) == meta["files"][file.name], "wrong table checksum")
    with gzip.open(file, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 1920, "incomplete table")
    for n, r in enumerate(rows):
        case, offset = divmod(n, 320)
        call, action = divmod(offset, 16)
        require((int(r["scene"]), int(r["request_t"])) == CASES[case] and r["train_seed"] == "1"
                and int(r["call"]) == call and abs(float(r["tau"]) - call / 20) < 1e-7
                and int(r["action"]) == action and int(r["issued"]) == int(action < 4)
                and r["history_valid"] == "1", "wrong request, flow or action index")
    data = {}
    for name, size in BRANCHES.items():
        w = np.array([[r[f"{name}_{k}"] for k in range(size)] for r in rows], dtype=float)
        require((w >= 0).all() and np.allclose(w.sum(1), 1, atol=1e-12, rtol=0), name + " weights")
        data[name] = 100 * w.reshape(6, 20, 16, size)
    for key in ("gq", "gh", "tau"):
        a = np.array([r[key] for r in rows], dtype=float).reshape(6, 20, 16)
        require(((a >= 0) & (a <= 1)).all(), "invalid " + key)
        data[key] = a
    return data


def save(fig, stem):
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def heat(ax, x, style):
    cmap, norm = style
    require(np.nanmax(x) <= norm.vmax, "figure scale overflow")
    ax.pcolormesh(x, cmap=cmap, norm=norm, shading="flat", edgecolors="none")
    ax.set_ylim(len(x), 0)
    ax.tick_params(length=0, labelsize=8, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)


def scale(fig, rect, style, ticks):
    cmap, norm = style
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes(rect),
                       orientation="horizontal", ticks=ticks)
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.ax.tick_params(labelsize=8, length=2, width=.5)


def heading(fig, title, subtitle, y=.967):
    fig.text(.03, y, title, fontsize=16, weight="bold")
    fig.text(.03, y - .033, subtitle, fontsize=10, color=MUTED)
    fig.text(.974, y, "RECOG 07    /    T2    /    NF    /    SEED 1", ha="right",
             color=MUTED, fontsize=9, weight="bold")


def caption(fig, j, y, gap=.026):
    s, t = CASES[j]
    fig.text(.03, y + gap, f"{s}    t = {t}", weight="bold", fontsize=11)
    fig.text(.03, y, EVENTS[j][0], fontsize=9.5)
    fig.text(.03, y - gap, EVENTS[j][1], fontsize=9, color=MUTED)


def divider(fig, y):
    fig.add_artist(Line2D([.03, .974], [y, y], transform=fig.transFigure, color=RULE, lw=1))


def overview(data):
    fig = plt.figure(figsize=(12.3, 8.2))
    heading(fig, "NF attention during contact and choice",
            "9106 succeeded and 9104 timed out. Attention averages 8 heads, 20 flow calls and issued action positions 0–3. Gates retain flow time.")
    fig.text(.258, .88, "Tactile time tokens (%)", ha="center", weight="bold")
    fig.text(.570, .88, "History by camera and time slot (%)", ha="center", weight="bold")
    fig.text(.884, .88, "Gates over flow time", ha="center", weight="bold")
    scale(fig, [.175, .853, .17, .011], TOUCH, [0, 2, 10, 25, 50])
    scale(fig, [.465, .853, .21, .011], HISTORY, [0, 1, 5, 10, 20, 40])
    fig.legend([Line2D([], [], color=BLUE, lw=1.8), Line2D([], [], color=ORANGE, lw=1.8, ls="--")],
               ["Query", "History"], ncol=2, frameon=False, loc="center", bbox_to_anchor=(.884, .846),
               fontsize=9, columnspacing=1.3, handlelength=2.1)
    for j, (scene, t) in enumerate(CASES):
        y = .74 - .117 * j - .024 * (j >= 4)
        caption(fig, j, y)
        if j == 4:
            divider(fig, y + .066)
        touch = data["touch"][j, :, :4].mean((0, 1)).reshape(2, 8)
        ax = fig.add_axes([.174, y - .023, .17, .060])
        heat(ax, touch, TOUCH)
        ax.set_yticks([.5, 1.5], ["L", "R"])
        ax.set_xticks(np.arange(8) + .5, range(8) if j in (3, 5) else [])
        ax.axhline(1, color="white", lw=1)
        history = data["history"][j, :, :4].mean((0, 1)).reshape(4, 4, 4)
        for k, tile in enumerate(history):
            x = .384 + .101 * k
            ax = fig.add_axes([x, y - .024, .053, .0795])
            heat(ax, tile, HISTORY)
            ax.set_axis_off()
            if j == 0:
                camera = "External" if k < 2 else "Wrist"
                ax.set_title(f"{camera} {k % 2}", fontsize=8.7, pad=4)
            fig.text(x + .0265, y - .042, f"{tile.sum():.1f}%", ha="center", fontsize=8.5)
        ax = fig.add_axes([.798, y - .029, .17, .088])
        for field, color, ls in (("gq", BLUE, "-"), ("gh", ORANGE, "--")):
            ax.plot(data["tau"][j, :, 0], data[field][j, :, :4].mean(1), color=color, ls=ls, lw=1.6)
        ax.set(xlim=(0, .95), ylim=(0, 1.02))
        ax.set_yticks([0, .5, 1], ["0", ".5", "1"])
        ax.set_xticks([0, .5, .95], ["0", ".5", ".95"] if j in (3, 5) else [])
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(RULE)
        ax.tick_params(labelsize=8, length=0, pad=3)
        ax.grid(linestyle=":", color="#CBD5DD", linewidth=.55)
    fig.text(.03, .029, "Visibility refers to target position. Slot 0 is older, slot 1 newer. "
             "Values below each 4×4 grid sum its 16 cells. Color scales use square roots.", fontsize=9, color=MUTED)
    return fig


def action_maps(data):
    fig = plt.figure(figsize=(12.4, 10.4))
    heading(fig, "NF attention and gates by action position",
            "Vertical lines separate issued positions 0–3 from positions 4–15. Attention averages 8 heads and 20 calls. Gates show all 20 flow times τ.")
    columns = [(.176, "Finger and token (%)", TOUCH, [0, 2, 10, 25, 50]),
               (.401, "Camera and slot (%)", SLOTS, [0, 20, 40, 60, 80]),
               (.615, "Query gate", GATE, [0, .5, 1]), (.818, "History gate", GATE, [0, .5, 1])]
    for x, title, style, ticks in columns:
        fig.text(x + .078, .892, title, ha="center", fontsize=10.5, weight="bold")
        scale(fig, [x, .867, .156, .011], style, ticks)
    for j in range(6):
        y = .745 - j * .121 - .022 * (j >= 4)
        caption(fig, j, y + .038, gap=.021)
        if j == 4:
            divider(fig, y + .114)
        touch = data["touch"][j].mean(0).T
        hist = data["history"][j].mean(0).reshape(16, 4, 16).sum(-1).T
        for k, matrix in enumerate((touch, hist, data["gq"][j], data["gh"][j])):
            x, _, style, _ = columns[k]
            ax = fig.add_axes([x, y, .156, .088])
            heat(ax, matrix, style)
            ax.axvline(4, color="white", linewidth=2)
            ax.axvline(4, color=INK, linewidth=.7)
            ax.set_xticks([.5, 3.5, 7.5, 11.5, 15.5], ["0", "3", "7", "11", "15"] if j in (3, 5) else [])
            if k == 0:
                ax.set_yticks([.5, 4.5, 8.5, 12.5, 15.5], ["L0", "L4", "R0", "R4", "R7"])
                ax.axhline(8, color="white", lw=1)
            elif k == 1:
                ax.set_yticks(np.arange(4) + .5, ["Ext. 0", "Ext. 1", "Wrist 0", "Wrist 1"])
            else:
                ax.set_yticks([.5, 10.5, 19.5], ["0", ".50", ".95"])
                ax.set_ylabel("τ", fontsize=10, labelpad=5, rotation=0, va="center")
    fig.text(.03, .044, "Action positions 0–15 run left to right. L0–L7 and R0–R7 run from older to newer. "
             "History sums each 4×4 grid. Only tactile colors use a square-root scale.", fontsize=9, color=MUTED)
    return fig


def spatial(data):
    fig = plt.figure(figsize=(12.4, 19.4))
    heading(fig, "History attention at native spatial resolution",
            "One 4×4 grid per camera, time slot and action position. Each cell averages 8 heads and 20 flow calls. Slot 0 is older.", .978)
    scale(fig, [.754, .911, .215, .007], HISTORY, [0, 1, 5, 10, 20, 40])
    fig.text(.73, .913, "Cell weight (%)    /    square-root color scale", ha="right", fontsize=9, color=MUTED)
    fig.text(.03, .913, "Columns show action positions. The first four were issued.", fontsize=9.5, color=MUTED)
    for j, (s, t) in enumerate(CASES):
        y = .765 - .146 * j - .009 * (j >= 4)
        fig.text(.03, y + .121, f"{s}    t = {t}     ·     {EVENTS[j][0]}",
                 fontsize=10.5, weight="bold", color=INK)
        ax = fig.add_axes([.112, y, .862, .112])
        grids = data["history"][j].mean(0).reshape(16, 4, 4, 4)
        blocks = np.full((19, 94), np.nan)
        for pos in range(16):
            for slot in range(4):
                blocks[slot * 5:slot * 5 + 4, pos * 6:pos * 6 + 4] = grids[pos, slot]
        heat(ax, blocks, HISTORY)
        ax.set_aspect("equal")
        ax.set_yticks(np.arange(4) * 5 + 2, ["External 0", "External 1", "Wrist 0", "Wrist 1"])
        ax.set_xticks(np.arange(16) * 6 + 2, range(16))
        ax.axvline(23, color=INK, lw=.9)
    return fig


def render(folder, out):
    data = load(folder)
    out.mkdir(mode=0o700, parents=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                         "svg.fonttype": "none", "svg.hashsalt": "nf-retrieval",
                         "pdf.fonttype": 42, "text.usetex": False}):
        for plot in (overview, action_maps, spatial):
            save(plot(data), out / plot.__name__)
    seal(out, dict(kind="NF attention figures", source_sha256=sha(folder / "manifest.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.tables, args.out)
