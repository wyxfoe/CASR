"""Plot complete denominators and scene-level lift / completion outcomes.

Figures use the public, de-identified terminal CSV files only. Labels in the
seed-0 UniVTAC panel are a subset of the internal panel, never additional trials.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from paper_nf.B.common import SCENES, SEEDS, bit, check, index, read, release, write

INK, MUTED, GRID = "#132C41", "#425C71", "#CDDAE4"
RED, TEAL, GOLD, PALE = "#BD2736", "#006C65", "#F1AF40", "#E5ECF1"
ACT, DP = "ACT-Tactile", "DP-Tactile"
ORDER = ["V", "D", "NF", "Full"]
LABEL = {"V": "V", "D": "D", "NF": "NF", "Full": "Full", ACT: "ACT-T", DP: "DP-T"}
COLORS = {"V": "#A1B4C4", "D": "#637F96", "NF": RED, "Full": "#405971", ACT: TEAL, DP: "#328C85"}


def export(fig, root, name):
    for ext in ("svg", "pdf", "png"):
        info = {"pdf": {"CreationDate": None, "ModDate": None},
                "svg": {"Date": None}, "png": {"Software": "Matplotlib"}}[ext]
        fig.savefig(root / f"{name}.{ext}", dpi=300, facecolor="white", metadata=info)
    plt.close(fig)


def heading(fig, main, sub):
    fig.text(.035, .947, main, fontsize=16, fontweight="bold", color=INK)
    fig.text(.035, .895, sub, fontsize=10, color=MUTED)


def success(root, out):
    rows = index(read(root / "main_results.csv"), "queue", "mode", "seed")
    panels = [
        ("T1", "all", "A   Recog 07    /    T1", "5 scenes  ·  3 training seeds", ORDER+[ACT]),
        ("T2", "all", "B   Recog 07    /    T2", "15 scenes  ·  3 training seeds", ORDER+[ACT]),
        ("U1", "all", "C   UniVTAC    /    U1", "5 scenes  ·  3 training seeds", ORDER),
        ("U1", "0", "D   UniVTAC    /    U1", "5 scenes  ·  training seed 0 only", ORDER+[ACT, DP])]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5))
    fig.subplots_adjust(left=.068, right=.978, top=.79, bottom=.151, hspace=.674, wspace=.161)
    heading(fig, "Official success across development scenes",
            "Counts above each bar include every success and timeout. The panels use different sets of scenes or training seeds.")
    points = []
    for ax, (q, seed, title, desc, methods) in zip(axes.flat, panels):
        ax.set_axisbelow(True)
        ax.grid(which="major", axis="y", color=GRID, linewidth=.65)
        for name in ("top", "right", "left"):
            ax.spines[name].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, pad=4, colors=MUTED, labelsize=9)
        ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.set_ylim(0, 119)
        ax.set_xlim(-.56, len(methods)-.44)
        ax.set_xticks(range(len(methods)), [LABEL[m] for m in methods])
        ax.text(0, 1.11, title, transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=INK)
        ax.text(1, 1.11, desc, transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)
        for i, mode in enumerate(methods):
            r = rows[q, mode, seed]
            n, d = int(r["success_num"]), int(r["success_den"])
            check(0 <= n <= d and d == len(SCENES[q])*(3 if seed == "all" else 1), "partial panel")
            height = 100*n/d
            points.append(dict(panel=title[0], queue=q, mode=mode, seed=seed, num=n, den=d, percent=height))
            ax.bar(i, height, width=.69, color=COLORS[mode], edgecolor="white", linewidth=.8,
                   hatch="////" if mode == "NF" else None)
            ax.text(i, height+1.6, f"{n}/{d}", ha="center", va="bottom",
                    color=RED if mode == "NF" else INK, fontsize=9.5, weight="bold")
            if mode == "NF":
                ax.get_xticklabels()[i].set_color(RED)
                ax.get_xticklabels()[i].set_weight("bold")
    fig.text(.035, .061, "ACT-T and DP-T use vision and touch. No Recog 07 DP-T checkpoint was available.",
             color=MUTED, fontsize=9)
    fig.text(.035, .028, "Panel D reuses seed 0 from C. Pre-grasp states differ on UniVTAC, so scene IDs are descriptive matches only.",
             color=MUTED, fontsize=9)
    export(fig, out, "success")
    write(out / "success.csv", points)


def matched(root, out):
    episodes = index(read(root / "per_episode.csv"), "queue", "scene", "seed", "mode")
    effects = index(read(root / "paired_effects.csv"), "queue", "contrast", "metric", "subset", "seed")
    fig = plt.figure(figsize=(11.55, 6.7))
    heading(fig, "When did a correct lift lead to completion?",
            "Each cell compares NF and Direct (D) at the same measured initial state and training seed. Columns are separate scenes.")
    legend = [(TEAL, "Both"), (RED, "NF only"), (GOLD, "D only"), (PALE, "Neither")]
    colors = {(1, 1): TEAL, (1, 0): RED, (0, 1): GOLD, (0, 0): PALE}
    axes = fig.add_axes((0, 0, 1, 1))
    axes.set_axis_off()
    for j, (color, name) in enumerate(legend):
        x = .037+j*.122
        axes.add_patch(Rectangle((x, .819), .021, .032, fc=color))
        axes.text(x+.027, .835, name, fontsize=9, va="center", color=INK)
    axes.text(.555, .835, "Upper half     Correct lift       /       Lower half     Official success",
              color=MUTED, va="center", fontsize=9)
    points = []
    dx, dy = .0486, .085
    for q, y in (("T1", .716), ("T2", .367)):
        scenes = SCENES[q]
        axes.text(.035, y+.026, q, color=INK, weight="bold", fontsize=12, va="center")
        for i, scene in enumerate(scenes):
            x = .133+i*dx
            axes.text(x+dx*.45, y+.026, str(scene), color=MUTED, fontsize=9, ha="center", va="center")
        axes.text(.926, y+.026, "NF − D", fontsize=9, color=INK, weight="bold", ha="center", va="center")
        for j, seed in enumerate(SEEDS):
            yt = y-j*dy
            axes.text(.035, yt-dy*.43, "Seed "+seed, fontsize=10, color=MUTED, va="center")
            wins = gap = 0
            for i, scene in enumerate(scenes):
                x = .133+i*dx
                pair = [episodes[q, str(scene), seed, m] for m in ("NF", "D")]
                r = dict(queue=q, scene=scene, seed=seed)
                for h, what in enumerate(("correct_lift", "success")):
                    a, b = tuple(bit(p[what]) for p in pair)
                    r["NF_"+what], r["D_"+what] = a, b
                    axes.add_patch(Rectangle((x, yt-(h+1)*dy*.437), dx*.91, dy*.414,
                                             fc=colors[a, b], ec="none"))
                    if h:
                        gap += a-b
                        wins += int(a>b)
                points.append(r)
            effect = effects[q, "NF-D", "success", "strict", seed]
            check((len(scenes), wins, gap) ==
                  (int(effect["pairs"]), int(effect["wins"]), int(effect["wins"])-int(effect["losses"])),
                  "pairing changed")
            axes.text(.926, yt-dy*.43, f"{gap:+d}" if gap else "0", ha="center", va="center",
                      weight="bold", color=RED if gap > 0 else INK, fontsize=11)
    counts = index(read(root / "paired_lifts.csv"), "queue", "contrast", "seed", "lift")
    for q, y in (("T1", .671), ("T2", .555)):
        c = counts[q, "NF-D", "all", "both"]
        both = [p for p in points if p["queue"] == q and p["NF_correct_lift"] and p["D_correct_lift"]]
        values = []
        for label, cell in (("both_success", (1, 1)), ("left_only_success", (1, 0)),
                            ("right_only_success", (0, 1)), ("neither_success", (0, 0))):
            value = sum((p["NF_success"], p["D_success"]) == cell for p in both)
            check(value == int(c[label]), "completion cell")
            values.append(value)
        check(len(both) == int(c["cell_n"]), q)
        axes.text(.43, y, f"{q}   ·   {len(both)} pairs with two correct lifts",
                  weight="bold", color=INK, fontsize=11)
        text = "Completed    Both {}     NF only {}     D only {}     Neither {}".format(*values)
        axes.text(.43, y-.052, text, color=MUTED, fontsize=10)
    axes.text(.035, .064, "NF − D counts additional completions for NF. Physical resets match, but initial RGB frames differ.",
              color=MUTED, fontsize=9.5)
    axes.text(.035, .029, "Conditioning on a correct lift selects different trajectories. These counts do not establish a causal effect.",
              color=MUTED, fontsize=9.5)
    export(fig, out, "paired_lifts")
    write(out / "paired_lifts.csv", points)


def render(root, out, matched_only=False):
    out.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context({"font.family": "DejaVu Sans", "svg.hashsalt": "nf-development",
                         "svg.fonttype": "none", "pdf.fonttype": 42, "hatch.color": "white",
                         "hatch.linewidth": .85}):
        matched(root, out)
        if not matched_only:
            success(root, out)
    release(out, dict(source="public development tables", complete=not matched_only))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--matched-only", action="store_true")
    args = p.parse_args()
    render(args.tables, args.out, args.matched_only)
