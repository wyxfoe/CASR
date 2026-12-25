"""300 dpi Vision comparison using measured episodes only."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from uni_state_compare import LABELS, read, read_csv, require, sha, write

PLAN, JUMP, TRACK, REF = "#5B0DAD", "#1194A3", "#C55727", "#3D78C2"
TARGET, OTHER, RECOVERY = "#137C60", "#8B95A2", "#198761"


def check_tables(root):
    m = read(root / "manifest.json")
    require(all(sha(root / k) == v for k, v in m["files"].items()), "comparison tables changed")
    return m["groups"]


def counts(root, out, groups):
    """Grouped hatch style. The hatch identifies official task success."""
    data = list(read_csv(root / "groups.csv"))
    require([r["group"] for r in data] == groups and all(r["n"] == 5 for r in data),
            "missing group or scene")
    with plt.rc_context({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "hatch.color": "white", "hatch.linewidth": 1.3}):
        fig, ax = plt.subplots(figsize=(9.1, 3.7))
        x = np.arange(len(groups))
        series = [("strict_second", "Continuity at t = 8", "#D3D3D3", ""),
                  ("strict_all", "Full continuity", "#A9A9A9", ""),
                  ("success", "Official success", "#D00000", "//")]
        width = .78 / len(series)
        for j, (key, label, color, hatch) in enumerate(series):
            ys = [r[key] for r in data]
            bars = ax.bar(x+(j-1)*width, ys, width, label=label, color=color, hatch=hatch,
                          linewidth=.8, edgecolor="white", zorder=3)
            ax.bar_label(bars, padding=2, fontsize=10, color="#8B0000" if hatch else "#222222",
                         fontweight="bold" if hatch else "normal")
        ax.set_xlim(-.55, len(groups)-.45)
        ax.set_ylim(0, 6.55)
        ax.set_yticks(range(6))
        ax.set_xticks(x, [LABELS[g] for g in groups], fontsize=11.2)
        ax.set_ylabel("Episodes out of five", fontsize=12)
        ax.yaxis.grid(True, color="#EBEBEB", linestyle="--", linewidth=.7)
        ax.set_axisbelow(True)
        for side, spine in ax.spines.items():
            spine.set_visible(side in ("left", "bottom"))
            spine.set_linewidth(.9)
            spine.set_color("#333333")
        ax.tick_params(length=0, labelsize=11)
        leg = ax.legend(ncol=3, framealpha=1, edgecolor="#C8C8C8", loc="upper right",
                        bbox_to_anchor=(.998, 1.0), fancybox=False, fontsize=10, borderpad=.35)
        leg.get_texts()[-1].set_fontweight("bold")
        fig.tight_layout(pad=.7)
        fig.savefig(out / "outcomes.png", dpi=300, facecolor="white")
        plt.close(fig)


def panel(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.)
    ax.tick_params(direction="out", length=4, width=.8, labelsize=9)
    ax.grid(False)


def labels(t):
    return "–" if t is None else str(t)


def timeline(root, out, groups):
    """Early actions, all measured rewrites and task geometry on separate axes."""
    def grouped(name):
        rows = [r for r in read_csv(root / (name+".csv")) if r["scene"] == 8801]
        return {g: [r for r in rows if r["group"] == g] for g in groups}
    summaries, steps, positions = map(grouped, ("episodes", "steps", "positions"))
    top = max(max(r["goal_mm"], r["other_mm"]) for g in groups for r in positions[g])
    ymax = 50*np.ceil(top*1.06/50)
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "text.usetex": False}):
        n = len(groups)
        fig, axes = plt.subplots(n, 3, figsize=(14.3, 1.92*n+1.46), squeeze=False,
                                 gridspec_kw=dict(width_ratios=(1, 1.22, 1.22)))
        fig.subplots_adjust(left=.136, right=.99, bottom=.79/fig.get_figheight(),
                            top=1-.97/fig.get_figheight(), wspace=.19, hspace=.36)
        for ax, title in zip(axes[0], ("Commands 0–48  (mrad)", "Replanning  (mrad)",
                                      "Object to pad target  (mm)")):
            ax.set_title(title, fontsize=12, fontweight="bold", pad=9)
        handles = [Line2D([], [], color=c, lw=1.7, marker=m, markersize=4, ls=style, label=l)
                   for c, m, style, l in ((PLAN, "o", "-", "Rewrite"), (JUMP, None, "-", "Sent jump"),
                   (TRACK, None, "-", "Post-step MAE"), (REF, None, "--", "50 mrad"),
                   (TARGET, None, "-", "Correct pad"), (OTHER, None, "-", "Other pad"),
                   (PLAN, "*", "", "Max rewrite"), (RECOVERY, None, "--", "Recovery after jump / MAE"))]
        fig.legend(handles=handles, ncol=8, loc="upper center", frameon=True, framealpha=1,
                   edgecolor="#AAAAAA", fontsize=9.5, handlelength=1.8, columnspacing=1.15)
        for i, group in enumerate(groups):
            a, b, c = axes[i]
            episode, = summaries[group]
            records, pos = steps[group], positions[group]
            require(len(records) == episode["steps"] == len(pos)-1, "timeline alignment")
            x = [r["t"] for r in records]
            tx = [r["state"] for r in pos]
            cut = min(len(records), 49)
            bd = [r for r in records if r["rewrite_mrad"] is not None]
            arm = [r["t"] for r in bd]
            delta = [r["rewrite_mrad"] for r in bd]
            maximum = episode["max_rewrite_t"]
            for ax in (a, b, c):
                panel(ax)
            for ax in (a, b):
                ax.set_yscale("log")
                ax.set_ylim(.001, 5200)
                ax.yaxis.set_major_locator(FixedLocator([.01, .1, 1, 10, 100, 1000]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
                ax.axhline(50, color=REF, linestyle="--", lw=1.2)
                limit = 6 if ax is a else len(arm)
                ax.plot(arm[:limit], delta[:limit], marker="o", markersize=3.2, color=PLAN, lw=1.3, zorder=4)
                if episode["recovery_start_t"] is not None:
                    ax.axvline(episode["recovery_start_t"], color=RECOVERY, lw=1.15, ls="--", alpha=.85)
            a.set_xticks([0, 8, 16, 24, 32, 40, 48])
            a.set_xlim(-.5, 49)
            a.plot(x[1:cut], [r["jump_mrad"] for r in records[1:cut]], color=JUMP, lw=1.3)
            a.plot(x[:cut], [r["tracking_mae_mrad"] for r in records[:cut]], color=TRACK, lw=1.3)
            b.scatter([maximum], [episode["max_rewrite_mrad"]], marker="*", s=110, color=PLAN,
                      edgecolors="white", linewidths=.6, zorder=5)
            for ax in (b, c):
                ax.set_xlim(-4, 304)
                ax.set_xticks(range(0, 301, 60))
            c.set_ylim(-.03*ymax, ymax)
            c.plot(tx, [r["other_mm"] for r in pos], color=OTHER, lw=1.35)
            c.plot(tx, [r["goal_mm"] for r in pos], color=TARGET, lw=1.55)
            c.scatter([tx[-1]], [pos[-1]["goal_mm"]], s=22, edgecolor="white", linewidth=.6,
                      color=TARGET, zorder=5)
            a.text(-.49, .85, LABELS[group], transform=a.transAxes, fontsize=12, fontweight="bold")
            message = ("Success" if episode["success"] else "Timeout" if episode["reason"] == "step_limit"
                       else "Early stop")
            a.text(-.49, .67, f"{message} · {episode['steps']}", transform=a.transAxes, fontsize=9.5)
            a.text(-.49, .07, "Alarm   "+labels(episode["first_alarm_t"])+
                   "\nRecover   "+labels(episode["recovery_start_t"])+
                   "\nPeak   "+str(maximum), transform=a.transAxes, fontsize=9.2, linespacing=1.48)
        for ax, label in zip(axes[-1], ("Command index", "Command index", "State index")):
            ax.set_xlabel(label, fontsize=11)
        fig.savefig(out / "timeline_8801.png", dpi=300, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups = check_tables(args.tables)
    args.out.mkdir(parents=True, exist_ok=False)
    counts(args.tables, args.out, groups)
    timeline(args.tables, args.out, groups)
    write(args.out / "figures.json", dict(tables_sha256=sha(args.tables / "manifest.json"),
          script_sha256=sha(__file__), groups=groups, dpi=300,
          files={p.name: sha(p) for p in sorted(args.out.glob("*.png"))}))


if __name__ == "__main__":
    main()
