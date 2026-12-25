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


def rough(root, conditions, out):
    """Only recorded rough-prism episodes, with independent state and command axes."""
    receipt = read(conditions / "manifest.json")
    compare = read(root / "manifest.json")
    evidence = conditions / "rough_boundaries.csv"
    require(sha(evidence) == receipt["files"][evidence.name] and all(
            receipt["sources"][schema]["checkpoint"] ==
            compare["sources"]["b_"+schema.lower()]["checkpoint"] for schema in ("S2", "S3")),
            "different condition audit or checkpoint")
    inputs = list(read_csv(evidence))
    positions = list(read_csv(root / "positions.csv"))
    episodes = list(read_csv(root / "episodes.csv"))
    styles = [("S2", PLAN, "o", "-"), ("S3", JUMP, "s", "--")]
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]}):
        fig, axes = plt.subplots(4, 3, figsize=(12.2, 8.6),
                                 gridspec_kw=dict(height_ratios=(1.45, 1, 1, 1)))
        fig.subplots_adjust(left=.086, right=.985, bottom=.072, top=.892, wspace=.195, hspace=.38)
        handles = [Line2D([], [], color=c, lw=1.7, marker=m, markersize=4, ls=ls, label=label)
                   for label, c, m, ls in styles]
        handles.extend([Line2D([], [], color=c, marker=m, markeredgecolor=c, markersize=7,
                               linestyle="", label=l) for c, m, l in
                        ((REF, "v", "First green-pad pose"), (TRACK, "X", "First alarm"),
                         (TARGET, "*", "Orange-pad success"))])
        fig.legend(handles=handles, ncol=5, loc="upper center", frameon=True, framealpha=1,
                   edgecolor="#AAAAAA", fontsize=10, handlelength=2.1, columnspacing=1.7)
        for col, scene in enumerate((8800, 8801, 8803)):
            travel, margin, rewrite, mae = axes[:, col]
            travel.set_title(f"Rough prism   /   {scene}", fontweight="bold", pad=9, fontsize=12)
            for ax in axes[:, col]:
                panel(ax)
            travel.set_xlim(-3, 303)
            travel.set_xticks(range(0, 301, 60))
            travel.set_ylim(-130, 260)
            travel.set_yticks([-100, 0, 100, 200])
            travel.axhline(0, color=OTHER, lw=1, ls=":")
            travel.set_xlabel("State index", fontsize=9.5, labelpad=1)
            for ax, line, limits in ((margin, 0, (-1.65, 3.7)), (rewrite, 50, (-6, 140)), (mae, 5, (-2, 48))):
                ax.set_xlim(-1, 65)
                ax.set_xticks(range(0, 65, 8))
                ax.set_ylim(*limits)
                ax.axhline(line, color=OTHER, lw=1.35, ls=":")
            margin.set_yticks(range(-1, 4))
            mae.set_xlabel("Command index", fontsize=10)
            for schema, color, marker, style in styles:
                def match(r):
                    return r["schema"] == schema and r["scene"] == scene
                episode, = filter(match, episodes)
                pos, seq = list(filter(match, positions)), list(filter(match, inputs))
                require([r["t"] for r in seq] == list(range(0, 65, 8)) and
                        [r["state"] for r in pos] == list(range(episode["steps"]+1)),
                        "incomplete rough-prism record")
                travel.plot([r["state"] for r in pos], [r["projected_mm"] for r in pos],
                            color=color, lw=1.65, ls=style)
                wrong = episode["other_pose_first"]
                if wrong is not None:
                    travel.scatter(wrong, pos[wrong]["projected_mm"], marker="v", s=52, color=REF,
                                   edgecolor="white", linewidth=.6, zorder=4)
                if episode["success"]:
                    travel.scatter(pos[-1]["state"], pos[-1]["projected_mm"], marker="*", s=150,
                                   color=TARGET, edgecolor="white", linewidth=.6, zorder=4)
                for ax, key in ((margin, "margin_z"), (rewrite, "rewrite_mrad"), (mae, "tracking_mae_mrad")):
                    points = [(r["t"], r[key]) for r in seq if r[key] is not None]
                    ax.plot(*zip(*points), color=color, lw=1.6, ls=style, marker=marker, markersize=4)
                    alarms = [(t, y) for t, y in points if t == episode["first_alarm_t"]]
                    if alarms:
                        ax.scatter(*alarms[0], s=80, color=TRACK, marker="X", zorder=5,
                                   edgecolor="white", linewidth=.6)
        for ax, label in zip(axes[:, 0], ("Toward orange (mm)", "Max excess (z)", "Rewrite (mrad)",
                                         "Post-step MAE (mrad)")):
            ax.set_ylabel(label, fontsize=10)
        fig.savefig(out / "rough.png", dpi=300, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conditions", type=Path)
    args = parser.parse_args()
    groups = check_tables(args.tables)
    args.out.mkdir(parents=True, exist_ok=False)
    counts(args.tables, args.out, groups)
    timeline(args.tables, args.out, groups)
    if args.conditions:
        rough(args.tables, args.conditions, args.out)
    write(args.out / "figures.json", dict(tables_sha256=sha(args.tables / "manifest.json"),
          conditions_sha256=sha(args.conditions / "manifest.json") if args.conditions else None,
          script_sha256=sha(__file__), groups=groups, dpi=300,
          files={p.name: sha(p) for p in sorted(args.out.glob("*.png"))}))


if __name__ == "__main__":
    main()
