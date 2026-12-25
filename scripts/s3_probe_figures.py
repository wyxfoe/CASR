"""Draw the S3 first plans and paired noise distributions from a sealed CPU report."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from campaign_shared_plan import read, sha, write
from s3_campaign_contract import LABELS, MODES, PAD, SCENES, require
from s3_probe_stats import DIRECTIONS, DRAWS, direction

INK, MUTED, RULE = "#172F46", "#495F72", "#CCD8DF"
COLORS = {"orange": "#D1681A", "green": "#087960", "undetermined": "#B7C4CE"}
PALETTE = {"vision": "#455664", "parallel": "#166BBD", "query": "#A13A81"}
MARKERS = {"vision": "o", "parallel": "s", "query": "^"}
CHINESE = {"orange": "橙", "green": "绿", "undetermined": "未定"}
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
         "text.usetex": False, "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": RULE, "axes.linewidth": .8, "text.color": INK, "axes.labelcolor": INK,
         "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10, "axes.unicode_minus": True}


def title(fig, heading, note):
    fig.text(.032, .953, heading, weight="bold", size=19, va="center")
    fig.text(.032, .903, note, color=MUTED, size=11, va="center")
    fig.text(.967, .95, "UniVTAC   /   S3   ·   seed 0", ha="right", color=MUTED, size=11)


def load_tables(src):
    info = read(src / "checks.json")
    require(info["stage"] == "all" and info["verified_keys"] == 480 and not info["missing"],
            "complete probe report required")
    tables = {}
    for stem in ("initial_steps", "noise_draws", "noise_summary"):
        path = src / (stem + ".csv")
        require(info["files"][path.name] == sha(path), "changed table " + stem)
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == info["rows"][stem], "row count mismatch")
        tables[stem] = rows
    return tables


def noise_plot(tables):
    data = {(int(r["scene"]), r["mode"], int(r["draw"])): r for r in tables["noise_draws"]}
    stats = {(int(r["scene"]), r["mode"]): r for r in tables["noise_summary"]}
    fig = plt.figure(figsize=(14, 8.1))
    title(fig, "同一初态下，首块选向随噪声怎样变化？",
          "第 8 步 J7 目标相对初态的变化量。低于 −1 mrad 记为橙向，高于 +1 mrad 记为绿向，其余记为未定。")
    grid = fig.add_gridspec(1, 4, left=.032, right=.978, top=.79, bottom=.115,
                            width_ratios=(1.7, 3.4, 3.45, 1.45), wspace=.065)
    label, strip, draws, counts = [fig.add_subplot(g) for g in grid]
    sep = 3.58
    for ax in (label, strip, draws, counts):
        ax.set_ylim(4*sep+2.62, -.62)
        ax.set_yticks([])
        ax.tick_params(length=0, pad=6)
        ax.spines[["left", "bottom"]].set_visible(False)
        for i in range(4):
            ax.axhline(i*sep+1+sep/2, color=RULE, lw=.8, zorder=-2)
    for ax, lim in ((label, 1), (counts, 4)):
        ax.set_xlim(0, lim)
        ax.set_xticks([])
    label.text(0, 1.04, "场景与目标", transform=label.transAxes, weight="bold")
    label.text(.58, 1.04, "策略", transform=label.transAxes, weight="bold")
    strip.set_xlim(-30, 30)
    strip.set_xticks(np.arange(-30, 31, 10))
    strip.set_title("J7 变化量（mrad）", weight="bold", size=11, pad=14)
    strip.grid(axis="x", color="#DBE3E8", lw=.65, linestyle="--", zorder=-2)
    strip.axvspan(-1, 1, color="#E0E8EE", zorder=-1)
    draws.set_xlim(-.5, DRAWS-.5)
    draws.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
    draws.set_title("共享噪声编号 · 每列对应一次抽样", weight="bold", size=11, pad=14)
    for j, text in enumerate(("橙", "绿", "未定", "命中")):
        c = [COLORS["orange"], COLORS["green"], MUTED, INK][j]
        counts.text((j+.5)/4, 1.04, text, ha="center", transform=counts.transAxes, color=c, weight="bold")
    for i, scene in enumerate(SCENES):
        base = sep*i
        goal = PAD[LABELS[scene]]
        label.text(0, base+.55, str(scene), weight="bold", size=13, va="center")
        label.text(0, base+1.45, f"{LABELS[scene]} · {CHINESE[goal]}垫", color=COLORS[goal], va="center")
        for j, mode in enumerate(MODES):
            y = base+j
            label.text(.58, y, mode.title(), va="center")
            s = stats[scene, mode]
            x = np.array([float(data[scene, mode, d]["dj7_mrad_8"]) for d in range(DRAWS)])
            require(abs(x).max() < 30, "J7 outside figure bounds")
            first, median, last = (float(s[k+"_mrad"]) for k in ("q1", "median", "q3"))
            np.testing.assert_array_equal([first, median, last], np.percentile(x, [25, 50, 75]))
            # Fixed offset by draw number. No random jitter or reranking by result.
            offset = ((np.arange(DRAWS)*13) % DRAWS - 15.5) / 62
            strip.scatter(x[1:], y+offset[1:], s=10, c=[COLORS[direction(v)] for v in x[1:]],
                          edgecolors="none", alpha=.65, zorder=3)
            strip.plot([first, last], [y, y], color=INK, lw=2, zorder=4)
            strip.plot([median]*2, [y-.19, y+.19], color=INK, lw=1.6, zorder=5)
            strip.scatter(x[0], y-.21, s=28, facecolors="white", edgecolors=INK, linewidths=1, zorder=6)
            for d, v in enumerate(x):
                draws.add_patch(Rectangle((d-.47, y-.35), .94, .70, facecolor=COLORS[direction(v)],
                                          edgecolor="none"))
            nums = [int(s[k+"_count"]) for k in DIRECTIONS]
            require(nums == [sum(direction(v) == k for v in x) for k in DIRECTIONS], "wrong counts")
            for k, val in enumerate([*nums, int(s["target_count"])]):
                counts.text(k+.5, y, str(val), va="center", ha="center",
                            color=INK if k == 3 else MUTED, weight="bold" if k == 3 else "normal")
    fig.text(.032, .034, "散点代表 32 次抽样，横线覆盖四分位区间，竖线为中位数，空心圆为原噪声。"
             "同场景同列逐元素共享噪声。命中指指令方向与目标一致，分母为 32。", color=MUTED, size=10)
    return fig


def initial_plot(tables):
    steps = {(int(r["scene"]), r["mode"], int(r["k"])): r for r in tables["initial_steps"]}
    require(len(steps) == 240, "incomplete first plans")
    fig, axes = plt.subplots(3, 5, figsize=(14, 8.1))
    fig.subplots_adjust(left=.08, right=.975, top=.791, bottom=.247, wspace=.108, hspace=.18)
    title(fig, "原始噪声下的首块指令", "各场景内三种策略共享历史观测和原始噪声。纵轴为指令相对初始实测位置的变化量。")
    legend = [Line2D([], [], color=PALETTE[m], marker=MARKERS[m], markersize=6,
                     lw=1.8, label=m.title()) for m in MODES]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.979, .934), ncol=3, frameon=False)
    specs = (("dj7_mrad", "J7（mrad）", [-100, -50, 0, 50, 100], (-110, 117)),
             ("dj1_mrad", "J1（mrad）", [-60, -30, 0, 30, 60, 90], (-70, 95)),
             ("df1_um", "首指（μm）", [-80, -40, 0, 20], (-100, 33)))
    for j, scene in enumerate(SCENES):
        goal = PAD[LABELS[scene]]
        axes[0, j].set_title(f"{scene}   {LABELS[scene]} · {CHINESE[goal]}垫",
                             color=COLORS[goal], size=11, pad=10, weight="bold")
        for i, (field, label, ticks, limits) in enumerate(specs):
            ax = axes[i, j]
            ax.set(xlim=(0, 16.28), ylim=limits, xticks=[0, 4, 8, 12, 16], yticks=ticks)
            ax.tick_params(labelsize=8.5, length=0, pad=5, labelleft=j == 0, labelbottom=i == 2)
            if j == 0:
                ax.set_ylabel(label, fontsize=11, weight="bold")
            ax.axvspan(8, 16, color="#F0F4F7", zorder=-2)
            ax.axvline(8, color="#7E909E", lw=.8, zorder=-1)
            ax.grid(axis="y", color="#DEE6EB", lw=.6, linestyle="--", zorder=-1)
            ax.axhline(0, lw=.8, color="#92A3AF")
            for m in MODES:
                y = [0.] + [float(steps[scene, m, k][field]) for k in range(1, 17)]
                require(limits[0] < min(y) <= max(y) < limits[1], "plan outside figure bounds")
                ax.plot(range(9), y[:9], c=PALETTE[m], lw=1.8)
                ax.plot(range(8, 17), y[8:], c=PALETTE[m], lw=1.5, ls=(0, (3, 1.8)))
                ax.scatter(8, y[8], s=31, marker=MARKERS[m], c=PALETTE[m],
                           linewidth=.55, edgecolors="white", zorder=4)
        mid = sum(axes[2, j].get_position().intervalx)/2
        for i, m in enumerate(MODES):
            delta = float(steps[scene, m, 8]["dj7_mrad"])
            fig.text(mid, .143-i*.031, f"{delta:+.2f}", ha="center", va="center", color=PALETTE[m])
    for i, m in enumerate(MODES):
        fig.text(.031, .143-i*.031, m.title(), weight="bold", color=PALETTE[m], va="center")
    fig.text(.031, .174, "第 8 步 J7（mrad）", weight="bold")
    fig.text(.031, .026, "横轴为首块内步数，0 为参考初态。实线为前八步指令，虚线为同一计划的后八步。"
             "闭环会在执行前八步后重新规划，虚线仅描述原计划趋势。", color=MUTED, size=10)
    return fig


def render(src, out):
    tables = load_tables(src)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    with plt.rc_context(STYLE):
        for stem, draw in (("noise_distribution", noise_plot), ("initial_actions", initial_plot)):
            fig = draw(tables)
            path = out / (stem + ".png")
            fig.savefig(path, facecolor="white", dpi=300)
            plt.close(fig)
            files[path.name] = sha(path)
    write(out / "figures.json", dict(tables_sha256=sha(src / "checks.json"), dpi=300, files=files))
    print("PROBE_FIGURES", files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.tables, args.out)


if __name__ == "__main__":
    main()
