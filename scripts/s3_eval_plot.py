"""Five aligned, unsmoothed object trajectories and their full-pose events."""
from __future__ import annotations

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from campaign_shared import SCENES
from s3_campaign_contract import LABELS, PAD
from tacmind_rollout import require

STYLE = {"vision": ("#45556b", "-", "o"), "parallel": ("#007f80", (0, (5, 2)), "s"),
         "query": ("#792fb4", (0, (2, 1.6)), "^")}
NAME = {"vision": "Vision", "parallel": "Parallel", "query": "Query"}
PADS = {"orange": "橙", "green": "绿", "none": "未达"}
INK = "#142339"


def _axes(ax, stop, lim, early):
    ax.set_xlim(-.015*stop, stop*1.015)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="#7894b7", lw=.9, ls="--", zorder=1)
    if early:
        ax.set_xticks([0, 4, 8, 12, 16])
        for step in (8, 16):
            ax.axvline(step, color="#7894b7", lw=.8, ls="--", zorder=1)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=4))
    ax.set_yticks([-lim*0.8, 0, lim*0.8])
    ax.tick_params(direction="out", labelsize=9, length=3, width=.75, colors="#40526a")
    for spine in ax.spines.values():
        spine.set_color("#b5c3ce")
        spine.set_linewidth(.75)
    ax.grid(False)


def plot(episodes, projection, output, modes):
    lookup = {(r["mode"], r["scene"]): r for r in episodes}
    traces = defaultdict(list)
    for p in projection:
        series = traces[p["mode"], p["scene"]]
        require(p["state"] == len(series), "missing curve state")
        series.append(p["axis_mm"])
    require(set(traces) == set(lookup), "curve identity")
    early_max = max(abs(a) for trace in traces.values() for a in trace[:17])
    full_max = max(abs(a) for trace in traces.values() for a in trace)
    limits = [max(60, 10*np.ceil(early_max*1.08/10)), max(100, 25*np.ceil(full_max*1.08/25))]
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
                         "text.usetex": False, "axes.unicode_minus": False,
                         "path.simplify": False, "text.color": INK}):
        fig = plt.figure(figsize=(14, 9.5), facecolor="white")
        grid = fig.add_gridspec(5, 3, width_ratios=(1.02, 1.46, 1.16), left=.137, right=.985,
                                top=.85, bottom=.099, hspace=.42, wspace=.16)
        title = "S3 物体实测位移" + ("   /   历史 Vision 复核" if len(modes) == 1 else "   /   五场闭环")
        fig.text(.023, .962, title, size=18, weight="bold", va="center")
        fig.text(.023, .922, "从初始物体位置沿错误垫到正确垫的水平轴投影，正值朝正确侧，单位 mm。",
                 size=11, color="#40526a")
        legend = [Line2D([], [], color=STYLE[m][0], ls=STYLE[m][1], marker=STYLE[m][2], lw=1.6,
                         markersize=5, label=NAME[m] + ("（历史）" if m == "vision" else "")) for m in modes]
        fig.legend(handles=legend, ncol=len(modes), loc="upper right", bbox_to_anchor=(.985, .988),
                   fontsize=11, handlelength=2.4, frameon=True, edgecolor="#bec9d5")
        cols = ((.0, "策略"), (.40, "状态 8"), (.62, "状态 16"), (.81, "首达"), (.99, "成功"))
        for i, s in enumerate(SCENES):
            full_end = max(lookup[m, s]["steps"] for m in modes)
            early, full, text = (fig.add_subplot(grid[i, j]) for j in range(3))
            _axes(early, 16, limits[0], True)
            _axes(full, full_end, limits[1], False)
            text.set_axis_off()
            mid = early.get_position().y0 + early.get_position().height/2
            fig.text(.023, mid+.017, str(s), fontsize=13, weight="bold", va="center")
            fig.text(.023, mid-.014, f'{LABELS[s]} · {PADS[PAD[LABELS[s]]]}垫', size=10, va="center",
                     color="#40526a")
            if not i:
                early.set_title("前 16 步", loc="left", size=12, weight="bold", pad=12)
                full.set_title("全程（按该场最长轨迹）", loc="left", size=12, weight="bold", pad=12)
                for col, title in cols:
                    text.text(col, 1.14, title, va="bottom", ha="right" if col else "left",
                              size=10.5, weight="bold", transform=text.transAxes)
            for j, m in enumerate(modes):
                r, y = lookup[m, s], np.asarray(traces[m, s])
                color, style, marker = STYLE[m]
                require(len(y) == 1+r["steps"], "extrapolated series")
                for ax, ys in ((early, y[:17]), (full, y)):
                    ax.plot(np.arange(len(ys)), ys, lw=1.65, ls=style, color=color, zorder=3)
                for k in (8, 16):
                    if k < len(y):
                        early.scatter(k, y[k], s=23, marker=marker, color=color, edgecolors="white",
                                      lw=.52, zorder=5, clip_on=False)
                hit = r["first_pad_state"]
                if hit is not None:
                    full.scatter(hit, y[hit], marker=marker, s=35, color=color, edgecolors="white", lw=.65,
                                 zorder=5, clip_on=False)
                if not r["success"]:
                    full.scatter(len(y)-1, y[-1], marker="x", s=27, color=color, lw=1.25, zorder=6, clip_on=False)
                def value(x):
                    return "—" if x is None else f"{x:+.2f}"
                pad = "未达" if hit is None else f'{PADS[r["first_pad"]]} {hit}'
                items = (NAME[m], value(r["axis8"]), value(r["axis16"]), pad,
                         str(r["first_goal"]) if r["success"] else "—")
                for (col, _), word in zip(cols, items):
                    text.text(col, .5 + ((len(modes)-1)/2-j)*.335, word, ha="right" if col else "left",
                              va="center", color=color if not col else INK,
                              size=10, weight="normal" if col else "bold", transform=text.transAxes)
                if j < len(modes)-1:
                    text.axhline(.5+((len(modes)-2)/2-j)*.335, color="#e0e7ef", lw=.7)
            text.set_ylim(0, 1)
        fig.text(.023, .038, "横轴为预抓持结束后的状态编号（60 Hz）。全程图实心标记为首次满足任一垫完整位姿，"
                 "叉号为未成功终态。右表首达和成功列为状态编号，横线表示未成功。", size=10, color="#40526a")
        fig.savefig(output, dpi=300, facecolor="white")
        plt.close(fig)
