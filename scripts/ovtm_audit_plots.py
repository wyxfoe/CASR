"""Three descriptive, event-aligned figures. Inputs are the audited states, not video estimates."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np

from ovtm_audit_io import CAP, PLUG, SORT, first

INK, MUTED = "#17253B", "#475871"
Q, V, TEAL, AMBER, LOSS = "#5B0DAD", "#3D78C2", "#128376", "#BC6B00", "#B42E43"
DPI = 300


def sheet(title, subtitle, size=(12, 7.5)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.075, .956, title, color=INK, fontsize=16.5, fontweight="bold", ha="left", va="center")
    fig.text(.075, .909, subtitle, color=MUTED, fontsize=10.3, ha="left", va="center")
    return fig


def key(fig, labels, y=.86, x=.075):
    handles = [Line2D([], [], color=color, lw=1.9, ls=style, label=label) for color, style, label in labels]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x, y), ncol=len(labels), columnspacing=1.5,
               handlelength=2.1, handletextpad=.5, borderaxespad=0, frameon=False, fontsize=9.5)


def save(fig, folder, name):
    fig.savefig(folder/(name+".png"), dpi=DPI, facecolor="white", metadata={"Software": "CASR offline audit"})
    plt.close(fig)


def vline(ax, x, color=LOSS):
    ax.axvline(x, lw=1, ls=(0, (3, 2)), color=color, alpha=.85, zorder=1)


def limit(ax, y):
    ax.axhline(y, lw=1, ls=":", color=MUTED, zorder=1)


def label(ax, x, y, text, color=MUTED, align="left"):
    ax.text(x, y, text, color=color, fontsize=9, transform=ax.transAxes, ha=align, va="center",
            bbox=dict(fc="white", ec="none", alpha=.88, pad=.8))


def dot(ax, x, y, color=LOSS):
    ax.scatter(x, y, s=24, facecolor=color, edgecolor="white", linewidth=.7, zorder=10)


def axes_style(ax, ylabel, ylim, yticks):
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel, labelpad=6, fontsize=10)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator())


def weight(out, lookup, traces):
    fig = sheet("C1    Weight   |   三次盘外失持前，夹爪目标和实测开度先后增大",
                "横轴按 Query 两侧持续无接触的起点归零。其余策略沿用同编号的物理时间。开度为单指位置均值。", (12, 8.3))
    grid = fig.add_gridspec(4, 3, left=.082, right=.979, bottom=.106, top=.778,
                            height_ratios=[1.45, .8, 1., 1.16], wspace=.16, hspace=.23)
    key(fig, [(Q, "--", "Query 下发"), (Q, "-", "Query 实测"), (V, "-", "Vision"),
              (TEAL, "-", "ACT"), (AMBER, "-.", "Hardness · Query"), (LOSS, "--", "两侧持续无接触")], y=.859)
    for col, s in enumerate((7804, 7801, 7807)):
        axes = [fig.add_subplot(grid[i, col]) for i in range(4)]
        a, b, c, e = axes
        k = SORT[0], "query", s
        d, r = traces[k], lookup[k]
        zero = r["both_off_s"]
        x = d["time"]-zero
        ix = (x >= -1.001) & (x <= .501)
        a.set_title(f"{s}    ·    {'轻' if r['label']=='light' else '重'}    ·    失持 {zero:.3f} s",
                    loc="left", fontsize=11.5, fontweight="bold", pad=7)
        a.set_yscale("log")
        c.set_yscale("symlog", linthresh=3)
        axes_style(a, "开度 (mm)" if not col else "", (1.75, 21), [2, 3, 5, 10, 18])
        axes_style(b, "接触顶点数" if not col else "", (-4, 52), [0, 20, 40])
        axes_style(c, "相对位移 (mm)" if not col else "", (-.25, 60), [0, 3, 10, 40])
        axes_style(e, "物块高度 (mm)" if not col else "", (-1, 62), [0, 20, 40, 60])
        for ax in axes:
            ax.set_xlim(-1, .50)
            ax.set_xticks([-1, -.75, -.5, -.25, 0, .25, .5])
            ax.tick_params(labelbottom=ax is e)
            vline(ax, 0)
        for t, p, color, style in ((SORT[0], "vision", V, "-"), (SORT[0], "act", TEAL, "-"),
                                   (SORT[1], "query", AMBER, "-."), (SORT[0], "query", Q, "-")):
            v = traces[t, p, s]
            for ax, name in ((a, "observed_mm"), (c, "relative_mm"), (e, "z_mm")):
                ax.plot(v["time"]-zero, v[name], color=color, lw=1.85 if v is d else 1.35, ls=style)
        a.step(x[ix], d["sent_mm"][ix], where="post", color=Q, lw=1.15, ls="--")
        b.step(x[ix], d["left"][ix], where="post", color=Q, lw=1.7)
        b.step(x[ix], d["right"][ix], where="post", color="#00858D", lw=1.35, ls="--")
        limit(c, 3)
        open_s, drift_s = r["open_050_s"], r["drift_3_s"]
        dot(a, open_s-zero, d["sent_mm"][round(open_s*120)], Q)
        dot(c, drift_s-zero, d["relative_mm"][round(drift_s*120)], Q)
        dot(e, 0, r["z_at_loss_mm"])
        label(a, .04, .81, f"目标张开  {open_s-zero:+.3f} s", Q)
        label(a, .04, .63, f"实测张开  {r['observed_open_s']-zero:+.3f} s", MUTED)
        label(b, .04, .24, f"双指接触中断  {r['first_one_off_s']-zero:+.3f} s")
        label(c, .04, .79, f"漂移达 3 mm    {drift_s-zero:+.3f} s", Q)
        label(e, .04, .20, f"失持高度  {r['z_at_loss_mm']:.1f} mm", LOSS)
    fig.text(.53, .044, "相对失持时间 (s)      ·      接触顶点仅画 Weight 的 Query，紫实线为左指，青虚线为右指",
             ha="center", color=MUTED, fontsize=10)
    save(fig, out, "c1_weight")


def recognition(out, lookup, traces):
    fig = sheet("C2    Recog   |   同一目标盖的两段动作",
                "左列按目标盖首次持续接触对齐。右列按提起后首次连续三帧无目标载荷的起点对齐。每列比较同编号轨迹。")
    grid = fig.add_gridspec(3, 2, left=.084, right=.979, bottom=.11, top=.761, wspace=.24, hspace=.19)
    key(fig, [(Q, "-", "Query 实测"), (V, "-", "Vision 实测"), (INK, "--", "对应颜色虚线为下发目标"),
              (LOSS, "--", "对齐事件"), (MUTED, ":", "诊断或计分阈值")])
    a, b, c = [fig.add_subplot(grid[i, 0]) for i in range(3)]
    e, f, h = [fig.add_subplot(grid[i, 1]) for i in range(3)]
    a.set_title("03   ·   9004     闭合提拉与张开撤离", loc="left", fontweight="bold", pad=8)
    e.set_title("07   ·   9003     接近碗心后的落姿", loc="left", fontweight="bold", pad=8)
    axes_style(a, "双指总开度 (mm)", (15, 87), [20, 40, 60, 80])
    axes_style(b, "末端抬高 (mm)", (-22, 133), [0, 40, 80, 120])
    axes_style(c, "盖根部抬高 (mm)", (-12, 135), [0, 40, 80, 120])
    axes_style(e, "盖心距碗心 XY (mm)", (-1, 29), [0, 6, 12, 18, 24])
    axes_style(f, "盖轴倾角 (°)", (-6, 100), [0, 30, 60, 90])
    h.set_yscale("symlog", linthresh=1)
    axes_style(h, "竖直余量 (mm)", (-32, 2.4), [-20, -5, -1, 0, 1])
    for ax in (a, b, c, e, f, h):
        left = ax in (a, b, c)
        ax.set_xlim((-.55, 2.1) if left else (-.6, .45))
        ax.set_xticks(np.arange(-.5, 2.1, .5) if left else np.arange(-.6, .41, .2))
        ax.tick_params(labelbottom=ax in (c, h))
        vline(ax, 0)
    for ax, line in ((a, 40), (c, 15), (e, 18), (h, 0)):
        limit(ax, line)
    for policy, color in (("vision", V), ("query", Q)):
        k = CAP[0], policy, 9004
        d, r = traces[k], lookup[k]
        x = d["time"]-r["target_touch_s"]
        z0 = d["tcp_z"][first(x >= 0)]
        a.plot(x, d["opening"], color=color, lw=1.85)
        a.step(x, d["command_opening"], color=color, lw=1.15, ls="--", where="post")
        b.plot(x, d["tcp_z"]-z0, color=color, lw=1.85)
        b.step(x, d["command_z"]-z0, color=color, lw=1.15, ls="--", where="post")
        c.plot(x, d["cap_horizontal"], color=color, lw=1.9)
        if r["first_lift_s"] is not None:
            j = round(r["first_lift_s"]*20)
            dot(c, x[j], d["cap_horizontal"][j], color)
            label(c, .035, .8, f"Vision 提起  +{x[j]:.2f} s", color)
        k = CAP[1], policy, 9003
        d, r = traces[k], lookup[k]
        x = d["time"]-r["target_loss_s"]
        margin = d["vertical_margin"]
        for ax, y in ((e, d["xy"]), (f, d["angle"]), (h, margin)):
            ax.plot(x, y, color=color, lw=1.85)
        if policy == "query":
            j = round(r["target_xy_min_s"]*20)
            dot(e, x[j], d["xy"][j], Q)
            dot(h, x[j], margin[j], Q)
            label(e, .955, .79, f"Query 最近  {d['xy'][j]:.2f} mm", Q, "right")
            label(h, .965, .21, f"最近时余量  {margin[j]:+.2f} mm", Q, "right")
        else:
            j = round(r["goal_geometry_s"]*20)
            dot(h, x[j], margin[j], V)
            label(h, .035, .84, f"Vision 入碗  {x[j]:+.2f} s", V)
    label(a, .97, .49, "Query 再张开", Q, "right")
    label(b, .035, .80, "Vision 保持闭合并抬高", V)
    label(f, .035, .8, "Query 翻至近 90°", Q)
    c.set_xlabel("相对首次目标接触 (s)")
    h.set_xlabel("相对目标载荷中断 (s)")
    fig.text(.53, .02, "竖直余量取碗沿到盖心、包围盒底到下限两者的最小值。小于零时，XY 达标仍无法入碗。",
             ha="center", color=MUTED, fontsize=9.5)
    save(fig, out, "c2_recog")


def insertion(out, lookup, traces):
    from ovtm_audit_insert import descending

    fig = sheet("C3    插入   |   静态横向偏差与动态追赶过程",
                "9000 同初态。Query 为独立补录，π0.5 为原始对照。左列同时看物理时间和首次下降深度，右列聚焦前 69 个时刻。",
                (12, 8.1))
    key(fig, [(Q, "-", "Query"), (TEAL, "-", "专家"), (V, "-", "π0.5"),
              (Q, "--", "Query 预测投影相对专家的距离"), (AMBER, "-", "夹内位移"), (LOSS, "--", "标注事件")])
    grid = fig.add_gridspec(3, 2, left=.083, right=.977, bottom=.109, top=.771, wspace=.245, hspace=.42)
    a, b, c = [fig.add_subplot(grid[i, 0]) for i in range(3)]
    e, f, h = [fig.add_subplot(grid[i, 1]) for i in range(3)]
    static = [lookup[PLUG[0], p, 9000] for p in ("query", "expert")]
    q, expert = static
    qd, ed = [traces[PLUG[0], p, 9000] for p in ("query", "expert")]
    dyn = lookup[PLUG[1], "query", 9000]
    delta = (expert["near_t"]-q["near_t"])/20
    a.set_title(f"Precision 04    ·    首次网格接近相差 {delta:.2f} s", loc="left", fontweight="bold", pad=8)
    e.set_title("Dynamic 00    ·    末端沿 Y 追赶移动目标", loc="left", fontweight="bold", pad=8)
    axes_style(a, "径向误差 (mm)", (-3, 62), [0, 15, 30, 45, 60])
    axes_style(b, "径向误差 (mm)", (-2, 45), [0, 10, 20, 30, 40])
    axes_style(c, "夹内位移 (mm)", (-1.5, 30), [0, 7, 14, 21, 28])
    axes_style(e, "末端 Y − 目标 Y (mm)", (-277, 68), [-250, -150, -50, 0, 50])
    f.set_yscale("symlog", linthresh=12)
    h.set_yscale("symlog", linthresh=22)
    axes_style(f, "空间距离 (mm)", (-1, 600), [0, 10, 30, 100, 400])
    axes_style(h, "臂关节 (mrad)", (-2, 1500), [0, 20, 50, 200, 1000])
    for ax in (a, c):
        ax.set_xlim(0, 7.2)
        ax.set_xticks(np.arange(8))
        ax.set_xlabel("物理时间 (s)", labelpad=3)
    b.set_xlim(80, 33)
    b.set_xticks([80, 70, 60, 50, 40, 35])
    b.set_xlabel("首次下降到指定轴向距离 (mm)", labelpad=3)
    for ax in (e, f, h):
        ax.set_xlim(0, 68)
        ax.set_xticks([0, 8, 16, 24, 32, 40, 48, 56, 64])
        ax.set_xlabel("控制步 t   (20 Hz)", labelpad=3)
        ax.axvspan(32, 56, color="#F2F1FC", zorder=0)
    limit(a, 2)
    limit(b, 2)
    limit(e, 0)
    limit(f, 10)
    limit(h, 50)
    for policy, color in (("pi05", V), ("expert", TEAL), ("query", Q)):
        k = PLUG[0], policy, 9000
        d, r = traces[k], lookup[k]
        a.plot(d["time"], d["radial"], color=color, lw=1.9)
        if r["near_t"]/20 <= 7.2:
            i = r["near_t"]
            dot(a, i/20, d["radial"][i], color)
            vline(a, i/20, color)
        c.plot(d["time"], d["local_mm"], color=color, lw=1.9)
        levels = [descending(d, v) for v in np.linspace(80, 33.5, 187)]
        points = [p for p in levels if p and p["prior_t"] < r["near_t"]]
        b.plot([p["depth_mm"] for p in points], [p["radial_mm"] for p in points], color=color, lw=1.9)
        if policy != "pi05":
            dot(b, 50, descending(d, 50)["radial_mm"], color)
        k = PLUG[1], policy, 9000
        d = traces[k]
        x = np.arange(len(d["time"]))
        e.plot(x, d["ee"][:, 1]-d["desired"][:, 1], color=color, lw=1.9)
        if policy != "expert":
            f.plot(x, d["plug_diff"], color=color, lw=1.85)
        if policy == "query":
            f.plot(x, d["raw_diff"], color=Q, ls="--", lw=1.35)
            f.plot(x, d["local_mm"], color=AMBER, lw=1.8)
            ix = np.isfinite(d["rewrite"])
            h.plot(x[ix], d["rewrite"][ix], color=Q, marker="o", ms=3.5, lw=1.65)
            h.plot(x[1:], d["post"][:-1], color=INK, lw=1.35)
    label(a, .32, .78, f"Query   {q['near_t']/20:.2f} s · {q['near_radial_mm']:.2f} mm", Q)
    label(a, .53, .51, f"专家   {expert['near_t']/20:.2f} s · {expert['near_radial_mm']:.2f} mm", TEAL)
    label(b, .96, .80, "50 mm 处", MUTED, "right")
    label(b, .96, .62, f"Query {descending(qd, 50)['radial_mm']:.2f}   /   专家 {descending(ed, 50)['radial_mm']:.2f}", Q, "right")
    vline(c, q["near_t"]/20)
    label(c, .035, .80, "接近后才出现明显夹内位移", Q)
    label(e, .03, .66, "Query 先于专家越过目标 Y", Q)
    vline(f, dyn["plug_diff10_t"])
    label(f, .03, .82, "紫、蓝实线为插头与专家之差", MUTED)
    label(f, .03, .63, f"Query 在 t={dyn['plug_diff10_t']} 达 10 mm", Q)
    vline(h, dyn["rewrite_gt50_t"])
    vline(h, dyn["first_finger_oor_t"])
    label(h, .03, .82, "紫点为改写峰值，深色为臂跟踪 MAE", INK)
    label(h, .03, .61, f"t={dyn['rewrite_gt50_t']} 改写 >50，t={dyn['first_finger_oor_t']} 指差分越界", Q)
    fig.text(.53, .022, "网格间隙 ≤0.2 mm 记为接近。夹内位移在旋转末端坐标系中计算。右列阴影标出 t=32–56。",
             ha="center", color=MUTED, fontsize=9.5)
    save(fig, out, "c3_insert")


def render(out, records, wt, ct, it):
    lookup = {(r["task"], r["policy"], r["scene"]): r for r in records if r["coverage"] == "trajectory"}
    with mpl.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 10,
                         "axes.titlesize": 11.5, "axes.linewidth": .75, "axes.edgecolor": INK,
                         "axes.labelcolor": INK, "text.color": INK, "axes.grid": False,
                         "xtick.direction": "out", "ytick.direction": "out", "xtick.color": INK,
                         "ytick.color": INK, "xtick.labelsize": 8.6, "ytick.labelsize": 8.6,
                         "xtick.major.width": .7, "ytick.major.width": .7, "axes.unicode_minus": True,
                         "axes.spines.top": True, "axes.spines.right": True, "path.simplify": False}):
        weight(out, lookup, wt)
        recognition(out, lookup, ct)
        insertion(out, lookup, it)
