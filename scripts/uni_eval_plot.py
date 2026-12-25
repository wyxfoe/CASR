"""Paper-style 300 dpi figures, plotted only over observed states and executed command indices."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from fm_boundary_audit import save_json, table
from tacmind_rollout import checksum, require
from uni_eval_compare import cohort, load_cohorts
from univtac_data import MODES

# Adapted from plot-from-data's line_training_curve style, with separate glyphs for policy identity.
PURPLE, CYAN, BLUE = "#5B0DAD", "#5BBCCA", "#3D78C2"
COLORS = dict(vision=PURPLE, parallel="#087F8C", query="#CE5805", hybrid="#8B315E")
MARKERS = dict(vision="o", parallel="s", query="^", hybrid="D")
INK = "#172335"
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
         "text.usetex": False, "axes.labelcolor": INK, "axes.edgecolor": INK, "text.color": INK,
         "axes.labelsize": 11.5, "axes.labelweight": "bold", "axes.titlesize": 12, "axes.titleweight": "bold",
         "xtick.color": INK, "ytick.color": INK, "legend.fontsize": 9.5}


def axes_style(ax, title, unit, limits, ticks, xlabel):
    ax.set_title(title, loc="left", pad=9)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(unit)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.)
    ax.tick_params(labelsize=10, direction="out", length=4, width=.8)


def log_y(ax, ticks):
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))


def finish(fig, out):
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)


def label(ax, xy, xytext, text, color, align="left"):
    ax.annotate(text, xy, xytext=xytext, color=color, fontsize=9.5, ha=align, va="center",
                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=1.4),
                arrowprops=dict(arrowstyle="-", lw=1, color=color, shrinkB=3))


def parallel_turn(data, out):
    """The other pad was reached before the first continuity alarm in both runs."""
    rows = [cohort(data, "parallel", "S1", s) for s in (8800, 8803)]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.1))
    fig.subplots_adjust(left=.08, right=.982, top=.845, bottom=.10, wspace=.235, hspace=.51)
    fig.text(.08, .949, "Parallel S1  /  Both objects reached the wrong pad before the first tracking alarm",
             fontsize=16, weight="bold", va="center")
    fig.text(.08, .895, "The late return succeeded in 8803. In 8800 the object was still 0.346 mm too high at the last state.",
             color="#465B73", fontsize=11.5)
    early = [0, 8, 16, 24, 32, 40, 48, 56, 64]
    late = [270, 275, 280, 285, 290, 295, 300]
    axes_style(axes[0, 0], "(a)  Initial transport", "Pad-axis travel (mm)", (-1, 65), early, "State index")
    axes_style(axes[0, 1], "(b)  Return toward the correct pad", "Pad-axis travel (mm)", (269, 301), late, "State index")
    axes_style(axes[1, 0], "(c)  Tracking after each command", "Arm MAE (mrad)", (-1, 65), early, "Command index")
    axes_style(axes[1, 1], "(d)  Height above the correct pose", "Height error (mm)", (269, 301), late, "State index")
    for ax, value in zip(axes.flat, (-80, 80, 5, 10)):
        ax.axhline(value, color=BLUE, lw=1.5, ls="--", zorder=1)
    axes[0, 0].set_ylim(-96, 8)
    axes[0, 1].set_ylim(-20, 114)
    axes[1, 1].set_ylim(0, 55)
    log_y(axes[1, 0], [.01, .1, 1, 5, 50])
    axes[1, 0].set_ylim(.008, 100)
    for r, color, marker in zip(rows, (PURPLE, CYAN), ("o", "s")):
        n = r.r["steps"]
        x = np.arange(n+1)
        ys = (r.g["axis_mm"], r.g["axis_mm"], r.m["post_mae_mrad"], r.g["goal_z_mm"])
        for i, (ax, y) in enumerate(zip(axes.flat, ys)):
            ax.plot(x[:len(y)], y, color=color, label=str(r.r["scene"]), lw=1.7,
                    marker=marker, ms=4, markevery=4 if i in (0, 2) else 2, zorder=3)
        t = r.r["first_other_pose_state"]
        axes[0, 0].scatter([t], [r.g["axis_mm"][t]], s=55, facecolor="white", edgecolor=color, lw=1.8, zorder=4)
        axes[1, 1].scatter([n], [r.g["goal_z_mm"][n]], s=55, facecolor="white", edgecolor=color, lw=1.8, zorder=4)
        require(r.r["first_alarm_t"] == 40 and t in (31, 33), "check Parallel annotations")
    axes[0, 0].text(1, -88, "Other pad (approx.)", color=BLUE, fontsize=9.5)
    axes[0, 1].text(270, 86, "Goal (approx.)", color=BLUE, fontsize=9.5)
    axes[1, 0].text(1, 7, "5 mrad", color=BLUE, fontsize=9.5)
    axes[1, 1].text(270, 12.5, "10 mm limit", color=BLUE, fontsize=9.5)
    for i, (r, c, p) in enumerate(zip(rows, (PURPLE, "#087F8C"), ((38, -47), (23, -55)))):
        t = r.r["first_other_pose_state"]
        label(axes[0, 0], (t, r.g["axis_mm"][t]), p, str(t), c)
    axes[1, 0].axvline(40, color=PURPLE, lw=1.2, ls="--", alpha=.72)
    axes[1, 0].text(38, 42, "First alarm at 40", color=PURPLE, ha="right", fontsize=9.5)
    a, b = rows
    require(a.r["steps"] == 300 and b.r["steps"] == 297
            and round(a.g["goal_z_mm"][-1]-10, 3) == .346, "wrong late events")
    label(axes[1, 1], (300, a.g["goal_z_mm"][-1]), (299, 33), "300   10.346 mm", PURPLE, "right")
    label(axes[1, 1], (297, b.g["goal_z_mm"][-1]), (287, 4), "297   8.557 mm", "#087F8C", "center")
    axes[0, 1].legend(loc="lower right", edgecolor="#AAA", facecolor="white", framealpha=1, ncol=2)
    finish(fig, out)


def scene_8801(data, out):
    trials = [cohort(data, m, "S1", 8801) for m in MODES]
    fig, axes = plt.subplots(3, 2, figsize=(13.4, 10.7))
    fig.subplots_adjust(left=.081, right=.983, top=.891, bottom=.069, wspace=.225, hspace=.53)
    fig.text(.081, .957, "Scene 8801  /  S1 across four policies", fontsize=17, weight="bold")
    fig.text(.081, .924, "Rough prism → orange pad. Curves stop at termination. Open symbols mark replanning boundaries.",
             fontsize=11, color="#465B73")
    handles = [Line2D([], [], color=COLORS[m], lw=1.8, marker=MARKERS[m], ms=5.5, label=m.title()) for m in MODES]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.987, .988), ncol=4, borderpad=.55,
               facecolor="white", edgecolor="#AAA", framealpha=1., columnspacing=1.3, handletextpad=.5)
    early, full = [0, 8, 16, 24, 32, 40, 48], [0, 48, 96, 144, 192, 240, 300]
    axes_style(axes[0, 0], "(a)  Motion toward the correct side", "Pad-axis travel (mm)", (-1, 49), early, "State index")
    axes_style(axes[0, 1], "(b)  Distance above target height", "Height error (mm)", (-1, 49), early, "State index")
    axes_style(axes[1, 0], "(c)  Same-time plan rewrite", "Max joint (mrad)", (6, 50), early[1:], "Command index")
    axes_style(axes[1, 1], "(d)  Tracking after each command", "Arm MAE (mrad)", (-1, 49), early, "Command index")
    axes_style(axes[2, 0], "(e)  Full transport", "Pad-axis travel (mm)", (-5, 305), full, "State index")
    axes_style(axes[2, 1], "(f)  Full replanning history", "Max joint (mrad)", (-5, 305), full, "Command index")
    for ax, value in zip(axes.flat, (80, 10, 50, 5, 80, 50)):
        ax.axhline(value, color=BLUE, lw=1.35, ls="--", zorder=1)
    axes[2, 0].axhline(-80, color=BLUE, lw=1.35, ls="--", zorder=1)
    for ax in axes[:2].flat:
        ax.axvline(24, color=PURPLE, lw=1, ls="--", alpha=.5, zorder=1)
    for trial, mode in zip(trials, MODES):
        n = trial.r["steps"]
        g, m = trial.g, trial.m
        for i, (ax, y) in enumerate(zip(axes.flat, (g["axis_mm"], g["goal_z_mm"], m["rewrite_mrad"],
                                                      m["post_mae_mrad"], g["axis_mm"], m["rewrite_mrad"]))):
            hi = min(49, len(y)) if i < 4 else len(y)
            x = np.arange(hi) if i not in (2, 5) else np.arange(8, hi, 8)
            mark = None if i in (2, 5) else list(range(0, hi, 8))
            ax.plot(x, y[x], color=COLORS[mode], lw=1.65 if i != 3 else 1.24,
                    marker=MARKERS[mode], markevery=mark, ms=4.8 if i != 3 else 3.6, markerfacecolor="white",
                    markeredgewidth=1.25, zorder=3)
            if i in (0, 1, 4) and n < hi:
                ax.scatter(n, y[n], marker=MARKERS[mode], s=32, color=COLORS[mode], zorder=4)
    log_y(axes[1, 0], [1, 5, 20, 50, 200])
    log_y(axes[1, 1], [.01, .1, 1, 5, 50])
    log_y(axes[2, 1], [1, 5, 50, 500, 1000])
    for ax in (axes[1, 0], axes[1, 1], axes[2, 1]):
        ax.margins(y=.1)
    v = trials[0]
    require(v.r["first_alarm_t"] == 24 and v.r["recovery_after_alarm_t"] == 33 and
            v.r["first_other_pose_state"] == 110 and v.r["max_rewrite_t"] == 208, "changed Vision events")
    label(axes[1, 0], (24, v.m["rewrite_mrad"][24]), (12, 140), "Vision alarm", PURPLE)
    label(axes[1, 1], (33, v.m["post_mae_mrad"][33]), (29, 26), "Recovery at 33", PURPLE)
    label(axes[2, 0], (110, v.g["axis_mm"][110]), (54, -155), "Other pose at 110", PURPLE)
    label(axes[2, 1], (208, v.m["rewrite_mrad"][208]), (181, 650), "950.7 at 208", PURPLE, "right")
    q = cohort(data, "query", "S1", 8801)
    require(q.r["first_alarm_t"] == 40 and q.r["recovery_after_alarm_t"] == 81 and
            q.r["max_rewrite_t"] == 256, "changed Query events")
    label(axes[1, 0], (40, q.m["rewrite_mrad"][40]), (39, 6.8), "Query alarm", COLORS["query"], "center")
    label(axes[2, 0], (81, q.g["axis_mm"][81]), (61, 114), "Recovery at 81", COLORS["query"])
    label(axes[2, 1], (256, q.m["rewrite_mrad"][256]), (236, 10), "114.0 at 256", COLORS["query"], "center")
    finish(fig, out)


def query_geometry(data, out):
    from uni_eval_gates import gate_masks
    r = cohort(data, "query", "S1", 8801)
    masks, xy, z = gate_masks(r.g)
    require(masks["cos"].all() and not masks["pose"].any() and r.r["nearest_goal_state"] == 238
            and r.r["first_alarm_t"] == 40 and masks["xy"][32] and not masks["xy"][33]
            and np.flatnonzero(masks["z"])[0] == 242 and round(z[238]-10, 3) == 1.963,
            "check Query event annotations")
    fig, axes = plt.subplots(1, 2, figsize=(12.9, 4.8))
    fig.subplots_adjust(left=.072, right=.981, top=.747, bottom=.147, wspace=.212)
    fig.text(.072, .907, "Query S1  /  Scene 8801", fontsize=16, weight="bold")
    fig.text(.072, .828, "Both errors must be negative at the same state. Orientation passed throughout.",
             fontsize=11, color="#465B73")
    for i, (ax, ticks, title) in enumerate(zip(axes, (range(24, 49, 4), range(226, 249, 2)),
             ("(a)  Retreat before the first alarm", "(b)  The last approach to the goal"))):
        axes_style(ax, title, "Error beyond limit (mm)", (ticks[0]-.4, ticks[-1]+.4), list(ticks), "State index")
        ax.set_ylim(-14, 37)
        ax.set_yticks([-10, 0, 10, 20, 30])
        ax.axhline(0, color=BLUE, lw=1.3, ls="--")
        x = np.arange(ticks[0], ticks[-1]+1)
        for y, color, marker, name in ((xy-20, PURPLE, "o", "max(|x|, |y|) − 20 mm"),
                                       (z-10, "#087F8C", "s", "|z| − 10 mm")):
            ax.plot(x, y[x], marker=marker, ms=4.6, lw=1.65, color=color, label=name,
                    markerfacecolor="white", markeredgewidth=1.3)
    axes[0].axvline(40, color="#6E7D95", ls="--", lw=1.1)
    axes[0].text(39.5, 30, "First alarm at 40", va="center", ha="right", fontsize=10, color=INK)
    label(axes[0], (32, xy[32]-20), (25, -8), "32   −0.045 mm", PURPLE)
    label(axes[0], (32, z[32]-10), (31, 23), "32   +10.695 mm", "#087F8C")
    label(axes[1], (238, z[238]-10), (234, 22), "238   +1.963 mm", "#087F8C")
    label(axes[1], (242, xy[242]-20), (238.7, 29), "242   +9.611 mm", PURPLE)
    label(axes[1], (242, z[242]-10), (247, -9), "242   −0.060 mm", "#087F8C", "right")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.986, .976), ncol=2, borderpad=.55,
               facecolor="white", edgecolor="#AAA", framealpha=1., columnspacing=1.3, handletextpad=.5)
    finish(fig, out)


def range_alarms(original, root, data, out):
    from uni_eval_ranges import analyze, limits, training

    bounds = training(original)
    reference = list(limits(bounds))
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.8))
    fig.subplots_adjust(left=.079, right=.978, top=.876, bottom=.077, hspace=.48, wspace=.223)
    fig.text(.079, .95, "Observed inputs at replanning times", fontsize=17, weight="bold")
    fig.text(.079, .918, "Vertical lines mark each first alarm. The shaded band spans the current finger values in 515 training windows.",
             color="#465B73", fontsize=10.8)
    for i, (mode, s) in enumerate((("hybrid", 8800), ("query", 8801))):
        r = cohort(data, mode, "S1", s)
        ep, packets, _ = analyze(original, root, r, bounds, reference)
        require(ep["first_alarm_t"] == 40 and ep["n"] == 38, "incompatible annotations")
        x = [q["t"] for q in packets]
        letters = "ace" if i == 0 else "bdf"
        titles = [f"{mode.title()} S1  /  {s}", "Arm columns outside their training ranges",
                  "Current first finger"]
        for ax, num, title, unit in zip(axes[:, i], letters, titles,
                                       ("Rewrite (mrad)", "Number of columns", "Position (mm)")):
            axes_style(ax, f"({num})  {title}", unit, (-5, 305),
                       [0, 40, 80, 120, 160, 200, 240, 280], "Command index")
            ax.axvline(ep["first_alarm_t"], color="#68778C", lw=1.2, ls="--", zorder=1)
        a, b, c = axes[:, i]
        a.axhline(50, color=BLUE, lw=1.35, ls="--", zorder=1)
        a.plot(x[1:], [q["rewrite_mrad"] for q in packets[1:]], color=PURPLE, marker="o",
               ms=4.5, lw=1.6, markerfacecolor="white", markeredgewidth=1.3)
        log_y(a, [1, 5, 50, 500, 1000])
        a.set_ylim(.7, 1960)
        t = ep["peak_rewrite_t"]
        peak = ep["peak_rewrite_mrad"]
        a.scatter(t, peak, color=PURPLE, s=34, zorder=4)
        a.text(.026, .915, "Alarm at 40", va="center", transform=a.transAxes, color=INK, fontsize=9.2,
               bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
        a.text(.974, .915, f"Peak {peak:.1f} at {t}", va="center", ha="right", transform=a.transAxes,
               color=PURPLE, fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
        for key, name, col, marker in [("arm_lags_n", "Differences (21)", PURPLE, "o"),
                                       ("arm_now_n", "Current (7)", "#087F8C", "s")]:
            b.plot(x, [q[key] for q in packets], color=col, marker=marker, label=name,
                   lw=1.5, ms=4.2, markerfacecolor="white", markeredgewidth=1.2)
        b.set_ylim(-1, 23)
        b.set_yticks([0, 5, 10, 15, 21])
        if i == 1:
            b.legend(loc="upper right", ncol=2, framealpha=1., edgecolor="#AAA", borderpad=.55)
        c.axhspan(reference[7]["low"]/1000, reference[7]["high"]/1000, color=CYAN, alpha=.25, lw=0)
        c.plot(x, [q["finger_now_um"]/1000 for q in packets], color=PURPLE, lw=1.55,
               marker="o", ms=4.3, markerfacecolor="white", markeredgewidth=1.3)
        c.margins(y=.13)
    finish(fig, out)


def hybrid_contact(data, out):
    """Relate post-command state samples to the most recent actual finger command."""
    from uni_eval_gates import relative_rotation
    h = cohort(data, "hybrid", "S1", 8800)
    p = cohort(data, "parallel", "S1", 8800)
    x = np.arange(301)
    require(h.r["steps"] == p.r["steps"] == 300 and h.r["max_rewrite_t"] == 176
            and h.r["first_lost_bilateral_state"] == 205 and (h.press[205:] == 0).all(), "check contact timing")
    theta = relative_rotation(h.z["ee"], h.z["item"])
    rows = []
    for t in x:
        row = dict(state=int(t), seconds=t/60, left_mm=h.press[t, 0], right_mm=h.press[t, 1],
                   drift_mm=h.g["relative_ee_drift_mm"][t], relative_angle_deg=theta[t],
                   parallel_drift_mm=p.g["relative_ee_drift_mm"][t],
                   first_um=h.z["q"][t, 7]*1e6, second_um=h.z["q"][t, 8]*1e6,
                   item_height_mm=h.z["item"][t, 2]*1000, ee_height_mm=h.z["ee"][t, 2]*1000)
        if t:
            k = t-1
            row.update(command=k, sent_um=h.z["target"][k, 7]*1e6, post_mae_mrad=h.m["post_mae_mrad"][k],
                       rewrite_mrad=h.m["rewrite_mrad"][k] if k and k % 8 == 0 else None)
        rows.append(row)
    table(out / "grip_8800.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(13., 7.4))
    fig.subplots_adjust(left=.077, right=.979, top=.841, bottom=.099, hspace=.50, wspace=.226)
    fig.text(.077, .94, "Hybrid S1  /  Scene 8800", fontsize=16, weight="bold")
    fig.text(.077, .893, "Object motion relative to the hand grew while both tactile pads still showed indentation.",
             fontsize=11, color="#465B73")
    time = [120, 136, 152, 168, 184, 200, 216]
    focus = [168, 176, 184, 192, 200, 208, 216]
    axes_style(axes[0, 0], "(a)  Shift in the hand frame", "Displacement (mm)", (119, 217), time, "State index")
    axes_style(axes[0, 1], "(b)  Rotation in the hand frame", "Angle (degrees)", (119, 217), time, "State index")
    axes_style(axes[1, 0], "(c)  Tactile indentation", "Depth (mm)", (167, 217), focus, "State index")
    axes_style(axes[1, 1], "(d)  Finger joint positions", "Position (mm)", (167, 217), focus, "State index")
    for i, ax in enumerate(axes.flat):
        ax.axvline(176, color=BLUE, ls="--", lw=1.2, zorder=1)
        ax.axvline(205, color="#626F81", ls="--", lw=1.2, zorder=1)
        ax.set_ylim(*[(-4, 100), (-7, 160), (-.22, 5.1), (-.7, 17.5)][i])
    a, b, c, e = axes.flat
    a.plot(x, h.g["relative_ee_drift_mm"], color=PURPLE, lw=1.8, label="Hybrid")
    a.plot(x, p.g["relative_ee_drift_mm"], color="#087F8C", lw=1.5, label="Parallel")
    b.plot(x, theta, color=PURPLE, lw=1.8)
    c.plot(x, h.press[:, 0], color=PURPLE, lw=1.8, label="Left")
    c.plot(x, h.press[:, 1], color="#087F8C", lw=1.8, label="Right")
    e.plot(x, h.z["q"][:, 7]*1000, color=PURPLE, lw=1.8, label="First")
    e.plot(x, h.z["q"][:, 8]*1000, color="#087F8C", lw=1.8, label="Second")
    e.plot(x[1:], h.z["target"][:, 7]*1000, color="#C65100", ls="-.", lw=1.7, label="Sent at t − 1")
    for ax in (a, c, e):
        ax.legend(loc="upper left", ncol=1 if ax is e else 2, edgecolor="#AAA", facecolor="white", framealpha=1)
    label(a, (129, h.g["relative_ee_drift_mm"][129]), (134, 37), "129   15.38 mm", PURPLE)
    label(a, (179, h.g["relative_ee_drift_mm"][179]), (166, 55), "179   28.09 mm", PURPLE, "right")
    b.text(174, 129, "Peak rewrite at 176", color=BLUE, ha="right", fontsize=9.5)
    label(b, (205, theta[205]), (189, 113), "205   92.76°", INK, "right")
    label(c, (205, 0), (214.5, 3.8), "Zero at 205", INK, "right")
    label(e, (189, h.z["q"][189, 7]*1000), (183, 2.4), "189", PURPLE, "right")
    finish(fig, out / "hybrid_contact.png")


def run(original, root, out):
    data = load_cohorts(original, root)[0]
    out.mkdir(parents=True, exist_ok=False)
    with plt.rc_context(STYLE):
        parallel_turn(data, out/"parallel_turn.png")
        hybrid_contact(data, out)
        scene_8801(data, out/"scene_8801.png")
        query_geometry(data, out/"query_geometry.png")
        range_alarms(original, root, data, out/"range_alarms.png")
    save_json(out/"manifest.json", dict(script=checksum(__file__), dpi=300,
              files={p.name: checksum(p) for p in sorted(out.iterdir())}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("original", "root", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    run(**vars(p.parse_args()))
