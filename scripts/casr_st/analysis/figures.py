"""Plot Figs. 4 and 5 from public tables only. No camera frames are opened.

Adapted from plot-from-data's bar_memevolve, bar_spice and line_selfdistill
styles. Keep editable vector text, two-column sizing and shared scales.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .core import OLD, check, new_output, rows, seal, verify_sums, write

NAVY, STEEL, RED = "#1B3D6E", "#A8C8E8", "#C0392B"
INK, MUTED, RULE = "#172A40", "#465D72", "#D6DFE7"
CASES = (9106, 9104)
CASECOLOR = {9106: NAVY, 9104: RED}
NAMES = {"V": "Vision", "D": "Direct", "NF": "CASR"}
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .85,
    "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 3,
    "ytick.major.pad": 3, "grid.color": RULE, "grid.linewidth": .55,
    "legend.fontsize": 8.5, "legend.frameon": False, "legend.handletextpad": .42,
    "legend.handlelength": 1.45, "legend.columnspacing": 1.2, "legend.borderpad": 0,
    "svg.fonttype": "none", "svg.hashsalt": "casr-st44-45", "pdf.fonttype": 42,
    "pdf.use14corefonts": False, "hatch.linewidth": .55,
}


def project(records, fields):
    return [{f: r[f] for f in fields.split()} for r in records]


def data(history, same, attention, tables, timing):
    """One numeric table per panel. Withhold incomplete treatment arms."""
    def example(r):
        return r["mode"] == "NF" and r["seed"] == "1" and int(r["scene"]) in CASES

    events = [r for r in rows(history / "event_selection.csv")
              if example(r) and r["status"] == "eligible" and r["event"] != "pre_read"]
    terminals = {r["scene"]: r for r in rows(tables / "per_episode.csv") if example(r)}
    for event in events:
        episode = terminals[event["scene"]]
        event.update(terminal=episode["status"], steps=episode["steps"])
    examples = [r for r in rows(attention / "attention_examples.csv") if example(r) and r["t"] == "52"]
    axes = [r for r in rows(attention / "attention_example_axes.csv")
            if example(r) and r["t"] == "52" and r["axis"] == "action"]
    check({int(r["scene"]) for r in events if r["event"] == "read" and r["t"] == "52"}
          == set(CASES) and len(examples) == 2 and len(axes) == 8, "incomplete examples")
    effects = {(r["contrast"], r["metric"]): r for r in rows(tables / "paired_effects.csv")
               if r["seed"] == "all" and r["subset"] == "all" and r["status"] == "complete"}
    contrasts = ["S_" + m for m in OLD]
    metrics = ("success", "correct_lift")
    if not all((c, m) in effects for c in contrasts for m in metrics):
        contrasts = ["NF-V", "NF-D"]
    outcomes = {r["mode"]: r for r in rows(tables / "temporal_ablation.csv")
                if r["seed"] == "all" and r["status"] == "complete"}
    windows = [""]
    if all(m + "_SHORT" in outcomes for m in ("V", "NF")):
        windows.insert(0, "_SHORT")
        if all(m + "_CUR" in outcomes for m in ("V", "NF")):
            windows.insert(0, "_CUR")
    local = [r for r in rows(timing / "efficiency.csv")
             if r["clock"] == "local_plan" and r["status"] == "verified"]
    cover = list(rows(history / "history_coverage.csv"))
    rechecked = {r["sampling"]: r for r in rows(same / "same_input_coverage.csv")}
    check([int(r["num"]) for r in cover] == [8, 22, 42, 68] and all(
        (int(r["measured"]), int(r["den"]), int(r["num"]), int(r["unknown"])) == expected
        for r, expected in ((rechecked["long"], (109, 109, 68, 0)),
                            (rechecked["short"], (109, 109, 23, 5)))), "incomplete same-input comparison")
    return {
        "fig4a_events": project(events, "mode seed scene event t position terminal steps"),
        "fig4b_grids": project(examples, "mode seed scene t agentview_s0 " +
                               " ".join(f"agentview_s0_{i}" for i in range(16))),
        "fig4c_actions": project(axes, "mode seed scene t index agentview_s0"),
        "fig4d_effects": project((effects[c, m] for c in contrasts for m in metrics),
                                 "contrast metric pairs clusters delta_pp ci95_low_pp ci95_high_pp"),
        "fig5a_turns": project(rows(history / "turn_delays.csv"),
                               "mode seed scene event t rejected_pair_start delay_s pair_in_window position"),
        "fig5b_coverage": project(cover[:3] + [rechecked["long"], rechecked["short"]],
                                  "sampling frames age_s num den pct unknown absent"),
        "fig5c_outcomes": project((outcomes[m + w] for m in ("V", "NF") for w in windows),
                                  "mode parent_mode visual_sampling success_num success_den success_pct "
                                  "correct_lift_num correct_lift_den correct_lift_pct"),
        "fig5d_latency": project(local, "mode device cohort n p50_ms p95_ms deadline_ms over_deadline"),
    }


def canvas(titles):
    fig = plt.figure(figsize=(7.16, 4.44), facecolor="white")
    axes = []
    for i, title in enumerate(titles):
        x, y = (.087 if i % 2 == 0 else .59), (.615 if i < 2 else .105)
        ax = fig.add_axes([x, y, .381, .294])
        left = .017 if i % 2 == 0 else .519
        fig.text(left, y + .341, f"({chr(97+i)})", color=NAVY, fontsize=11,
                 weight="bold", va="center")
        fig.text(left + .041, y + .341, title, fontsize=10.2, weight="bold", va="center")
        axes.append(ax)
    return fig, axes


def marker(ax, x, y, color=NAVY, shape="o", **options):
    return ax.plot(x, y, color=color, marker=shape, mec="white", mew=.72,
                   ms=5.4, lw=1.45, zorder=3, **options)[0]


def traces(ax, events):
    # Coordinates are planning requests, including the request that generated
    # the lift command. The timeout is outside the plotted planning interval.
    ax.set(xlim=(37, 257), ylim=(-.63, 1.68), xticks=(52, 100, 150, 200, 240),
           yticks=[1, 0], yticklabels=CASES, xlabel="Planning step")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.axvspan(50, 54, color=STEEL, alpha=.22, lw=0)
    labels = {"read": "Read", "withdrawal": "Withdraw", "turn": "Turn",
              "choice": "Choice", "placement": "Place"}
    for y, scene in zip((1, 0), CASES):
        color = CASECOLOR[scene]
        trace = [r for r in events if int(r["scene"]) == scene]
        item = {r["event"]: int(r["t"]) for r in trace}
        (end, terminal), = {(int(r["steps"]), r["terminal"]) for r in trace}
        check(item["read"] == 52 and item.get("lift") in (None, item["choice"]), "event clocks")
        ax.hlines(y, 52, max(item.values()), color=color, lw=1.15)
        for event, t in item.items():
            if event == "lift":
                continue
            label = labels[event]
            if event == "choice" and "lift" in item:
                label += " + lift"
            below = event in ("withdrawal", "choice")
            marker(ax, t, y, color, "o" if event == "read" else "s")
            ax.annotate(label, (t, y), (0, -7 if below else 6), textcoords="offset points",
                        ha="center", va="top" if below else "bottom", fontsize=8.2)
        if "placement" in item:
            check(terminal == "valid_success", "wrong successful case")
            ax.text(item["placement"], y - .19, "Success", va="top", ha="center", color=color, weight="bold")
        else:
            check(terminal == "valid_timeout" and end > 257, "wrong timeout case")
            ax.annotate("", (239, y), (item["choice"] + 6, y),
                        arrowprops=dict(arrowstyle="->", color=color, lw=.95, ls="--"))
            ax.text(165, y + .15, f"Timeout at step {end}", color=color, ha="center", weight="bold")


def grids(fig, ax, records):
    ax.set_axis_off()
    cmap = LinearSegmentedColormap.from_list("slot", ["#F0F5FA", STEEL, "#4F80AE", NAVY])
    norm = Normalize(0, 55)
    for left, scene in zip((.529, .734), CASES):
        item, = [r for r in records if int(r["scene"]) == scene]
        cells = np.array([float(item[f"agentview_s0_{i}"]) for i in range(16)]).reshape(4, 4) * 100
        check(abs(cells.sum() - 100) < 1e-6 and cells.max() <= norm.vmax, "conditional grid")
        panel = fig.add_axes((left, .607, .162, .261))
        panel.pcolormesh(cells, norm=norm, cmap=cmap, edgecolors="white", linewidth=.65)
        panel.invert_yaxis()
        panel.set_axis_off()
        for (i, j), v in np.ndenumerate(cells):
            panel.text(j + .5, i + .5, f"{v:.1f}", va="center", ha="center", fontsize=7.8,
                       color="white" if v >= 31 else INK)
        panel.set_title(f"{scene}   {float(item['agentview_s0'])*100:.2f}%",
                        fontsize=9.3, weight="bold", color=CASECOLOR[scene], pad=4)
    bar = fig.add_axes((.923, .611, .014, .253))
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=bar, ticks=[0, 10, 20, 30, 40, 50])
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(pad=2, labelsize=8)
    fig.text(.72, .546, "Conditional mass per cell (%)", ha="center", size=9)


def actions(ax, records):
    for scene, shape in zip(CASES, ("o", "D")):
        action = sorted((int(r["index"]), 100 * float(r["agentview_s0"]))
                        for r in records if int(r["scene"]) == scene)
        check([x for x, y in action] == list(range(4)), "action prefix")
        marker(ax, *zip(*action), CASECOLOR[scene], shape, label=str(scene))
    ax.set(xlim=(-.18, 3.18), xticks=range(4), xlabel="Executed action position",
           ylim=(50, 80), yticks=np.arange(50, 81, 10), ylabel="Slot mass (%)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=2)


def forest(ax, records, spatial):
    contrasts = list(dict.fromkeys(r["contrast"] for r in records))
    labels = [NAMES[c[2:]] for c in contrasts] if spatial else ["CASR − Vision", "CASR − Direct"]
    n = len(labels)
    ax.axvline(0, ls="--", lw=.85, color=MUTED)
    for metric, label, color, marker_id, offset in (
        ("success", "Success", NAVY, "o", .15),
        ("correct_lift", "Correct lift", RED, "D", -.15),
    ):
        part = [r for r in records if r["metric"] == metric]
        y = np.arange(n)[::-1] + offset
        lo, hi, v = (np.array([float(r[k]) for r in part])
                     for k in ("ci95_low_pp", "ci95_high_pp", "delta_pp"))
        ax.hlines(y, lo, hi, color=color, lw=1.15)
        ax.vlines(np.r_[lo, hi], np.tile(y, 2) - .06, np.tile(y, 2) + .06, colors=color, lw=.95)
        marker(ax, v, y, color, marker_id, ls="none", label=label)
    if not spatial:
        ax.set_position([.645, .105, .326, .294])
    ax.set(yticks=np.arange(n)[::-1], yticklabels=labels, ylim=(-.55, n + .1),
           xlabel="Intact − spatial mean (pp)" if spatial else "Paired difference (pp)")
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="x")
    ax.legend(loc="upper center", ncol=2, frameon=True,
              facecolor="white", framealpha=1, edgecolor="none")


def timeline(ax, records):
    times = np.array([float(r["delay_s"]) for r in records])
    check(len(times) == 77 and all(r["pair_in_window"] == "0" for r in records), "turn window")
    ax.set_position([.107, .615, .361, .294])
    ax.set(xlim=(-5.12, .11), ylim=(-.42, 3.94), yticks=(3, 2, 1, 0),
           yticklabels=["Contact", "Touch", "Long", "Short"], xticks=range(-5, 1),
           xlabel="Time from turn request (s)")
    ax.tick_params(axis="y", pad=4, length=0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, ls="--", lw=1, color=INK)
    lo, med, hi = -np.max(times), -np.median(times), -np.min(times)
    ax.hlines(3, lo, hi, color=RED, lw=1.5)
    ax.vlines([lo, hi], 2.87, 3.13, color=RED, lw=1.15)
    marker(ax, med, 3, RED, "D")
    ax.text((lo+hi)/2, 3.38, f"{-med:.2f} s median", ha="center", color=RED, weight="bold")
    ax.text(-1.79, 3, f"{len(records)} turns", va="center", ha="center")
    ax.plot([-1.55, 0], [2, 2], color=MUTED, lw=4, solid_capstyle="butt")
    for y, steps, color in [(1, np.arange(-31, 0, 2), NAVY), (0, np.arange(-16, 0), RED)]:
        ax.plot(steps / 20, [y] * len(steps), marker="|", color=color, ms=6.4, mew=.92, ls="none")
    ax.text(-1.83, 2, "32 frames", ha="right", va="center", color=MUTED)
    ax.text(-1.83, 1, "16 frames, stride 2", ha="right", va="center", color=NAVY)
    ax.text(-1.08, 0, "16 frames, stride 1", ha="right", va="center", color=RED)


def coverage(ax, records):
    suffix, short = records[:-1], records[-1]
    x = [float(r["age_s"]) for r in suffix]
    y = [float(r["pct"]) for r in suffix]
    ax.grid(axis="y")
    marker(ax, x, y, label="Long suffix")
    for i, (p, q, r) in enumerate(zip(x, y, suffix)):
        ax.annotate(r["num"], (p, q), (-6 if i in (1, 2) else 0, 6), textcoords="offset points",
                    ha="center", color=NAVY, weight="bold")
    sx, sy = float(short["age_s"]), float(short["pct"])
    marker(ax, sx, sy, RED, "D", ls="none", label="Short")
    ax.annotate(short["num"], (sx, sy), (14, -6), textcoords="offset points", color=RED,
                weight="bold", arrowprops=dict(arrowstyle="-", color=RED, lw=.7))
    ax.set(xlim=(.2, 1.72), xticks=x, ylim=(0, 78), yticks=[0, 20, 40, 60],
           xlabel="Age of oldest sampled frame (s)", ylabel="Confirmed (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=1, edgecolor="none", borderpad=.2)


def outcome_bars(ax, records):
    x = np.arange(len(records))
    for metric, offset, color, edge, hatch, label in (
        ("success", -.19, NAVY, NAVY, None, "Success"),
        ("correct_lift", .19, STEEL, NAVY, "///", "Correct lift"),
    ):
        values = [float(r[metric + "_pct"]) for r in records]
        ax.bar(x + offset, values, width=.35, color=color, edgecolor=edge,
               linewidth=.65, hatch=hatch, label=label, zorder=2)
    labels = [NAMES[r["parent_mode"]] + "\n" + r["visual_sampling"].title() for r in records]
    ax.set(ylim=(0, 123), yticks=range(0, 101, 25), xticks=x, xticklabels=labels,
           ylabel="Episodes (%)", xlim=(-.65, len(x) - .35))
    ax.tick_params(axis="x", length=0, pad=4, labelsize=8.3)
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=2)


def latency(ax, records):
    labels = [NAMES[r["mode"].split("_")[0]] + (
        " Short" if r["mode"].endswith("_SHORT") else
        " Current" if r["mode"].endswith("_CUR") else "") for r in records]
    if any(" " in v for v in labels):
        ax.set_position([.635, .105, .336, .294])
    x1 = np.array([float(r["p50_ms"]) for r in records])
    x2 = np.array([float(r["p95_ms"]) for r in records])
    check(all(float(r["deadline_ms"]) == 200 for r in records), "plan window")
    y = np.arange(len(labels))[::-1]
    ax.axvline(200, ls="--", lw=.95, color=MUTED)
    offset = .045 * len(labels)
    for left, right, row in zip(x1, x2, y):
        ax.plot([left, right], [row + offset, row - offset], color=MUTED, lw=.8)
    marker(ax, x1, y + offset, NAVY, "o", ls="none")
    marker(ax, x2, y - offset, RED, "D", ls="none")
    ax.set(yticks=y, yticklabels=labels, xlabel="Local plan latency (ms)",
           xlim=(min(110, 10 * np.floor(x1.min() / 10) - 5), max(209, x2.max() + 5)),
           ylim=(-.53, len(labels) - .08 + len(labels)*.08))
    ax.tick_params(axis="y", length=0, pad=4, labelsize=8.3)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.grid(axis="x")
    handles = [Line2D([], [], ls="none", marker=m, ms=4.5, color=c)
               for m, c in [("o", NAVY), ("D", RED)]]
    handles.append(Line2D([], [], ls="--", lw=1, color=MUTED))
    ax.legend(handles, ["P50", "P95", "200 ms"], loc="upper center", ncol=3,
              facecolor="white", frameon=True, framealpha=1, edgecolor="none")


def save(fig, out, stem, caption):
    for ext, extra in (("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                       ("svg", {"metadata": {"Date": None}}), ("png", {"dpi": 300})):
        path = out / (stem + "." + ext)
        fig.savefig(path, **extra)
        if ext == "svg":
            path.write_bytes(b"\n".join(line.rstrip(b" \t") for line in path.read_bytes().split(b"\n")))
    plt.close(fig)
    (out / (stem + "_caption.txt")).write_text(caption + "\n", encoding="utf-8")


def draw(source, out):
    """Plot solely from eight small panel CSVs, independently of native traces."""
    def panel(name):
        return list(rows(source / f"{name}.csv"))

    with mpl.rc_context(STYLE):
        effects = panel("fig4d_effects")
        spatial = effects[0]["contrast"].startswith("S_")
        fig, (a, b, c, d) = canvas([
            "Contact and choice in two CASR episodes", "External camera, early slot at step 52",
            "Early-slot mass across actions", "Spatial ablation" if spatial else "Baseline contrasts (preview)",
        ])
        traces(a, panel("fig4a_events"))
        grids(fig, b, panel("fig4b_grids"))
        actions(c, panel("fig4c_actions"))
        forest(d, effects, spatial)
        final = ("(d) Matched retraining effects subtract spatial averaging from intact performance "
                 "within each policy." if spatial else
                 "(d) Preview of existing Long baselines only. Spatial retraining results are pending.")
        save(fig, out, "fig4",
             "Fig. 4. Spatial readout in Cap Retrieval. (a) Planning steps for two CASR episodes "
             "(seed 1). Both first received readable touch at step 52. "
             "(b) Titles give the share of all history attention in the early external-camera slot. "
             "Each anonymous grid sums to 100% before rounding. (c) Slot mass at each executed position "
             "averages eight heads and 20 velocity calls. These examples cannot establish a causal role "
             "for attended locations. " + final + " Points show paired percentage-point differences "
             "across 60 episodes. Bars show 95% intervals from 10,000 scene bootstrap draws.")
        results = panel("fig5c_outcomes")
        clocks = panel("fig5d_latency")
        fig, (a, b, c, d) = canvas([
            "Rejected contact and re-exploration", "Location recovery on 109 requests",
            "Closed-loop outcomes" if len(results) > 2 else "Long baselines (preview)",
            "Exclusive H200 timing" if len(clocks) >= 5 else "Exclusive H200 timing (preview)",
        ])
        timeline(a, panel("fig5a_turns"))
        coverage(b, panel("fig5b_coverage"))
        outcome_bars(c, results)
        latency(d, clocks)
        availability = (" Only Long baselines are available in this preview." if len(results) == 2 else "")
        if len(clocks) < 5:
            availability += " Timing covers the available models only."
        if len({r["cohort"] for r in clocks}) > 1:
            availability += " Timing cohorts differ across rows."
        save(fig, out, "fig5",
             "Fig. 5. Temporal coverage and closed-loop behavior. (a) The rejected contact began "
             "3.40–4.85 s before each turn request (77 turns in 37 episodes). Its first two frames "
             "had left the touch window. (b) Labels count confirmed detections among 109 fixed CASR "
             "requests in 12 episodes and seven scenes. Long suffixes of 4, 8, 12 and 16 frames had "
             "5, 5, 11 and 0 unknowns. Continuous Short at 0.80 s had five. Full Long recovered "
             "68 of 1,257 post-read requests before choice (5.4%). Coverage describes input availability. "
             "(c) Each policy used its own trajectories (60 episodes per group). "
             "(d) Synchronized local planning excludes transport." + availability)


def build(history, same, attention, tables, timing, out):
    source = new_output(out / "plot_data")
    for name, records in data(history, same, attention, tables, timing).items():
        write(source / f"{name}.csv", records)
    seal(source)
    draw(source, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("history", "same", "attention", "tables", "timing", "plot-data"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    sources = [args.history, args.same, args.attention, args.tables, args.timing]
    if args.plot_data:
        check(not any(sources), "plot-data is self-contained")
        verify_sums(args.plot_data)
        draw(args.plot_data, new_output(args.out))
    else:
        check(all(sources), "provide history, same, attention, tables and timing")
        for root in sources:
            verify_sums(root)
        build(*sources, new_output(args.out))
    seal(args.out)


if __name__ == "__main__":
    main()
