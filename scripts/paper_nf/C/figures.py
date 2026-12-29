"""Editable natural request timelines from the released event tables. No observed images are embedded."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .frozen import check, checksums, digest, group_by, rows, seal, write

INK, SUB, RULE = "#142D43", "#425F70", "#CFDDE3"
TEAL, BLUE, GOLD, RUST = "#007E70", "#286AAA", "#F5AE39", "#A33F21"
FILL = {"current": TEAL, "history_only": GOLD, "neither": "#778B99", "unknown": "#E2E9EE"}
CAP = {"cap_crosshatch": "Cross", "cap_horizontal": "Target", "cap_smooth": "Smooth", "none": "None", "": "—"}
WIDTH = 1140


class Sheet:
    def __init__(self, height):
        self.fig = Figure(figsize=(WIDTH / 72, height / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.axis("off")

    def text(self, x, y, text, size=16, color=INK, bold=False, align="left"):
        self.ax.text(x, y, text, va="center", ha=align, color=color, fontsize=size,
                     weight="bold" if bold else "normal")

    def rect(self, x, y, width, height, fill, edge="none", lw=1):
        self.ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge, lw=lw))

    def line(self, x, y, end, color=RULE):
        self.ax.plot([x, end], [y, y], lw=1, color=color, zorder=0)

    def save(self, folder, name):
        for ext, meta in (("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})):
            self.fig.savefig(folder / f"{name}.{ext}", dpi=180, facecolor="white", metadata=meta)


def point(t):
    return 235 + (t - 28) * 4.28


def stage(item, name):
    return CAP[item[name]] + (f"  {item['turn_request' if name == 'turn_to' else 'choice_request']}"
                              if item[name] not in ("", "none") else "")


def timeline(table, req, out):
    p = Sheet(663)
    p.text(26, 32, "Target position at contact and at the turn", 26, bold=True)
    p.text(1114, 32, "RECOG 07    /    T2    ·    TRAINING SEED 1", 15, SUB, True, "right")
    p.line(26, 57, 1114)
    p.text(26, 84, "A    First contact with the crosshatched cap", 19, bold=True)
    p.text(1114, 84, "Request steps   ·   one tile every 4 steps at 20 Hz", 16, SUB, align="right")
    for x, state, label in [(26, "current", "Current view"), (189, "history_only", "History only"),
                            (352, "neither", "Neither"), (470, "unknown", "Uncertain")]:
        p.rect(x, 108, 15, 15, FILL[state])
        p.text(x+23, 116, label, 15)
    p.text(477.5, 116, "?", 12, bold=True, align="center")
    p.rect(603, 108, 15, 15, "none", INK, 2)
    p.text(627, 116, "Withdrawal at 72 (NF, Full) or 76 (V)", 15)
    p.text(1114, 116, "Blank after first choice", 15, SUB, align="right")
    for x, label in [(26, "Scene"), (95, "Policy"), (162, "Touch"), (798, "Turn"), (920, "Choice"), (1046, "Result")]:
        p.text(x, 154, label, 15, SUB, True)
    for t in (28, 40, 52, 64, 76, 84, 100, 120, 136, 152):
        p.text(point(t), 154, str(t), 14.5, SUB, t in (52, 120, 152), "center")
    p.line(26, 169, 1114)
    selected = [r for r in table if r["case"] in ("anchor", "first_read_failure")]
    check(all(r["first_probe"] == "cap_crosshatch" for r in selected), "unexpected first probe")
    for i, r in enumerate(selected):
        y = 190 + 34 * i + (11 if i == 5 else 0)
        if i == 5:
            p.line(26, y-23, 1114)
        p.text(26, y, r["scene"] if i in (0, 5) else "", bold=True)
        p.text(95, y, r["mode"], bold=r["mode"] == "NF")
        p.text(162, y, f"{int(r['first_touch_tick']) / 100:.2f} s", 15)
        for q in req[r["key"]]:
            t, state = int(q["t"]), q["position"]
            if not 28 <= t <= 152 or q["phase"] == "after":
                continue
            x = point(t)
            p.rect(x - 7.4, y - 9, 14.8, 18, FILL[state])
            if state == "unknown":
                p.text(x, y, "?", 13, bold=True, align="center")
            if str(t) == r["first_rejection_request"]:
                p.rect(x - 7.4, y - 10, 14.8, 20, "none", INK, 2)
        p.text(798, y, stage(r, "turn_to"), 15)
        p.text(920, y, stage(r, "choice"), 15)
        won = r["success"] == "1"
        p.text(1046, y, "Success" if won else "Timeout", 14.5, TEAL if won else RUST, True)
    p.line(26, 394, 1114)
    p.text(26, 422, "B    Which observations were still in the NF input?", 19, bold=True)
    p.text(1114, 422, "Scene 9106    /    Target = horizontal cap", 16, SUB, align="right")
    anchor = next(r for r in selected if r["mode"] == "NF")
    calls = [r for r in req[anchor["key"]] if 28 <= int(r["t"]) <= 152]
    by_step = {int(r["t"]): r for r in calls}
    source, pad = int(by_step[52]["latest_visible"]), int(anchor["first_pad"])
    check((source, pad, anchor["turn_request"], anchor["choice_request"]) == (31, 49, "120", "152")
          and by_step[52]["first_pair_in_window"] == "1" and by_step[120]["first_pair_in_window"] == "0"
          and by_step[120]["prior_status"] == "expired", "unexpected anchor")
    for x, title in [(26, "Input"), (798, "Request steps")]:
        p.text(x, 459, title, 15, SUB, True)
    for t in (28, 36, 52, 60, 72, 84, 100, 120, 136, 152):
        p.text(point(t), 459, str(t), 14, SUB, t in (52, 120, 152), "center")
    tracks = [
        ("Past image 31", "32–60   ·   last visible source at 52", "#825EA2",
         lambda r: str(source) in r["history_source_indices"].split("|")),
        ("First pad pair 49–50", "52–80   ·   both frames retained", BLUE, lambda r: r["first_pair_in_window"] == "1"),
        ("Target visible now", "28, then 84–152", TEAL, lambda r: r["position"] == "current"),
    ]
    spans = [list(range(32, 61, 4)), list(range(52, 81, 4)), [28, *range(84, 153, 4)]]
    for i, (label, note, color, test) in enumerate(tracks):
        check([int(r["t"]) for r in calls if test(r)] == spans[i], f"unexpected input span {label}")
        y = 490 + 32*i
        p.text(26, y, label)
        for q in calls:
            p.rect(point(int(q["t"])) - 7.4, y-8, 14.8, 16, color if test(q) else "#EDF2F5")
        p.text(798, y, note, 15)
    p.line(26, 578, 1114)
    p.text(26, 602, "At request 52, the input includes image 31 and the first touch pair. Both have left the window by the turn at 120.", 16, bold=True)
    p.text(26, 631, "V receives no touch. NF and V both completed 9106. Visibility alone cannot establish use of the earlier image.", 16, SUB)
    p.save(out, "natural_contact_timeline")


def pairs(table, out):
    p = Sheet(504)
    p.text(26, 33, "Opposite outcomes from matched physical resets", 25, bold=True)
    p.text(1114, 33, "RECOG 07    /    T2", 15, SUB, True, "right")
    p.text(26, 69, "First strict pair in each direction for NF versus D and V, ordered by scene and training seed.", 16, SUB)
    p.line(26, 92, 1114)
    columns = [(26, "Scene"), (100, "Seed"), (166, "Policy"), (249, "First touch"), (415, "At pad read¹"),
               (600, "First turn"), (745, "First choice"), (900, "Target lift"), (1020, "Result")]
    for x, title in columns:
        p.text(x, 119, title, 15, SUB, True)
    cases = {r["key"]: r for r in table if r["case"].startswith("NF_")}
    order = sorted(cases.values(), key=lambda r: (r["scene"], r["seed"], ("NF", "D", "V").index(r["mode"])))
    for i, r in enumerate(order):
        y = 156 + 36*i + (9 if i >= 2 else 0) + (9 if i >= 5 else 0)
        start = r["mode"] == "NF"
        if start:
            p.line(26, y-21, 1114)
        won = r["success"] == "1"
        name = CAP[r["first_probe"]]
        state = {"current": "Visible", "unannotated": "No annotation", "unknown": "Uncertain",
                 "history_only": "History only", "neither": "Neither", "no_past": "No past"}[r["sensor_clock_position"]]
        labels = (r["scene"] if start else "", r["seed"] if start else "", r["mode"],
                  f"{name}  {int(r['first_touch_tick']) / 100:.2f} s", f"{state}  {r['first_read_request']}",
                  stage(r, "turn_to"), stage(r, "choice"), r["target_lift"] or "—", "Success" if won else "Timeout")
        for j, ((x, _), label) in enumerate(zip(columns, labels)):
            color = (TEAL if won else RUST) if j == 8 else INK
            p.text(x, y, label, 15.5, color, (start and j < 3) or j == 8)
    p.line(26, 415, 1114)
    p.text(26, 440, "¹ Target visibility at the first readable sensor request. V receives no touch. Turn and choice use issuing steps.", 15.5, SUB)
    p.text(26, 466, "Lift uses the measured state. The two contrasts share the NF loss at 9100 seed 2. Initial RGB differs within pairs.", 15.5, SUB)
    p.save(out, "paired_outcomes")


def render(tables, out):
    check(checksums(tables / "READY") == {"SHA256SUMS": digest(tables / "SHA256SUMS")}, "unsealed tables")
    sums = checksums(tables / "SHA256SUMS")
    names = ("case_selection.csv", "history_requests.csv.gz")
    for name in names:
        check(digest(tables / name) == sums[name], f"changed {name}")
    selected = list(rows(tables / names[0]))
    keys = {r["key"] for r in selected}
    records = group_by((r for r in rows(tables / names[1]) if r["key"] in keys), lambda r: r["key"])
    out.mkdir(parents=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "recog07-natural-contact"}):
        timeline(selected, records, out)
        pairs(selected, out)
    write(out / "figure_index.csv",
          (dict(figure=name, case_filter=selected_cases, source=source, sha256=sums[source],
                script="scripts/paper_nf/C/figures.py", editable=name + ".svg", vector=name + ".pdf",
                preview=name + ".png")
           for name, selected_cases, inputs in (("natural_contact_timeline", "anchor|first_read_failure", names),
                                                ("paired_outcomes", "NF_D_*|NF_V_*", names[:1]))
           for source in inputs))
    seal(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
