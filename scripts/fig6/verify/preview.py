"""Image-free SVG for the public branch, based solely on signed aggregate tables."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from .common import by_key, check, cpu_only, rows

INK, MUTED, TEAL = "#152e42", "#475e72", "#006e74"
BLUE, ORANGE, RULE = "#145a91", "#a44311", "#cedbe4"


def draw(data, target):
    cpu_only()
    move = [r for r in rows(data / "within_source.csv") if r["end_t"] == "52" and r["estimate"] == "main"]
    cohorts = by_key(rows(data / "coverage.csv"), "archive_key")
    check(len(move) == len(set(r["archive_key"] for r in move)) == len(cohorts) == 13, "incomplete trajectory list")
    check(all(r["paired"] == "0" and not r["interaction_E"] for r in move),
          "this image is restricted to the unpaired archive")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="812" viewBox="0 0 1180 812" '
        'role="img" aria-labelledby="title note" font-family="Lato, DejaVu Sans, Arial, sans-serif">',
        '<title id="title">Cap Retrieval · Historical attention on 13 source trajectories</title>',
        '<desc id="note">Nine source traces lose external early mass and four gain it. '
        'There are no matched comparisons between models.</desc>',
        '<rect fill="white" width="1180" height="812"/>',
    ]

    def text(x, y, value, size=16, color=INK, bold=False, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(value)}</text>')

    def line(x1, y1, x2, y2, color=RULE, width=1):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')

    def point(x, y, mode, color):
        if mode == "V":
            out.append(f'<circle cx="{x}" cy="{y}" r="5.6" fill="{color}"/>')
        else:
            out.append(f'<rect x="{x - 5.5}" y="{y - 5.5}" width="11" height="11" fill="{color}"/>')

    out.append('<g id="header">')
    text(30, 35, "CAP RETRIEVAL     /     FIG. 6     /     ARCHIVED READOUTS", 15, TEAL, True)
    text(1150, 35, "0 / 39 matched requests", 17, ORANGE, True, "end")
    text(29, 78, "Historical attention around first contact", 33, INK, True)
    text(30, 112, "Each row follows one policy on its own recording, from t = 48 to t = 52.", 18, MUTED)
    point(877, 105, "V", BLUE)
    text(892, 111, "Vision source", 16, BLUE, True)
    point(1020, 105, "NF", ORANGE)
    text(1034, 111, "CASR source", 16, ORANGE, True)
    line(30, 134, 1150, 134, INK, 1.5)
    out.append('</g><g id="axes">')
    for x, header in ((30, "Scene"), (107, "Track"), (207, "Seed")):
        text(x, 178, header, 16, INK, True)
    text(316, 159, "Early mass E (%)", 16, INK, True, "middle")
    for x, txt in ((289, "t = 48"), (374, "t = 52")):
        text(x, 183, txt, 15, MUTED, False, "middle")
    text(636, 159, "Change in E (percentage points)", 16, INK, True, "middle")
    text(1017, 159, "Within-slot spatial TV", 16, INK, True, "middle")
    y0, step = 215, 36
    end = y0 + len(move) * step - step // 2
    scene = ""
    block = -1
    for i, record in enumerate(move):
        if record["scene"] != scene:
            scene = record["scene"]
            block += 1
        if block % 2:
            out.append(f'<rect x="30" y="{y0 + i * step - 18}" width="1120" height="{step}" fill="#f2f6f8"/>')
    for value in (-20, -10, 0, 10):
        x = 649 + value * 9
        text(x, 183, str(value).replace("-", "−"), 15, MUTED, False, "middle")
        line(x, 197, x, end, INK if value == 0 else RULE, 1.6 if value == 0 else 1)
    for value in (0, .1, .2):
        x = 888 + int(value * 748)
        text(x, 183, f"{value:.1f}", 15, MUTED, False, "middle")
        line(x, 197, x, end)
    line(30, 197, 1150, 197)
    line(30, end, 1150, end, INK, 1.3)
    out.append('</g>')
    scene = ""
    for i, r in enumerate(move):
        k, mode = r["archive_key"], r["source_mode"]
        check(mode == cohorts[k,]["source_mode"] and r["scene"] == cohorts[k,]["scene"], "mixed identity")
        e0, e1, d = [100 * float(r[name]) for name in ("E48", "E_end", "change_E")]
        spatial = float(r["temporal_tv_within_early"])
        check(abs(e1 - e0 - d) < 1e-10 and -22 <= d <= 14 and 0 <= spatial <= .25, "unexpected range")
        color = BLUE if mode == "V" else ORANGE
        y = y0 + i * step
        out.append(f'<g id="{k}">')
        if scene != r["scene"]:
            scene = r["scene"]
            text(34, y + 6, scene, 16, INK, True)
        point(101, y, mode, color)
        text(114, y + 6, k, 16, color, True)
        text(223, y + 6, r["train_seed"], 16, MUTED, False, "middle")
        for x, value in ((313, e0), (398, e1)):
            text(x, y + 6, f"{value:.2f}", 17, INK, False, "end")
        x = round(649 + 9 * d, 3)
        line(649, y, x, y, color, 3.5)
        point(x, y, mode, color)
        text(832, y + 6, f"{d:+.2f}".replace("-", "−"), 17, color, True, "end")
        line(888, y, round(888 + 748 * spatial, 3), y, TEAL, 6)
        text(1146, y + 6, f"{spatial:.3f}", 17, INK, False, "end")
        out.append('</g>')
    out.append('<g id="reading-guide">')
    text(30, 697, "9 decreases and 4 increases across 13 recordings. No same-input contrast can be estimated.", 18, INK, True)
    text(30, 727, "E sums 16 external early cells over 64 history tokens. TV compares the normalized 16-cell distributions across time.", 16, MUTED)
    text(30, 755, "Averages use 20 evaluations, 8 heads and positions 0–3. Only two of 78 keys retain all 16 positions.", 16, MUTED)
    text(30, 783, "The input window, proprioception and camera pose change. These values cannot isolate an effect of touch.", 16, MUTED)
    out.append('</g></svg>')
    target.write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.data, args.out)
