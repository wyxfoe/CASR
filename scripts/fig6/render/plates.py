"""Camera, history, paired-change and supplemental pages in physical point units."""
from __future__ import annotations

from itertools import groupby
import math
from statistics import fmean

import numpy as np

if __package__:
    from . import graphics as g, layers as l, protocol as p, tables
else:
    import graphics as g
    import layers as l
    import protocol as p
    import tables

CENTERS = (109, 216, 323)
GUIDE = 445
W = g.W
RULE_X = 382


def signed(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", "−") if value else f"{value:.{digits}f}"


def heading(page, letter, title, note, color=g.MUTED):
    page.text(4, 12, f"({letter})", 10.4, g.ACCENT, True)
    page.text(22, 12, title, 10.4, g.INK, True)
    page.text(W - 5, 12, note, 8.2, color, True, "end",
              W - 42 - g.length(title, 10.4 * page.scale, True))
    page.line(4, 17, W - 4, 17, g.RULE, .6)


def source_marker(page, mode, x, y, color, radius=2.8):
    if mode == "V":
        page.circle(x, y, radius, color, g.PAPER, .5)
    else:
        page.rect(x - radius, y - radius, 2 * radius, 2 * radius, color, g.PAPER, .5, tag="marks")


def source_header(tr):
    return (f"{tr['archive_key']}   ·   Scene {tr['scene']}   ·   Seed {tr['train_seed']}"
            f"   ·   {p.LABELS[tr['source_mode']]} source")


def observations(tr, photos, roi, cfg):
    k = tr["archive_key"]
    early = cfg["early_reference"]
    page = g.Page(k + "-a", W, 153, cfg["font_scale"], "Shared observations")
    with page.group("a", "heading"):
        heading(page, "a", "Shared observations", source_header(tr))
        page.line(RULE_X, 21, RULE_X, 147, g.RULE)
        page.text(4, 31, "First touch", 7.7, g.MUTED, True)
        page.text(4, 41, f"{int(tr['first_touch_tick']) / 100:.2f} s", 8.3, g.INK, True)
        rgb_input = any(photos[v, t] and photos[v, t].quality == "model" for t in p.TIMES for v in p.CAMERAS)
        pad_input = any(photos[v, t] and photos[v, t].quality == "model" for t in p.TIMES for v in ("left", "right"))
        page.text(4, 68, "Current", 8.1, bold=True)
        page.text(4, 78, "model input" if rgb_input else "cameras", 8, g.MUTED, max_w=50)
        page.text(4, 121, "Fingertip", 8.1, bold=True)
        page.text(4, 131, "model input" if pad_input else "sensors", 8, g.MUTED, max_w=50)
    for t, x in zip(p.TIMES, CENTERS, strict=True):
        with page.group("a", f"t{t:03}"):
            page.text(x, 29, p.TIME_LABELS[t], 8.8, g.INK, True, "middle", 102)
            page.text(x, 40, f"t = {t}   ·   {t / 20:.2f} s", 8, g.ACCENT, True, "middle")
            for view, label, offset in (("agent", "External", -25), ("wrist", "Wrist", 25),
                                        ("left", "Left", -25), ("right", "Right", 25)):
                cam = view in p.CAMERAS
                y, h = (45, 48) if cam else (107, 28)
                raw = photos[view, t]
                with page.group(view):
                    l.background(page, raw, x + offset - 24, y, 48, h)
                    if (cfg["annotations"] and view == "agent" and raw
                            and "distractor" in l.annotations(roi, view, t)):
                        l.mark_caps(page, raw, roi, t, x + offset - 24, y, 48, arrows=False)
                    page.text(x + offset, y + h + 8.6, label, 7.2, g.MUTED, align="middle")
    with page.group("a", "reference", f"t{early:03}"):
        raw = photos["agent", early]
        page.text(GUIDE, 29, "Historical reference", 8.8, bold=True, align="middle", max_w=108)
        page.text(GUIDE, 40, f"Frame {early}   ·   {early / 20:.2f} s", 8, g.ACCENT, True, "middle")
        l.background(page, raw, GUIDE - 45, 45, 90, 90)
        quality = "Original" if raw and raw.quality == "native" else "Model input" if raw else "Missing"
        page.text(GUIDE, 144, f"{quality}   ·   External", 7.3, g.MUTED, align="middle")
    return page


def absent(page, x, top, height, note):
    if height > 40:
        page.rect(x - 43, top, 86, 86, g.PALE)
        page.text(x, top + 41, "N/A", 10, g.MUTED, True, "middle")
        page.text(x, top + 54, note, 7.4, g.MUTED, align="middle", max_w=82)
    else:
        page.rect(x - 49, top + 1, 98, height - 5, g.PALE)
        page.text(x, top + height / 2 + 1, "N/A", 8, g.MUTED, True, "middle")


def guide(page, cfg, limits, photos, roi, y):
    early = cfg["early_reference"]
    detail = photos["detail", early]
    if cfg["annotations"] and detail:
        with page.group("b", "detail", f"t{early:03}"):
            page.text(GUIDE, y + 7, f"Frame {early}   ·   Detail", 8.2, bold=True, align="middle")
            l.background(page, detail, GUIDE - 32, y + 13, 64, 64)
            l.mark_caps(page, detail, roi, early, GUIDE - 32, y + 13, 64)
            for i, (kind, label) in enumerate((("target", "Target cap"), ("distractor", "First touch"))):
                if kind in l.annotations(roi, "agent", early):
                    l.marker(page, kind, GUIDE - 31, y + 86 + i * 11, 3.2)
                    page.text(GUIDE - 23, y + 89 + i * 11, label, 7.6, g.INK)
            note = {"same_cell": "Both in one grid cell", "distinct_stable_cells": "Distinct cells",
                    "unstable_or_incomplete_window": "Cell assignment varies"}.get(roi.get("reason"))
            if note and early == 27:
                page.text(GUIDE, y + 113, note, 7.4, g.MUTED, True, "middle", 107)
        y += 129
    else:
        y += 15
    with page.group("b", "scales"):
        l.colorbar(page, False, cfg, limits, GUIDE - 48, y, 96)
        if limits["difference"] is not None:
            l.colorbar(page, True, cfg, limits, GUIDE - 48, y + 37, 96)


def history(tr, photos, roi, records, cfg, limits):
    k = tr["archive_key"]
    views = {t: p.estimate_maps(records[k, t]) for t in p.TIMES}
    full = {mode: any(mode in maps for maps in views.values()) for mode in p.ROWS}
    heights = {mode: 102 if full[mode] else 24 for mode in p.ROWS}
    height = max(194, 42 + sum(heights.values()))
    page = g.Page(k + "-b", W, height, cfg["font_scale"], "Historical visual attention")
    early = cfg["early_reference"]
    with page.group("b", "heading"):
        heading(page, "b", "Historical visual attention",
                f"External camera   ·   Early slot E   ·   Frame {early}")
        page.text(4, 30, "Early frames", 7.7, g.MUTED, True, max_w=50)
        for t, x in zip(p.TIMES, CENTERS, strict=True):
            page.text(x, 30, f"t = {t}    /    {t - 31}–{t - 17}", 8, g.MUTED, True, "middle", 96)
        page.line(RULE_X, 21, RULE_X, height - 7)
    y = 36
    for mode in p.ROWS:
        signed_map = mode == "diff"
        h = heights[mode]
        mid = y + (43 if full[mode] else 10)
        with page.group("b", mode):
            if signed_map:
                page.text(4, mid - 2, "CASR −", 8.5, g.INK, True, max_w=47)
                page.text(4, mid + 7, "Vision", 8.5, g.INK, True, max_w=47)
            else:
                page.text(4, mid + 2.8, p.LABELS[mode], 9.1, cfg["source_colors"][mode], True, max_w=49)
            for t, x in zip(p.TIMES, CENTERS, strict=True):
                with page.group(f"t{t:03}", "agent", "early"):
                    if mode not in views[t]:
                        note = "No pair" if signed_map else "No attention trace"
                        absent(page, x, y, h, note)
                        continue
                    grid = views[t][mode]["hist"][0, 0]
                    raw = photos["agent", early]
                    l.heat(page, raw, grid, signed_map, cfg, limits, x - 43, y, 86)
                    total = grid.sum() * 100
                    if signed_map:
                        label = f"ΔE  {signed(total)} pp"
                    else:
                        n = records[k, t]["blocks"][mode]["n_positions"]
                        label = f"E  {total:.2f}%    ·    {n}/16"
                    page.text(x, y + 96, label, 8.4, g.INK, True, "middle", 103)
        y += h
    with page.group("b", "legend"):
        guide(page, cfg, limits, photos, roi, 24)
    return page


def axis_bound(max_abs):
    for power in range(-3, 4):
        for step in (1, 2, 3, 4, 5, 6, 8):
            value = step * 10 ** power
            if value >= max_abs:
                return value
    raise ValueError("Unexpected percentage-point range")


def paired_changes(deltas, cfg):
    """If no complete pairs exist, separate the denominator from the descriptive native-only plot."""
    data = [r for r in deltas if r["end_t"] == 52]
    summary = tables.summarize(data, "NF_minus_V_E", paired=True)
    paired = bool(summary["n_tracks"])
    title = "Paired changes across trajectories" if paired else "Source-policy changes across trajectories"
    page = g.Page("cohort-c", W, 125, cfg["font_scale"], title)
    total = summary["tracks_planned"]
    with page.group("c", "heading"):
        note = (f"Paired   {summary['n_tracks']}/{total} tracks   ·   "
                f"{summary['n_scenes']}/{summary['scenes_planned']} scenes")
        heading(page, "c", title, note, g.ACCENT if paired else "#914516")
    variable = "NF_minus_V_E" if paired else "source_E"
    valid = [r for r in data if r[variable] is not None]
    with page.group("c", "caption"):
        label = ("CASR − Vision in ΔE,  t = 52 minus 48" if paired else
                 f"ΔE from t = 48 to 52   ·   {len(valid)} unpaired tracks")
        page.text(4, 29, label, 8.5, bold=True, max_w=269)
        for i, mode in enumerate(p.MODES):
            x = 300 + i * 94
            source_marker(page, mode, x, 26.4, cfg["source_colors"][mode])
            page.text(x + 6, 29, p.LABELS[mode] + " source", 7.7, g.MUTED, True)
    if not valid:
        page.text(W / 2, 64, "No verified changes are available.", 10, g.MUTED, align="middle")
        return page
    left, right, top, bottom = 43, (431 if paired else W - 5), 38, 91
    step = (right - left) / len(data)
    xs = [left + step * (i + .5) for i in range(len(data))]
    extent = [100 * r[variable] for r in valid]
    low = -axis_bound(max(max(extent) * .2, -min(extent)) * 1.55)
    high = axis_bound(max(-min(extent) * .2, max(extent)) * 1.95)
    y = lambda v: bottom - (v - low) / (high - low) * (bottom - top)
    with page.group("c", "axis"):
        for tick in (low, 0, high):
            page.line(left, y(tick), W - 5, y(tick), g.INK if tick == 0 else g.RULE, .7 if tick == 0 else .32)
            page.text(left - 5, y(tick) + 2.5, f"{tick:g}".replace("-", "−"), 7.4, g.MUTED, align="end")
        page.text(3, y(0) + 2.5, "pp", 7.6, g.MUTED, True)
        page.text(4, 103, "Track", 7.4, g.MUTED, True)
        page.text(4, 116, "Scene", 7.4, g.MUTED, True)
        start = 0
        for scene, entries in groupby(data, key=lambda r: r["scene"]):
            stop = start + len(list(entries))
            a, b = left + start * step, left + stop * step
            page.line(a + 2, 107, b - 2, 107, g.RULE)
            page.text((a + b) / 2, 116, str(scene), 7.4, g.MUTED, True, "middle")
            if start:
                page.line(a, top, a, bottom, g.RULE, .34)
            start = stop
    for x, row in zip(xs, data, strict=True):
        mode = row["source_mode"]
        ink = cfg["source_colors"][mode]
        with page.group("c", row["archive_key"], mode):
            page.text(x, 103, row["archive_key"], 7.35, g.INK, True, "middle", step - 1)
            if row[variable] is None:
                page.text(x, y(0) - 4, "N/A", 7.4, g.MUTED, align="middle")
                continue
            v = 100 * row[variable]
            page.line(x, y(0), x, y(v), ink, 1.05, tag="marks")
            source_marker(page, mode, x, y(v), ink)
            where = y(v) - 5.3 if v >= 0 else y(v) + 9.6
            page.text(x, where, signed(v, 1), 7.4, ink, True, "middle", step - 1)
    if paired:
        with page.group("c", "scene_equal"):
            x, v = (right + W - 5) / 2, 100 * summary["value"]
            page.line(right, top, right, bottom, g.RULE, .8)
            yy = y(v)
            page.pathline([(x, yy - 4), (x + 4, yy), (x, yy + 4), (x - 4, yy), (x, yy - 4)],
                          g.ACCENT, .8, g.ACCENT)
            page.text(x, yy + (-6 if v >= 0 else 11), signed(v), 8.2, g.ACCENT, True, "middle")
            page.text(x, 103, "Equal scene", 7.6, g.INK, True, "middle")
            page.text(x, 116, "mean", 7.5, g.MUTED, True, "middle")
    return page


def track(tr, photos, roi, records, chart, cfg, limits):
    k = tr["archive_key"]
    pieces = {"a": observations(tr, photos, roi, cfg),
              "b": history(tr, photos, roi, records, cfg, limits), "c": chart}
    height = sum(section.height for section in pieces.values()) + 16
    page = g.Page(k, W, height, cfg["font_scale"], source_header(tr))
    top = 1
    for letter in cfg["panel_order"]:
        page.place(pieces[letter], 0, top)
        top += pieces[letter].height
    any_model = any(photo and photo.quality == "model" for photo in photos.values())
    missing = any(photo is None for (view, _), photo in photos.items() if view != "detail")
    notes = ["Maps average positions 0–3. Fractions show stored positions."]
    if any_model:
        notes.append("Model inputs shown.")
    if missing:
        notes.append("N/A = missing.")
    if limits["difference"] is None:
        notes.append("No paired difference.")
    with page.group("notes"):
        page.line(4, top, W - 4, top)
        page.text(4, top + 10, "  ".join(notes), 7.45, g.MUTED, max_w=W - 9)
    return page, pieces


def grid_plate(tr, photos, obs, t, mode, cfg, limits):
    k = tr["archive_key"]
    maps = p.estimate_maps(obs)[mode]
    title = f"{k}   ·   t = {t}   ·   {p.LABELS[mode]}"
    page = g.Page(f"{k}-t{t:03}-{mode}", W, 343, cfg["font_scale"], title)
    page.text(5, 13, title, 11, bold=True)
    count = obs["blocks"].get(mode, {}).get("n_positions", 16)
    status = "Matched" if obs["status"] == "paired" else "Unpaired"
    page.text(W - 5, 13, f"{status}   ·   {count}/16 stored   ·   Mean over positions 0–3",
              8, g.ACCENT, True, "end", 260)
    page.line(5, 19, W - 5, 19)
    for view, y in zip(p.CAMERAS, (49, 176), strict=True):
        label = "External" if view == "agent" else "Wrist"
        page.text(5, y + 58, label, 8.3, bold=True, max_w=44)
        for x, slot in zip((115, 264, 413), p.SLOTS, strict=True):
            frame = l.get_ref(cfg, t, slot)
            name, ix = p.map_key(view, slot)
            if view == "agent":
                frames = {"early": f"{t-31}–{t-17}", "late": f"{t-15}–{t-1}"}
                title = "Current" if slot == "current" else f"{slot.title()} history   ·   {frames[slot]}"
                page.text(x, 31, title, 8.8, bold=True, align="middle", max_w=141)
                page.text(x, 42, f"Frame {frame}   ·   {frame/20:.2f} s", 7.8, g.MUTED, align="middle")
            with page.group(view, slot, f"t{frame:03}"):
                mat = maps[name][ix]
                raw = photos[view, frame]
                l.heat(page, raw, mat, mode == "diff", cfg, limits, x - 55, y, 110)
                quality = ("Original" if raw and raw.quality == "native" else "Model input" if raw else "No image")
                mass = signed(100 * mat.sum()) + " pp" if mode == "diff" else f"{100 * mat.sum():.2f}%"
                page.text(x, y + 121, f"{mass}    ·    {quality}", 8.3, bold=True, align="middle", max_w=140)
    page.line(5, 302, W - 5, 302)
    l.colorbar(page, mode == "diff", cfg, limits, 6, 314, 128)
    page.text(155, 319, "All four history maps share a 64-token denominator.", 8.3, bold=True)
    page.text(155, 332, "The two current maps use their own 32-token denominator.", 8.1, g.MUTED)
    return page


def gate_plate(tr, gates, cfg):
    k = tr["archive_key"]
    rows = [r for r in gates if r["archive_key"] == k and r["mode"] == "NF"]
    if not rows:
        return None
    page = g.Page(k + "-gates", W, 220, cfg["font_scale"], f"{k} · CASR gates")
    page.text(5, 14, "CASR gates over flow time", 11, bold=True)
    page.text(W - 5, 14, source_header(tr), 8, g.MUTED, True, "end", 270)
    page.line(5, 20, W - 5, 20)
    colors = ("#20547e", "#b44a12", "#047a68")
    for col, (name, label) in enumerate((("g_q", "Query gate  g_q"), ("g_h", "History gate  g_h"))):
        x = 32 + col * 249
        page.text(x, 35, label, 9, bold=True)
        vals = [r[name] for r in gates if r["mode"] == "NF"]
        low, high = max(0, (math.floor(min(vals) * 20) - 1) / 20), min(1, (math.ceil(max(vals) * 20) + 1) / 20)
        y = lambda v: 131 - (v - low) / (high - low) * 83
        xx = lambda tau: x + 203 * tau / .95
        with page.group(name, "axes"):
            for v in (low, (low + high) / 2, high):
                page.line(x, y(v), x + 203, y(v), g.RULE, .45)
                page.text(x - 4, y(v) + 2.4, f"{v:.3f}".rstrip("0").rstrip("."),
                          7.2, g.MUTED, align="end", max_w=24)
            for v in (0, .25, .5, .75, .95):
                page.text(xx(v), 143, f"{v:g}", 7.4, g.MUTED, align="middle")
            page.text(x + 101, 155, "Flow time τ", 8, g.MUTED, True, "middle")
        for t, ink in zip(p.TIMES, colors, strict=True):
            points = [r for r in rows if r["request_t"] == t]
            if not points:
                continue
            logged = points[0]["clock"] == "logged"
            axis = "tau_logged" if logged else "tau_from_integrator"
            coords = [(xx(r[axis]), y(r[name])) for r in points]
            with page.group(name, f"t{t:03}"):
                if logged:
                    page.pathline(coords, ink, 1.1)
                else:
                    for (u, v), (a, b) in zip(coords, coords[1:]):
                        page.line(u, v, u + .67 * (a - u), v + .67 * (b - v), ink, 1, tag="marks")
                for u, v in coords:
                    if t == 48:
                        page.circle(u, v, 1.45, g.PAPER, ink, .8)
                    elif t == 52:
                        page.rect(u - 1.45, v - 1.45, 2.9, 2.9, ink, tag="marks")
                    else:
                        page.pathline([(u, v - 2.2), (u + 1.7, v + 1.3), (u - 1.7, v + 1.3), (u, v - 2.2)],
                                      ink, .65, g.PAPER)
    for i, (t, ink) in enumerate(zip(p.TIMES, colors, strict=True)):
        points = [r for r in rows if r["request_t"] == t]
        x = 8 + i * 165
        if points:
            method = "logged τ" if points[0]["clock"] == "logged" else "derived τ"
            if i == 0:
                page.circle(x + 2, 168, 2.1, g.PAPER, ink, .9)
            elif i == 1:
                page.rect(x, 166, 4, 4, ink, tag="marks")
            else:
                page.pathline([(x + 2, 165), (x + 4.5, 170), (x - .5, 170), (x + 2, 165)], ink, .9, g.PAPER)
            page.text(x + 9, 171, f"t = {t}   ·   {method}", 8.5, ink, True)
            page.text(x, 182, f"Mean   {fmean(r['g_q'] for r in points):.4f}   /   "
                      f"{fmean(r['g_h'] for r in points):.4f}", 8, g.MUTED)
        else:
            page.text(x, 171, f"t = {t}   ·   N/A", 8.5, g.MUTED, True)
    page.line(5, 189, W - 5, 189)
    page.text(6, 201, "Points average positions 0–3. Means show query / history. Y-axis ranges are shared across tracks.",
              7.7, g.MUTED, max_w=W - 12)
    page.text(6, 212, "Dashed lines use recorded gates on the fixed midpoint schedule where τ was not logged.",
              7.7, g.MUTED, max_w=W - 12)
    return page
