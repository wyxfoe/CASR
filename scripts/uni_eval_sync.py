"""Synchronize the four S1 policies on state indices at the native 60 Hz clock."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from casr_movie import AMBER, AQUA, BG, GREEN, GREY, Movie, RED, TEXT, font, lines, verify
from fm_boundary_audit import save_json
from fm_vision_probe import read
from report_univtac import observation
from tacmind_rollout import checksum, require
from uni_eval_compare import cohort, load_cohorts
from univtac_data import MODES, SEEDS

SIDE = (21, 35, 51)
BORDER = (44, 62, 81)
COLORS = {"vision": (170, 185, 215), "parallel": (95, 222, 207),
          "query": (253, 191, 112), "hybrid": (211, 163, 248)}


def event_row(r):
    labels = []
    for name, k in (("Alarm", "first_alarm_t"), ("Recovery", "recovery_after_alarm_t"),
                    ("Peak", "max_rewrite_t"), ("Other pad", "first_other_pose_state")):
        if r[k] is not None:
            labels.append((name, r[k]))
    return labels


def header(scene, choice, goal, t, end, rate):
    img = Image.new("RGB", (1280, 85), BG)
    draw = ImageDraw.Draw(img)
    draw.text((18, 12), f"UniVTAC   /   Four S1 policies   /   {scene}     {choice} → {goal}",
              font=font(22, True), fill=TEXT)
    draw.text((1262, 12), f"t = {t:03d}     {t/60:.3f} s      {rate/60:g}×", fill=AQUA,
              font=font(22, True), anchor="ra")
    draw.text((18, 51), "60 Hz   /   Pose at state t   /   Plan at command t   /   Tracking after command t − 1",
              font=font(16, False), fill=GREY)
    for i, point in enumerate((8, 16, 24, 48)):
        left = 873+i*99
        exists = point <= end
        highlight = point <= t < point+5 and exists
        fill = AQUA if highlight else BORDER if t >= point else SIDE
        draw.rounded_rectangle((left, 47, left+88, 76), 5, fill=fill)
        draw.text((left+44, 61), f"t = {point}" if exists else "—", font=font(16, True),
                  fill=BG if highlight else TEXT if t >= point else GREY, anchor="mm")
    return np.asarray(img)


def sidebar(g, m, press, t, n):
    img = Image.new("RGB", (160, 270), SIDE)
    draw = ImageDraw.Draw(img)
    val = m["rewrite_mrad"][t] if t < n else np.nan
    post = m["post_mae_mrad"][t-1] if t else np.nan
    values = [("Goal error (mm)", f'{g["goal_mm"][t]:.1f}', TEXT),
              ("Height Δ (mm)", f'{g["goal_z_mm"][t]:+.1f}', TEXT),
              ("Rewrite (mrad)", f"{val:.1f}" if np.isfinite(val) else "—", RED if val > 50 else TEXT),
              ("Post MAE (mrad)", f"{post:.2f}" if np.isfinite(post) else "—", RED if post > 5 else TEXT),
              ("Pad depth (mm)", f"{press[t, 0]:.2f}  {press[t, 1]:.2f}", AQUA)]
    for j, (k, s, color) in enumerate(values):
        draw.text((12, 6+52*j), k, font=font(15, False), fill=GREY)
        draw.text((12, 24+52*j), s, font=font(20, True), fill=color)
    return np.asarray(img)


def tile(record, source, t):
    r = record.r
    n = r["steps"]
    mode = r["policy"]
    active = t <= n
    terminal = "Success" if r["success"] else "Step limit"
    current = f"State {t:03d}" if t < n else f"{terminal} at {n}"
    title = Image.new("RGB", (640, 42), BG)
    draw = ImageDraw.Draw(title)
    draw.rectangle((0, 4, 6, 37), fill=COLORS[mode])
    draw.text((16, 20), mode.title(), font=font(21, True), fill=COLORS[mode], anchor="lm")
    draw.text((624, 20), current, font=font(18, True), anchor="rm",
              fill=TEXT if t < n else GREEN if r["success"] else RED)
    if active:
        image = observation(source, t, "head")
        body = np.hstack((image, sidebar(record.g, record.m, record.press, t, n)))
    else:
        summary = Image.new("RGB", (640, 270), SIDE)
        draw = ImageDraw.Draw(summary)
        draw.text((320, 74), f"Ended at state {n}   /   {n/60:.3f} s",
                  font=font(23, True), fill=GREEN if r["success"] else RED, anchor="mm")
        draw.text((320, 132), f'Peak rewrite {r["max_rewrite_mrad"]:.1f} mrad at t = {r["max_rewrite_t"]}',
                  font=font(19, False), fill=TEXT, anchor="mm")
        label = "passed" if r["strict_all"] else "failed"
        draw.text((320, 178), f'Full trajectory {label} continuity checks',
                  font=font(17, False), fill=GREY, anchor="mm")
        body = np.asarray(summary)
    event_panel = Image.new("RGB", (640, 38), BG)
    draw = ImageDraw.Draw(event_panel)
    for i, (label, step) in enumerate(event_row(r)):
        color = AMBER if step <= t < step+6 and active else TEXT if t >= step else GREY
        draw.text((14 + 155*i, 17), f"{label} {step}", font=font(15, color == AMBER), fill=color, anchor="lm")
    draw.line((0, 37, 639, 37), fill=BORDER)
    return np.vstack((np.asarray(title), body, np.asarray(event_panel)))


def frame(trials, sources, t, scene, rate):
    first = trials[0].r
    end = max(r.r["steps"] for r in trials)
    top = header(scene, first["choice"], first["goal"], t, end, rate)
    cells = [tile(record, stream, t) for record, stream in zip(trials, sources)]
    foot = lines(1280, 35, [("Peak = largest replan rewrite     /     Recovery = first 8 stable steps     /     Other pad = pose gate     /     Depth = left and right indentation", GREY)], 15)
    return np.vstack([top, np.hstack(cells[:2]), np.hstack(cells[2:]), foot])


def render_scene(trials, scene, dest):
    require([r.r["policy"] for r in trials] == list(MODES) and all(r.r["schema"] == "S1" for r in trials)
            and len({(r.r["choice"], r.r["goal"], r.r["scene"]) for r in trials}) == 1
            and trials[0].r["scene"] == scene, "incompatible S1 cohorts")
    end = max(r.r["steps"] for r in trials)
    rates = [60, 15] if scene == 8801 else [60]
    paths = {rate: dest / f's1_{scene}{"_quarter" if rate == 15 else ""}.mp4' for rate in rates}
    inputs = {}
    with ExitStack() as stack:
        sources = []
        for r in trials:
            src = r.folder / "rgb.zip"
            require(checksum(src) == read(r.folder/"result.json")["files"]["rgb.zip"], "changed camera frames")
            sources.append(stack.enter_context(ZipFile(src)))
            inputs[r.r["policy"]] = dict(group=r.r["group"], source=str(src), result=r.r["result_sha256"],
                                         steps=r.r["steps"], success=r.r["success"], events=r.events())
        movies = {rate: stack.enter_context(Movie(p, fps=rate, threads=2)) for rate, p in paths.items()}
        for t in range(end+1):
            native = frame(trials, sources, t, scene, 60)
            movies[60].frame(native)
            if 15 in rates:
                first = trials[0].r
                native[:85] = header(scene, first["choice"], first["goal"], t, end, 15)
                movies[15].frame(native)
    receipts = {}
    for rate, p in paths.items():
        receipts[p.name] = verify(p, end+1, rate, 128)
        print("VIDEO", p.name, receipts[p.name]["decoded"], rate, flush=True)
    save_json(dest/f"s1_{scene}.json", dict(scene=scene, sources=inputs, videos=receipts))
    return receipts


def run(original, root, out):
    data = load_cohorts(original, root)[0]
    out.mkdir(parents=True, exist_ok=False)
    videos = {}
    for s in (8801, 8800, 8802, 8803, 8804):
        trials = [cohort(data, m, "S1", s) for m in MODES]
        videos.update(render_scene(trials, s, out))
    require(set(SEEDS) == {int(k[3:7]) for k in videos}, "missing scene")
    save_json(out/"manifest.json", dict(script=checksum(__file__), videos=videos))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "root", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    run(**vars(p.parse_args()))
