"""Scene 8801 at 60 Hz from the original head-camera archives. No simulated frames."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from casr_movie import AMBER, AQUA, BG, GREEN, GREY, RED, TEXT, Movie, font, require, sha, verify, write
from report_univtac import observation
from uni_state_compare import HISTORICAL, LABELS, read, read_csv

W, H = 640, 540
TITLES = {"control02": "S0   /   Prior run", "fm_native01": "S0   /   Lossless reference",
          "fm_single01": "S1   /   Finger rule", "b_s2": "S2   /   Arm history",
          "b_s3": "S3   /   Current state"}
COLORS = {"control02": GREY, "fm_native01": (185, 202, 246), "fm_single01": AMBER,
          "b_s2": AQUA, "b_s3": (195, 161, 252)}


def text(draw, x, y, value, color=TEXT, size=20, bold=False, anchor="lm"):
    draw.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)


def fmt(x):
    return "–" if x is None else f"{x:.2f}"


def stamp(t):
    return "–" if t is None else str(t)


def episode_tile(record, pos, steps, source, t):
    group = record["group"]
    n, color = record["steps"], COLORS[group]
    tile = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(tile)
    text(draw, 16, 25, TITLES[group], color, 22, True)
    result = "Success" if record["success"] else "Time limit" if record["reason"] == "step_limit" else "Early stop"
    if t < n:
        text(draw, W-16, 25, f"{t} / {n}", GREY, 19, anchor="rm")
    else:
        text(draw, W-16, 25, f"{result} at {n}", GREEN if record["success"] else RED, 19, True, "rm")
    if t > n:
        text(draw, W//2, 214, "End of recorded episode", GREY, 24, anchor="mm")
        text(draw, W//2, 269, f"{result}    ·    {n/60:.3f} s", color, 24, True, "mm")
        text(draw, W//2, 323, f"Final target distance    {record['end_goal_mm']:.1f} mm",
             GREY, 20, anchor="mm")
    else:
        frame = Image.fromarray(observation(source, t, "head"))
        tile.paste(frame.resize((W-8, 356), Image.Resampling.BILINEAR), (4, 50))
        p = pos[t]
        text(draw, 16, 430, f"Goal   {p['goal_mm']:.1f} mm", GREEN, 18, True)
        text(draw, 222, 430, f"Other   {p['other_mm']:.1f} mm", GREY, 18)
        text(draw, 435, 430, f"Drift   {p['item_ee_drift_mm']:.2f} mm", GREY, 18)
        if t < n:
            k = t - t % 8
            rewrite = steps[k]["rewrite_mrad"]
            jump = steps[t]["jump_mrad"]
            text(draw, 16, 462, f"Rewrite at {k}    {fmt(rewrite)} mrad",
                 RED if rewrite is not None and rewrite > 50 else TEXT, 18)
            text(draw, 339, 462, f"Jump at {t}    {fmt(jump)} mrad",
                 RED if jump is not None and jump > 50 else TEXT, 18)
    draw.line((12, 486, W-12, 486), (60, 73, 87), width=1)
    for x, label, k, shade in [(16, "Alarm", record["first_alarm_t"], RED),
                               (199, "Recover", record["recovery_start_t"], GREEN),
                               (420, "Peak", record["max_rewrite_t"], AMBER)]:
        text(draw, x, 510, f"{label}   {stamp(k)}", shade if k is not None and t >= k else GREY, 19,
             k is not None and t == k)
    return np.asarray(tile)


def legend(t):
    tile = Image.new("RGB", (W, H), (23, 34, 50))
    draw = ImageDraw.Draw(tile)
    text(draw, 28, 43, "UniVTAC    /    Vision FM", AQUA, 23, True)
    text(draw, 28, 95, "8801    ·    Rough prism", TEXT, 32, True)
    text(draw, 28, 139, "Orange pad    /    Seed 0    /    60 Hz", AMBER, 21)
    text(draw, 28, 205, f"t = {t:03d}", TEXT, 35, True)
    text(draw, 286, 205, f"{t/60:.3f} s", GREY, 31)
    for i, k in enumerate((8, 16, 24, 48)):
        x = 28 + 145*i
        tint = AQUA if t == k else (54, 86, 96) if t > k else (51, 65, 86)
        draw.rounded_rectangle((x, 246, x+129, 291), 6, fill=tint)
        text(draw, x+64, 269, f"t = {k}", BG if t == k else TEXT, 20, True, "mm")
    lines = [("Alarm", "First rewrite / jump > 50 or MAE > 5 mrad"),
             ("Recover", "8 clear steps after jump or MAE alarm"),
             ("Peak", "Largest boundary rewrite"),
             ("Drift", "Object motion in the tool frame")]
    for i, (key, phrase) in enumerate(lines):
        text(draw, 28, 340+43*i, key, GREY, 18, True)
        text(draw, 144, 340+43*i, phrase, TEXT, 18)
    return np.asarray(tile)


def render(original, batch, root, out):
    manifest = read(root / "manifest.json")
    require(all(sha(root / k) == v for k, v in manifest["files"].items()), "tables changed")
    groups = manifest["groups"]
    require(groups == list(HISTORICAL if manifest["reference_only"] else LABELS), "missing panel")
    def select(name, g):
        return [r for r in read_csv(root / (name+".csv")) if r["group"] == g and r["scene"] == 8801]
    out.mkdir(parents=True, exist_ok=False)
    path = out / "vision_8801.mp4"
    sources, markers = {}, {}
    with ExitStack() as stack:
        panels = []
        for group in groups:
            record, = select("episodes", group)
            pos, steps = select("positions", group), select("steps", group)
            require(record["choice"] == "rough" and record["goal"] == "orange" and
                    len(pos)-1 == record["steps"] == len(steps), "timeline mismatch")
            sim = (original / "univtac_20261223/output" / group if group in HISTORICAL
                   else batch / group[2:] / "sim")
            folder = sim / "8801_vision"
            files = read(folder / "result.json")["files"]
            require(sha(folder / "rgb.zip") == files["rgb.zip"] and
                    files["trajectory.npz"] == record["trajectory_sha256"], "different capture")
            stream = stack.enter_context(ZipFile(folder / "rgb.zip"))
            panels.append((record, pos, steps, stream))
            sources[group] = files
            markers[group] = select("events_8801", group)
        n = max(p[0]["steps"] for p in panels)
        cols = (len(groups)+1)//2
        with Movie(path, fps=60, crf=17, threads=2) as film:
            for t in range(n+1):
                tiles = [episode_tile(*p, t) for p in panels] + [legend(t)]
                film.frame(np.vstack((np.hstack(tiles[:cols]), np.hstack(tiles[cols:]))))
    check = verify(path, expected=n+1, fps=60)
    write(out / "movie.json", dict(sources=sources, events=markers, qc=check,
          script_sha256=sha(__file__), tables_sha256=sha(root / "manifest.json")))
    print(path, check["decoded"], check["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "batch", "tables", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    render(a.original, a.batch, a.tables, a.out)
