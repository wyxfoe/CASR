"""One descriptive, post-hoc T2 walkthrough. Read verified recordings, never run a policy."""
import argparse
import itertools
from pathlib import Path

from adaptive_plan import TM, encoded, read, require, sha
from adaptive_videos import canvas, frozen_plan, inspect_episode, render, state_delta

MODES = ("V", "NF", "Full", "D", "DPX")
SCENE, SEED, PAST, STEP = 9106, 1, 31, 52
LABELS = {"cap_crosshatch": "Crosshatch", "cap_smooth": "Smooth", "cap_horizontal": "Horizontal"}


def extract(mode, score):
    e, v = score["episode"], score["visibility"]
    require((e["mode"], e["seed"], e["scene"]) == (mode, SEED, SCENE), "different episode")
    require(v["status"] == "measured" and v["registration_valid"], "unregistered view")
    rows = [r for r in v["before_selection"]["rows"] if r["t"] == STEP]
    require(len(rows) == 1 and STEP < e["selection_request_t"] <= e["selection_t"] <= e["steps"],
            "not before selection")
    r = rows[0]
    require(r["past"] == list(range(21, STEP, 2)) and r["visible_past"][-1:] == [PAST]
            and r["current"] == 0 and r["hidden_both"] and r["history_supplies_position"],
            "no shared visual opportunity")
    require(r["at_or_after_read"] is (None if mode == "V" else True) and
            e["first_fusion_read_t"] == (None if mode == "V" else STEP), "wrong tactile availability")
    require(e["selection"] in LABELS and e["first_probe"] == "cap_crosshatch", "object mismatch")
    return dict({k: e[k] for k in ("mode", "steps", "success", "first_touch_tick",
                                   "first_fusion_read_t", "first_rejection_i", "first_next_motion_t",
                                   "selection_request_t", "selection_t", "selection", "target_lift_i",
                                   "geometry_i", "released_i", "stable_i")},
                latest_visible_displacement_mm=r["displacement_mm"][-1])


def compose(job, items, pictures, t, size):
    """Use only the spare sixth panel. All five videos keep the original simulation clock."""
    from PIL import ImageDraw
    from casr_movie import font
    image = canvas(job, items, pictures, t, size)
    _, _, cols, w, h = size
    x, y = 16+2*(w+12), 104+h+58
    draw = ImageDraw.Draw(image)
    white, quiet, accent, warn = "#f2f6fc", "#bacbdd", "#71e4d4", "#ffc787"
    draw.rectangle((x, y, x+w-1, y+h+45), fill="#142335")

    def text(dx, dy, line, pts=19, color=quiet, bold=False):
        draw.text((x+dx, y+dy), line, font=font(pts, bold), fill=color, anchor="lm")

    text(16, 24, "First clear selection", 23, white, True)
    text(365, 24, "Target   /   Horizontal", 18, accent, True)
    draw.line((x+16, y+47, x+w-16, y+47), fill="#3e536c")
    for i, r in enumerate(job["records"]):
        dy = 75+40*i
        text(16, dy, r["mode"], 21, white, True)
        seen = t >= r["selection_t"]
        text(117, dy, f'{r["selection_t"]/20:.2f} s' if seen else "…")
        if seen:
            correct = r["selection"] == "cap_horizontal"
            text(235, dy, LABELS[r["selection"]], 20, accent if correct else warn, True)
        else:
            text(235, dy, "Pending")
        if r["target_lift_i"] is not None and t >= r["target_lift_i"]:
            text(429, dy, "Target lifted", 19, accent)
    draw.line((x+16, y+263, x+w-16, y+263), fill="#3e536c")
    text(16, 289, "02.60 s    /    First contact input for the four tactile policies", 17, white)
    text(16, 324, "V uses vision and proprioception. Visibility does not prove use.", 16)
    return image


def generate(run, out):
    run, out = run.resolve(strict=True), out.resolve()
    require(not out.is_relative_to(run) or out.is_relative_to(run/"analysis"), "analysis output only")
    plan, stamp = frozen_plan(run)
    keys = {r["mode"]: r for r in plan if (r["queue"], r["scene"], r["seed"]) == ("T2", SCENE, SEED)}
    items, records = [], []
    for mode in MODES:
        row = inspect_episode(run, keys[mode])
        require(row["status"] == "verified" and sha(run/row["score"]) == row["score_sha256"],
                "unverified source")
        record = extract(mode, read(run/row["score"]))
        for k in ("order", "score_sha256", "receipt_sha256", "video_sha256"):
            record[k] = row[k]
        items.append(row)
        records.append(record)
    for a, b in itertools.combinations(items, 2):
        require(state_delta(TM, a["state"], b["state"])["strict_pair"], "different initial poses")
    job = dict(queue="T2", scene=SCENE, seed=SEED, kind="history_case", records=records,
               last_state=max(r["steps"] for r in items), post_hoc=True, past=PAST, step=STEP)
    out.mkdir(parents=True, exist_ok=False)
    stats = render(run, out/"T2_9106_s1_history.mp4", job, items, compose=compose)
    (out/"case.json").write_bytes(encoded(dict(**job, **stats, frozen=stamp)))
    print(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    generate(args.run, args.out)
