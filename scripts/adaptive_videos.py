"""Index the frozen development videos and render synchronized CPU comparisons.

Use --run R --out NEW_DIR. Only derived MP4s and small JSON/plan files are
opened. Missing items remain explicit in a partial snapshot. A representative
is selected by the official receipts, independently of movie availability.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
from itertools import repeat
from multiprocessing import get_context
import csv
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from adaptive_lab_archive import GOALS, HZ, LABELS, LIMIT
from adaptive_plan import SEEDS, TASKS, TM, UNI, encoded, read, require, sha
from adaptive_tac_archive import compare_state
from adaptive_tac_scenes import T1, T2
from recog07_freeze_rollout_io import MAX_STEPS

SCENES = {"T1": (TM, T1), "T2": (TM, T2), "U1": (UNI, tuple(LABELS))}
FPS = {TM: 20, UNI: HZ}
PAGES = {TM: (("Full", "DPX", "D", "V", "NF", "NH"),
              ("Full", "DPX", "IS", "POS", "SS", "SD")),
         UNI: (("Full", "D", "V", "NF"),)}
RIVALS = {"T2": "DPX", "U1": "D"}
RESULTS = {(True, False): "win", (True, True): "both_success",
           (False, False): "both_failure", (False, True): "loss"}
CONTROL = ("protocol.json", "scenes.json", "train_plan.csv", "rollout_plan.csv")
ERRORS = (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError)
# Stable columns also for snapshots taken before the first media transfer.
COLUMNS = """order queue task mode seed scene config_hash status missing error success reason steps
    choice goal checkpoint_sha256 revision receipt receipt_sha256 reset reset_sha256 score score_sha256
    video video_sha256 video_bytes codec pix_fmt width height fps expected_frames declared_frames
    decoded_frames corrupt_frames pts_errors time_base first_pts last_pts duration_s last_state_s""".split()


def frozen_plan(run):
    control = run / "control"
    stamp = read(control / "frozen.json")
    require(set(stamp) == set(CONTROL) and all(sha(control / k) == stamp[k] for k in CONTROL),
            "changed frozen plan")
    protocol = read(control / "protocol.json")
    require(protocol["run_id"] == run.name and protocol["scope"].startswith("development"),
            "wrong run or scope")
    expected = {(q, task, mode, seed, scene) for q, (task, scenes) in SCENES.items()
                for mode in TASKS[task] for seed in SEEDS for scene in scenes}
    rows = []
    with (control / "rollout_plan.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            key = r["queue"], r["task"], r["mode"], int(r["train_seed"]), int(r["scene_id"])
            require(r["run_id"] == run.name and key in expected, "duplicate or non-development key")
            expected.remove(key)
            q, task, mode, seed, scene = key
            rows.append(dict(order=int(r["order"]), queue=q, task=task, mode=mode, seed=seed,
                             scene=scene, config_hash=r["config_hash"]))
    rows.sort(key=lambda r: r["order"])
    require(not expected and [r["order"] for r in rows] == list(range(len(rows))),
            "incomplete plan or invalid order")
    return rows, stamp


def check_receipt(row, done, run_id):
    require(all(type(done[k]) is type(row[k]) and done[k] == row[k]
                for k in ("task", "mode", "seed", "scene")), "receipt identity")
    n = done["steps"]
    tac = row["task"] == TM
    require(type(n) is int and 0 < n <= (MAX_STEPS if tac else LIMIT)
            and type(done["success"]) is bool and done["reason"] and done["revision"]
            and re.fullmatch("[0-9a-f]{64}", done["checkpoint_sha256"]), "invalid receipt")
    if tac:
        require(done["consumed"] is done["archive_complete"] is done["official_valid"] is True
                and not done["gaps"] and done["group"] == row["queue"] and done["frames"] == n+1,
                "unsealed TacMind receipt")
        dispatched = done.get("dispatched", {})
        require(isinstance(dispatched, dict), "invalid dispatch")
        for k, v in (("run_id", run_id), ("config_hash", row["config_hash"]), ("order", row["order"])):
            require(dispatched.get(k, v) == v, "dispatch " + k)
    else:
        require(done["choice"] == LABELS[row["scene"]] and done["goal"] == GOALS[done["choice"]],
                "wrong U1 class or goal")
        row.update(choice=done["choice"], goal=done["goal"])
    row.update({k: done[k] for k in ("success", "steps", "reason", "checkpoint_sha256", "revision")})
    row["expected_frames"] = n + 1


def check_score(row, score):
    tac = row["task"] == TM
    episode = score["episode"] if tac else score
    require(all(type(episode[k]) is type(row[k]) and episode[k] == row[k] for k in
                ("task", "mode", "seed", "scene", "success", "reason", "steps",
                 "checkpoint_sha256", "revision")), "score differs from receipt")
    n = row["expected_frames"]
    if tac:
        info = score["video"]
        panel, = info["panels"]
        disagreements = score["checks"]["official_recheck_disagreements"]
        require(score["official_valid"] is True and episode["group"] == row["queue"]
                and score["receipt_sha256"] == panel["receipt_sha256"] == row["receipt_sha256"]
                and all(panel[k] == row[k] for k in ("mode", "scene", "seed", "steps"))
                and info["decoded_frames"] == n and info["fps"] == FPS[TM]
                and isinstance(disagreements, dict) and not any(disagreements.values()),
                "invalid TacMind score or panel")
        expected = info["sha256"]
    else:
        require(score["completed_sha256"] == row["receipt_sha256"] and score["video_frames"] == n
                and score["choice"] == row["choice"] and score["goal"] == row["goal"],
                "invalid U1 score")
        expected = score["video_sha256"]
    if row.get("video_sha256"):
        require(expected == row["video_sha256"], "video SHA-256 differs from score")


def initial_state(row, source):
    """Retain measured fields only. T has both pre-settle and first observation states."""
    if row["task"] == TM:
        records = {k: source[k] for k in ("reset", "initial")}
        shapes = dict(joints=(9,), velocity=(9,), robot_base=(13,), ee=(7,),
                      objects=(3, 13), destination=(13,))
    else:
        require(source["scene"] == row["scene"] and source["choice"] == row["choice"], "wrong U1 reset")
        records = {"initial": source}
        shapes = dict(q=(9,), item=(7,), orange=(7,), green=(7,), ee=(7,))
    state = {}
    for phase, record in records.items():
        state[phase] = {}
        for name, shape in shapes.items():
            a = np.asarray(record[name])
            require(a.shape == shape and a.dtype.kind in "ifu" and np.isfinite(a).all(),
                    "invalid initial " + name)
            state[phase][name] = record[name]
    return state


def state_delta(task, a, b):
    if a is None or b is None:
        return {"strict_pair": None}
    if task == TM:
        diffs = {k: compare_state(a[k], b[k]) for k in ("reset", "initial")}
        return dict(strict_pair=all(d["equal_robot_and_task_poses"] for d in diffs.values()), **diffs)
    x, y = a["initial"], b["initial"]
    dq = abs(np.subtract(x["q"], y["q"]))
    d = dict(arm_max_mrad=float(dq[:7].max()*1000), finger_max_um=float(dq[7:].max()*1e6))
    equal = not dq.any()
    for key in ("item", "green", "orange", "ee"):
        p, q = np.asarray(x[key]), np.asarray(y[key])
        sign = -1 if p[3:] @ q[3:] < 0 else 1
        d[key+"_xyz_max_mm"] = float(abs(p[:3]-q[:3]).max()*1000)
        d[key+"_quat_max_abs"] = float(abs(p[3:]-sign*q[3:]).max())
        if key != "ee":
            equal &= d[key+"_xyz_max_mm"] == d[key+"_quat_max_abs"] == 0
    return dict(strict_pair=equal, initial=d)


def select_pairs(rows):
    """Keep plan block order, including unpaired blocks. Never filter by media or reset match."""
    groups = {q: {} for q in RIVALS}
    for r in sorted(rows, key=lambda row: row["order"]):
        q = r["queue"]
        if q in groups:
            block = groups[q].setdefault((r["scene"], r["seed"]), {})
            require(r["mode"] not in block, "duplicate mode within block")
            block[r["mode"]] = r

    results = {}
    for q, blocks in groups.items():
        rival = RIVALS[q]
        pairs, first = [], {}
        counts, strict = (dict.fromkeys(RESULTS.values(), 0) for _ in range(2))
        missing = 0
        for (scene, seed), block in blocks.items():
            a, b = (block.get(m, {}) for m in ("Full", rival))
            outcome = RESULTS.get((a.get("success"), b.get("success")))
            pair = dict(scene=scene, seed=seed, orders=[a.get("order"), b.get("order")],
                        success=[a.get("success"), b.get("success")], outcome=outcome,
                        earlier_unresolved=missing, strict_pair=None)
            if outcome is None:
                missing += 1
            else:
                pair.update(state_delta(SCENES[q][0], a.get("state"), b.get("state")))
                counts[outcome] += 1
                strict[outcome] += int(pair["strict_pair"] is True)
                first.setdefault(outcome, len(pairs))
            pairs.append(pair)
        results[q] = dict(modes=["Full", rival], planned=len(pairs), paired=len(pairs)-missing,
                          missing=missing, counts=counts, strict_counts=strict,
                          reset_unknown=sum(p["outcome"] is not None and p["strict_pair"] is None
                                            for p in pairs),
                          first={k: first.get(k) for k in counts}, pairs=pairs)
    return results


def inspect_movie(path, fps, stats):
    """Decode the complete bitstream even for an orphan whose score has not arrived yet."""
    import av

    stats.update(decoded_frames=0, corrupt_frames=0, pts_errors=0)
    with av.open(str(path), "r", format="mov") as movie:
        require(len(movie.streams) == len(movie.streams.video) == 1, "expected one silent video")
        stream = movie.streams.video[0]
        stream.thread_count = 1
        stats.update(codec=stream.codec_context.name, pix_fmt=stream.codec_context.pix_fmt,
                     width=stream.width, height=stream.height, fps=str(stream.average_rate),
                     declared_frames=stream.frames, time_base=str(stream.time_base))
        for i, frame in enumerate(movie.decode(stream)):
            if not i:
                stats["first_pts"] = frame.pts
            stats["last_pts"] = frame.pts
            stats["decoded_frames"] += 1
            stats["corrupt_frames"] += int(frame.is_corrupt or frame.width != stream.width
                                            or frame.height != stream.height)
            if frame.pts is None or frame.pts * frame.time_base != Fraction(i, fps):
                stats["pts_errors"] += 1
        n = stats["decoded_frames"]
        require(stats["codec"] == "h264" and stats["pix_fmt"] == "yuv420p"
                and stream.average_rate == fps and not stats["pts_errors"], "wrong codec or clock")
        require(n > 0 and n == stream.frames == stats.get("expected_frames", n)
                and not stats["corrupt_frames"], "damaged movie or frame count mismatch")
    stats.update(duration_s=n/fps, last_state_s=(n-1)/fps)


def inspect_episode(run, key):
    import av

    row = dict(key)
    rel = Path(key["task"]) / f'{key["mode"]}_s{key["seed"]}' / str(key["scene"])
    media, raw = run / "media" / rel, run / "rollout" / rel
    errors, missing, data = [], [], {}
    for name, path in (("receipt", raw/"completed.json"), ("reset", raw/"reset.json"),
                       ("score", media/"score.json"), ("video", media/"video.mp4")):
        row[name] = str(path.relative_to(run))
        try:
            require(path == path.resolve(), "indirect source")
            if not path.is_file():
                if name != "reset":
                    missing.append(name)
                continue
            if name == "video":
                row["video_sha256"] = sha(path)
                row["video_bytes"] = path.stat().st_size
            else:
                payload = path.read_bytes()
                # Shell redirection creates U1's empty score before the encoder starts.
                if name == "score" and not payload.strip():
                    missing.append(name)
                    continue
                row[name+"_sha256"] = hashlib.sha256(payload).hexdigest()
                value = json.loads(payload)
                require(isinstance(value, dict), "expected JSON object")
                data[name] = value
        except ERRORS as exc:
            errors.append(f"{name}: {exc}")
    try:
        if "receipt" in data:
            check_receipt(row, data["receipt"], run.name)
            if "reset" in data:
                hashes = data["receipt"]["sha256" if row["task"] == TM else "hashes"]
                require(hashes["reset.json"] == row["reset_sha256"], "reset SHA-256 differs from receipt")
                row["state"] = initial_state(row, data["reset"])
            if "score" in data:
                check_score(row, data["score"])
                if key["task"] == TM:
                    state = initial_state(row, data["score"])
                    require(row.get("state", state) == state, "reset differs from score")
                    row["state"] = state
            if not row.get("state"):
                missing.append("initial state")
    except ERRORS as exc:
        errors.append(f"evidence: {exc}")
    if "video_sha256" in row:
        try:
            inspect_movie(run / row["video"], FPS[row["task"]], row)
        except (*ERRORS, av.error.FFmpegError) as exc:
            errors.append(f"decode: {exc}")
    row.update(status="invalid" if errors else "pending" if missing else "verified",
               missing=", ".join(missing), error=" | ".join(errors).replace(str(run)+"/", ""))
    return row


def comparisons(rows, selection):
    """Use the same last tick across pages. Repeat both reference modes on T1."""
    fixed = {(q, scene): {} for q in ("T1", "U1") for scene in SCENES[q][1]}
    by_order = {r["order"]: r for r in rows}
    for r in rows:
        if r["queue"] in ("T1", "U1") and r["seed"] == 0:
            fixed[r["queue"], r["scene"]][r["mode"]] = r
    for (q, scene), block in fixed.items():
        task = SCENES[q][0]
        missing = [m for m in TASKS[task] if block.get(m, {}).get("status") != "verified"]
        pages = PAGES[task]
        if missing:
            available = [m for m in dict.fromkeys(m for page in pages for m in page) if m not in missing]
            pages = [available] if len(available) <= 6 else [
                [m for m in page if m in available] for page in pages]
        last = max((r["steps"] for m, r in block.items() if m not in missing), default=None)
        for i, modes in enumerate(pages, 1):
            yield dict(queue=q, scene=scene, seed=0, kind="fixed", page=i, pages=len(pages),
                       orders=[block[m]["order"] for m in modes], missing_modes=missing,
                       last_state=last, status="ready" if len(modes) >= 2 else "pending")

    for q, group in selection.items():
        for kind, i in group["first"].items():
            if i is None:
                yield dict(queue=q, kind=kind, status="pending" if group["missing"] else "absent")
                continue
            pair = group["pairs"][i]
            items = [by_order[o] for o in pair["orders"]]
            missing = [r["mode"] for r in items if r["status"] != "verified"]
            yield dict(queue=q, kind=kind, scene=pair["scene"], seed=pair["seed"], page=1, pages=1,
                       orders=pair["orders"], missing_modes=missing, strict_pair=pair["strict_pair"],
                       provisional=bool(pair["earlier_unresolved"]), last_state=max(r["steps"] for r in items),
                       status="pending" if missing else "ready")


def tile(frame, width, height):
    # Replace only the scorer's title strip. Keep both source views, pads and telemetry.
    cut = {(1280, 720): 80, (960, 622): 48}.get((frame.width, frame.height), 0)
    scale = min(width/frame.width, height/(frame.height-cut))
    w, h = round(frame.width*scale), round(frame.height*scale)
    rgb = frame.to_image(width=w, height=h, interpolation="AREA")
    return rgb.crop((0, round(cut*scale), w, h)) if cut else rgb


def canvas(job, items, pictures, t, size):
    from PIL import Image, ImageDraw
    from casr_movie import font

    width, height, cols, w, h = size
    last, fps = job["last_state"], FPS[items[0]["task"]]
    bg, bar = "#0b131e", "#192b40"
    white, quiet, aqua, amber = "#f2f6fc", "#bacbdd", "#71e4d4", "#ffc787"
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, pts=21, color=white, bold=False, anchor="lm"):
        draw.text((x, y), text, font=font(pts, bold), fill=color, anchor=anchor)

    name = "Recog 07" if items[0]["task"] == TM else "UniVTAC"
    label(18, 28, f'{job["queue"]}   /   {name}      Scene {job["scene"]}      Seed {job["seed"]}', 25, white, True)
    label(width-18, 28, f'{fps} Hz      State {t:03d} / {last:03d}      {t/fps:06.3f} s',
          24, aqua, True, "rm")
    if job["kind"] == "history_case":
        desc = "HISTORY EXAMPLE   /   31   visible in past      52   not detected in either current view"
    elif job["kind"] == "fixed":
        total = len(TASKS[items[0]["task"]])
        desc = f"FIXED   /   {total} MODES"
        if job["missing_modes"]:
            desc = f'PARTIAL   /   {total-len(job["missing_modes"])} OF {total} MODES'
        if job["pages"] > 1:
            desc += f'   /   PAGE {job["page"]} OF {job["pages"]}'
    else:
        verdict = dict(win="Full wins", loss="Full loses", both_success="Both pass", both_failure="Both fail")
        desc = f'Full vs {items[1]["mode"]}   /   {verdict[job["kind"]]}'
        desc += "   /   " + ("MATCHED RESET" if job["strict_pair"] else "RESET DIFFERS")
        if job["provisional"]:
            desc += "   /   PROVISIONAL"
    label(18, 65, desc, 18, quiet, True)
    views = "Agent view   /   Wrist   /   Left and right pads" if items[0]["task"] == TM else (
        f'{items[0]["choice"].title()}    /    {items[0]["goal"].title()} pad')
    label(width-18, 65, views, 19, quiet, anchor="rm")
    draw.rectangle((16, 86, width-16, 89), fill=bar)
    draw.rectangle((16, 86, 16+round((width-32)*t/last), 89), fill=aqua)
    for i, (row, picture) in enumerate(zip(items, pictures, strict=True)):
        x, y = 16 + i % cols*(w+12), 104 + i // cols*(h+58)
        end = row["steps"]
        draw.rectangle((x, y, x+w-1, y+45), fill=bar)
        label(x+13, y+22, row["mode"], 25, white, True)
        phase = "RUNNING" if t < end else "END" if t == end else f"HOLD  @  {end/fps:.3f} s"
        label(x+w//2, y+22, phase, 19, quiet if t < end else amber, True, "mm")
        label(x+w-13, y+22, "FINAL PASS" if row["success"] else "FINAL FAIL",
              19, aqua if row["success"] else amber, True, "rm")
        image.paste(picture, (x+(w-picture.width)//2, y+46+(h-picture.height)//2))
    return image


def render(run, path, job, items, *, compose=canvas):
    """Read one frame per active source at tick t. Reuse only an ended panel's last image."""
    import av

    require(2 <= len(items) <= 6 and len({r["mode"] for r in items}) == len(items)
            and all(r["status"] == "verified" and r["queue"] == job["queue"]
                    and r["seed"] == job["seed"] and r["scene"] == job["scene"]
                    and r["steps"] <= job["last_state"] for r in items), "unpaired video")
    fps = FPS[items[0]["task"]]
    cols = 2 if len(items) in (2, 4) else 3
    w = 624 if cols == 3 else 816 if len(items) == 4 else 928
    h = w//2 if items[0]["task"] == TM else round(w*.60/2)*2
    width, height = 20+cols*(w+12), 108+((len(items)+cols-1)//cols)*(h+58)
    size = width, height, cols, w, h
    count = job["last_state"] + 1
    tmp = path.with_suffix(".part.mp4")
    with ExitStack() as stack:
        readers = []
        for row in items:
            source = run / row["video"]
            require(sha(source) == row["video_sha256"], "movie changed after indexing")
            movie = stack.enter_context(av.open(str(source), "r", format="mov"))
            stream = movie.streams.video[0]
            stream.thread_count = 1
            readers.append(movie.decode(stream))
        writer = stack.enter_context(av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}))
        stream = writer.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.thread_count = 2
        stream.options = {"crf": "17", "preset": "veryfast"}
        pictures = [None] * len(items)
        for t in range(count):
            for i, (row, frames) in enumerate(zip(items, readers)):
                if t <= row["steps"]:
                    pictures[i] = tile(next(frames), w, h)
            frame = av.VideoFrame.from_image(compose(job, items, pictures, t, size))
            frame.pts, frame.time_base = t, Fraction(1, fps)
            writer.mux(stream.encode(frame))
        writer.mux(stream.encode(None))
    stats = dict(expected_frames=count)
    inspect_movie(tmp, fps, stats)
    os.link(tmp, path)
    tmp.unlink()
    return dict(**stats, video=path.name, video_sha256=sha(path), video_bytes=path.stat().st_size,
                held_frames={r["mode"]: job["last_state"]-r["steps"] for r in items})


def markdown(run, out, rows, selection, jobs):
    text = ["# 开发场景视频", "",
            "以首个控制状态为零点。T 每秒 20 帧，U 每秒 60 帧。HOLD 标记提前结束后的末帧。",
            "PARTIAL 表示模式尚未齐备，PROVISIONAL 表示更早的配对尚无完整回执。",
            "同场景、同训练种子配对，复位差异见 [配对记录](selection.json) 和 [初态](initial_states.json)。",
            "", "## Full 的成对结果", "",
            "| 组别 | 已配对 / 计划 | 胜 | 同胜 | 同败 | 负 | 严格初态相同 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for q, group in selection.items():
        counts = " | ".join(str(group["counts"][k]) for k in RESULTS.values())
        text.append(f'| {q} 对 {RIVALS[q]} | {group["paired"]} / {group["planned"]} | '
                    f'{counts} | {sum(group["strict_counts"].values())} |')
    text += ["", "## 同步对照", "", "各类首例取冻结计划中最早的已配对项。缺片时保留原选择。", "",
             "| 组别 | 类别 | 场景 | 训练种子 | 模式 | 视频或状态 |",
             "|---|---|---|---|---|---|"]
    kinds = dict(fixed="固定", win="胜", both_success="同胜", both_failure="同败", loss="负")
    status = dict(pending="待补", absent="无此类", ready="仅索引", invalid="核验未通过")
    for job in jobs:
        kind = kinds[job["kind"]]
        if job.get("pages", 1) > 1:
            kind += f' {job["page"]}/{job["pages"]}'
        if job.get("provisional"):
            kind += "（暂定）"
        if job.get("missing_modes"):
            kind += "（缺 " + " ".join(job["missing_modes"]) + "）"
        link = (f'[播放 · {job["decoded_frames"]} 帧]({job["video"]})'
                if "video" in job else status[job["status"]])
        text.append(f'| {job["queue"]} | {kind} | {job.get("scene", "")} | {job.get("seed", "")} | '
                    f'{" / ".join(job.get("modes", []))} | {link} |')
    text += ["", "## 单场视频", "", "[逐项哈希、解码统计与缺失清单](videos.csv) · [汇总](summary.json)", "",
             "| 计划序号 | 组别 | 场景 | 训练种子 | 模式 | 官方结果 | 已解码帧数 | 单场 |",
             "|---:|---|---:|---:|---|---|---:|---|"]
    for r in rows:
        if not r.get("video_sha256"):
            continue
        link = (f'[播放]({os.path.relpath(run / r["video"], out)})'
                if r["status"] == "verified" else status[r["status"]])
        result = {True: "成功", False: "失败", None: "待核"}[r.get("success")]
        text.append(f'| {r["order"]} | {r["queue"]} | {r["scene"]} | {r["seed"]} | {r["mode"]} | '
                    f'{result} | {r["decoded_frames"]} | {link} |')
    return "\n".join(text) + "\n"


def render_one(run, out, job, items):
    import av
    name = f'{job["queue"]}_{job["scene"]}_s{job["seed"]}_{job["kind"]}_p{job["page"]}.mp4'
    try:
        return dict(render(run, out/name, job, items), status="rendered")
    except (*ERRORS, av.error.FFmpegError, StopIteration) as exc:
        return dict(status="invalid", error=str(exc).replace(str(run)+"/", ""))


def build(run, out, *, index_only=False, workers=1):
    import av

    run, out = Path(run).resolve(strict=True), Path(out).resolve()
    require(not any(out.is_relative_to(run / name) for name in ("media", "rollout", "train", "cache")),
            "output inside experiment inputs")
    plan, stamp = frozen_plan(run)
    require(1 <= workers <= 6, "select one to six CPU workers")
    out.mkdir(parents=True, exist_ok=False)
    # Ordered map preserves plan order and makes selection independent of CPU scheduling.
    pool = (ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1
            else nullcontext())
    with pool as executor:
        ordered = executor.map if executor else map
        rows = list(ordered(inspect_episode, repeat(run), plan))
        selection = select_pairs(rows)
        jobs = list(comparisons(rows, selection))
        ready, inputs = [], []
        for job in jobs:
            items = [rows[i] for i in job.get("orders", [])]
            job["modes"] = [r["mode"] for r in items]
            if not index_only and job["status"] == "ready":
                ready.append(job)
                inputs.append(items)
        for job, result in zip(ready, ordered(render_one, repeat(run), repeat(out), ready, inputs)):
            job.update(result)
    states = {r["order"]: r.pop("state") for r in rows if "state" in r}
    for name, value in (("selection", selection), ("initial_states", states), ("comparisons", jobs)):
        (out / (name+".json")).write_bytes(encoded(value))
    with (out / "videos.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "index.md").write_text(markdown(run, out, rows, selection, jobs))
    inputs = {f"control/{k}": v for k, v in stamp.items()}
    inputs["control/frozen.json"] = sha(run / "control/frozen.json")
    for r in rows:
        for name in ("receipt", "reset", "score", "video"):
            if r.get(name+"_sha256"):
                inputs[r[name]] = r[name+"_sha256"]
    (out / "inputs.sha256").write_text("".join(f"{v}  {k}\n" for k, v in inputs.items()))
    bad = sum(r["status"] == "invalid" for r in rows+jobs)
    verified = sum(r["status"] == "verified" for r in rows)
    summary = dict(run_id=run.name, plan_sha256=stamp["rollout_plan.csv"], script_sha256=sha(__file__),
                   pyav=av.__version__, index_only=index_only, planned=len(rows),
                   receipts=sum("success" in r for r in rows), videos=sum("video_sha256" in r for r in rows),
                   verified=verified, singles_by_queue={q: Counter(r["status"] for r in rows if r["queue"] == q)
                                                       for q in SCENES},
                   comparisons=Counter(j["status"] for j in jobs), invalid=bad,
                   decoded_single_frames=sum(r.get("decoded_frames", 0) for r in rows),
                   decoded_comparison_frames=sum(j.get("decoded_frames", 0) for j in jobs),
                   complete=not bad and verified == len(rows))
    (out / "summary.json").write_bytes(encoded(summary))
    files = sorted(f for f in out.iterdir() if f.is_file() and not f.name.endswith(".part.mp4"))
    (out / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, help="frozen development run R")
    parser.add_argument("--out", type=Path, required=True, help="new snapshot directory")
    parser.add_argument("--index-only", action="store_true", help="verify and select without encoding")
    parser.add_argument("--require-complete", action="store_true", help="also fail on missing inputs")
    parser.add_argument("--workers", type=int, default=1, help="parallel CPU decoders and panel writers (1-6)")
    args = parser.parse_args()
    summary = build(args.run, args.out, index_only=args.index_only, workers=args.workers)
    print(json.dumps(summary, indent=2))
    if summary["invalid"] or (args.require_complete and not summary["complete"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
