"""Check stored VT rollouts on CPU, including raw pixels and actual encoder receipts. No inference."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from casr_movie import AMBER, AQUA, GREEN, Movie, lines, save_preview, tile, verify
from report_univtac import assess
from tacmind_rollout import checksum, read, require
from uni_eval_protocol import CLEAN51
from univtac_data import CAMERAS, TACTILE, REV, TASK, EXEC
from univtac_vt_data import ARMS, RECIPE, SHAPES, executed, resize, save, scale, start
from univtac_vt_protocol import CASES, cases_for, check_reply, indices, unpack

NAMES = {"act": "ACT-Tactile", "diffusion": "DP-Tactile"}
CHANNELS = CAMERAS + TACTILE
FPS = 60


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def decode(archive, t):
    frames = []
    for name, shape in zip(CHANNELS, SHAPES):
        raw = archive.read(f"{t:04d}/{name}.png")
        require(raw[:8] == b"\x89PNG\r\n\x1a\n", "expected lossless PNG")
        im = cv2.imdecode(np.frombuffer(raw, "u1"), cv2.IMREAD_UNCHANGED)
        require(im is not None and im.shape == shape and im.dtype == np.uint8, "invalid raw image")
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return frames


def validate_case(folder, models):
    case = folder.name
    scene, arm = CASES[case]
    result, claim = (read(folder / (k+".json")) for k in ("result", "claimed"))
    session = folder.parent / "sessions" / claim["session"]
    plan = read(session / "plan.json")
    runs = read(session / "complete.json")
    n = result["steps"]
    require(case in plan["cases"] and plan["upstream"] == REV and plan["config"] == CLEAN51
            and plan["recipe"] == RECIPE and runs["plan"] == checksum(session / "plan.json")
            and runs["results"][case] == result and result["task"] == TASK and result["scene"] == scene
            and result["policy"] == arm + "_tactile" and result["train_seed"] == 0
            and result["clock_hz"] == FPS and result["physical_hz"] == 120 and not result["force"]
            and result["prefix_start"] == start(arm) and claim["case"] == case and claim["no_retry"]
            and claim["checkpoint"] == result["checkpoint"] == plan["weights"][arm]
            and 0 < n <= 300 and result["replans"] == (n + EXEC - 1)//EXEC, "wrong trial identity")
    require(set(result["files"]) == {"trajectory.npz", "rgb.zip", "requests.json", "claimed.json", "reset.json"}
            and all(checksum(folder / k) == v for k, v in result["files"].items()), "raw file mismatch")
    model = models / TASK / f"{arm}_s0"
    completed = read(model / "completed.json")
    require(completed["steps"] == 8000 and completed["sha256"]["model.safetensors"] == result["checkpoint"]
            and completed["sha256"]["manifest.json"] == checksum(model / "manifest.json"), "checkpoint identity")
    meta = read(model / "manifest.json")
    require(meta["policy"] == arm and meta["seed"] == 0 and meta["task"] == TASK, "wrong model")
    ctrl = read(folder / "controller.json")
    require(ctrl["result"] == checksum(folder / "result.json") and ctrl["file"] == checksum(folder / "controller.npz"),
            "controller readback receipt")
    z, pd = load(folder / "trajectory.npz"), load(folder / "controller.npz")
    np.testing.assert_array_equal(z["physical"], pd["physics"])
    np.testing.assert_array_equal(np.diff(z["physical"]), np.full(n, 2))
    np.testing.assert_array_equal(z["time"], np.arange(n + 1)/FPS)
    np.testing.assert_array_equal(z["target"], executed(z["predicted"], arm).reshape(-1, 8)[:n])
    measured = pd["adopted"][1:] - z["target"][:, [0, 1, 2, 3, 4, 5, 6, 7, 7]]
    np.testing.assert_allclose([abs(measured[:, :7]).max(), abs(measured[:, 7:]).max()],
                               [ctrl["arm_rad"], ctrl["finger_m"]], atol=0, rtol=0)
    reset = read(folder / "reset.json")
    for name, shape in (("q", (9,)), ("ee", (7,)), ("item", (7,)), ("green", (7,)), ("orange", (7,)),
                        ("physical", ()), ("success", ())):
        require(z[name].shape == (n+1, *shape) and np.isfinite(z[name]).all(), "invalid series " + name)
        np.testing.assert_array_equal(z[name][0], reset[name])
    goal = result["goal"]
    require(reset["choice"] == result["choice"] in ("rough", "plain") and
            goal == ("orange" if result["choice"] == "rough" else "green"), "class-to-pad mapping")
    other = "orange" if goal == "green" else "green"
    ok, info, dist = assess(z["item"], z[goal][0], z[other][0])
    np.testing.assert_array_equal(z["success"], ok)
    require(not ok[:-1].any() and bool(ok[-1]) == result["success"] and
            ((result["reason"] == "success" and result["success"]) or
             (not result["success"] and result["reason"] == "step_limit" and n == 300)), "termination")
    native = read(folder / "native/metadata.json")[str(scene)]
    require(native["result"] == ("success" if result["success"] else "failed"), "native metadata")
    booked = read(folder / "requests.json")
    require(set(booked) == {f"{i:04d}.npz" for i in range(0, n, EXEC)}, "missing inference receipts")
    require({p.name for p in (folder / "requests").glob("*.npz")} == set(booked), "unbound extra inference")
    summary = dict(result=result, result_sha256=checksum(folder / "result.json"),
                   controller=ctrl, official_recomputed=True, **info)
    return summary, z, dist, booked, meta["config"]["stats"]


def check_request(folder, t, sha, history, z, result, stats):
    case = folder.name
    arm = CASES[case][1]
    path = folder / "requests" / f"{t:04d}.npz"
    require(checksum(path) == sha, "changed worker packet")
    req = load(path)
    d = {k: req.pop(k) for k in ("raw", "images", "key")}
    req["key"] = d["key"]
    touch = req.pop("normalized_touch")
    rtt = req.pop("worker_ms")
    full, _, actual = check_reply(d, req, case, t, result["checkpoint"])
    np.testing.assert_array_equal(full, z["predicted"][t//EXEC])
    np.testing.assert_array_equal(touch, actual)
    np.testing.assert_array_equal(rtt, z["worker_ms"][t//EXEC])
    np.testing.assert_array_equal(req["compute_ms"], z["compute_ms"][t//EXEC])
    idx = indices(arm, t)
    np.testing.assert_array_equal(d["raw"], z["q"][idx, :8])
    np.testing.assert_array_equal(d["images"], np.stack([history[i] for i in idx]))
    # Independent CPU reproduction of LeRobot Normalize (GPU division may round differently).
    def normalized(k, x):
        spec = stats["observation." + k]
        return (x - np.asarray(spec["mean"], "f")) / (np.asarray(spec["std"], "f") + np.float32(1e-8))
    np.testing.assert_allclose(req["normalized_state"], normalized("state", scale(d["raw"])), atol=1e-6, rtol=1e-6)
    captured = unpack(d["images"], req["lut"])
    for i, view in enumerate(RECIPE["image_order"]):
        scaled = np.moveaxis(d["images"][:, i], -1, 1).astype("f") / 255
        np.testing.assert_allclose(captured[:, i], normalized("images." + view, scaled), atol=1e-6, rtol=1e-6)
    return req["features_var"].min(0)


def distance_text(metres):
    # report_univtac.assess returns a trace in metres and a summary in millimetres.
    return f"Goal distance    {1000 * metres:.1f} mm"


def panel(images, result, t, dist):
    scene, arm = CASES[f'{result["scene"]}_{result["policy"]}']
    finished = t == result["steps"]
    status, color = ("Running", AQUA) if not finished else (
        ("Success", GREEN) if result["success"] else ("Timeout", AMBER))
    title = lines(960, 46, [(f"UniVTAC   /   {NAMES[arm]}    ·    {scene}     {t/FPS:.2f} s     "
                            f"step {t}    {status}", color)], 20)
    rgb = np.hstack([tile(im, 480, 302, k) for im, k in zip(images[:2], ("Head", "Wrist"))])
    desc = lines(320, 272, [("Grasp classify", color), f'Surface    {result["choice"]}',
                            f'Goal pad    {result["goal"]}', distance_text(dist[t]),
                            "60 Hz    /    8-step prefix"], 18)
    bottom = np.hstack([tile(im, 320, 272, k) for im, k in zip(images[2:], ("Left marker", "Right marker"))] + [desc])
    return np.vstack((title, rgb, bottom))


def render(sim, models, case, out, stack):
    src = sim / case
    summary, z, dist, book, stats = validate_case(src, models)
    result, n = summary["result"], summary["result"]["steps"]
    archive = stack.enter_context(ZipFile(src / "rgb.zip"))
    require(sorted(archive.namelist()) ==
            sorted(f"{t:04d}/{k}.png" for t in range(n+1) for k in CHANNELS), "missing or repeated PNG")
    movies = {}
    if out:
        (out / case).mkdir()
        for k in ("head", "wrist", "combined"):
            movies[k] = stack.enter_context(Movie(out / case / (k+".mp4"), fps=FPS, threads=1))
    history, checks = {}, []
    low, high = np.full(4, 255), np.zeros(4, int)
    for t in range(n+1):
        images = decode(archive, t)
        low = np.minimum(low, [int(v.min()) for v in images])
        high = np.maximum(high, [int(v.max()) for v in images])
        history[t] = resize(images)
        history.pop(t-2, None)
        if t < n and t % EXEC == 0:
            checks.append(check_request(src, t, book[f"{t:04d}.npz"], history, z, result, stats))
        frame = None
        if out:
            frame = panel(images, result, t, dist)
            for name, x in zip(movies, (*images[:2], frame)):
                movies[name].frame(x)
        yield frame
    summary.update(frames_per_stream=n+1, inference_receipts=len(checks),
                   min_feature_var=np.min(checks, axis=0).tolist(), sensor_min=low.tolist(), sensor_max=high.tolist())
    return summary


def group(sim, models, out, cases):
    """Video time follows state index. Hold the terminal frame until the paired scene ends."""
    rows, movies, previews = {}, {}, []
    scene = CASES[cases[0]][0]
    with ExitStack() as stack:
        streams = {k: render(sim, models, k, out, stack) for k in cases}
        pair = None
        if out and len(cases) == 2:
            pair = f"{scene}_comparison.mp4"
            writer = stack.enter_context(Movie(out / pair, fps=FPS, threads=1))
        latest, t = {}, 0
        while len(rows) < len(cases):
            for k in cases:
                if k in rows:
                    continue
                try:
                    latest[k] = next(streams[k])
                except StopIteration as end:
                    rows[k] = end.value
            if len(rows) == len(cases):
                break
            if pair:
                image = np.hstack([latest[k] for k in cases])
                writer.frame(image)
                if t in (0, 8, 24):
                    previews.append(image)
            t += 1
        if pair:
            previews.append(image)
    if out:
        for k, row in rows.items():
            for video in ("head", "wrist", "combined"):
                path = f"{k}/{video}.mp4"
                movies[path] = verify(out / path, row["frames_per_stream"], FPS)
        if pair:
            movies[pair] = verify(out / pair, t, FPS, skip_top=46)
            save_preview(out / f"{scene}_preview.jpg", previews)
    return rows, movies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--models", type=Path, help="defaults to sim/../models")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--cases", nargs="+", default=["all"])
    p.add_argument("--verify-only", action="store_true", help="check evidence without video export")
    args = p.parse_args()
    cases = cases_for(args.cases)
    models = args.models or args.sim.parent / "models"
    args.out.mkdir(parents=True, exist_ok=False)
    audit = {"episodes": {}, "videos": {}}
    if len(cases) == len(CASES):
        full = read(args.sim / "complete.json")
        require(full["episodes"] == len(CASES) and set(full["results"]) == set(CASES), "incomplete matrix")
        for k in cases:
            require(full["results"][k] == read(args.sim / k / "result.json"), "unsealed result")
    for scene in sorted({CASES[k][0] for k in cases}):
        keys = [f"{scene}_{a}_tactile" for a in ARMS if f"{scene}_{a}_tactile" in cases]
        rows, movies = group(args.sim, models, None if args.verify_only else args.out, keys)
        audit["episodes"].update(rows)
        audit["videos"].update(movies)
        save(args.out / f"{scene}.json", dict(episodes=rows, videos=movies))
        print("VERIFIED", scene, list(rows), len(movies), flush=True)
    save(args.out / "audit.json", audit)
    print("COMPLETE", len(cases), len(audit["videos"]), flush=True)


if __name__ == "__main__":
    main()
