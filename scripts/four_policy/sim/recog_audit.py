"""CPU verification of the official GSmini outcome, replay clock and all four native streams."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from adaptive_tac_archive import official
from adaptive_tac_scenes import OBJECTS, compare_reset, layout, xy
from adaptive_tac_score import stages
from four_policy.sim.audit import identity, panel
from four_policy.sim.contract import RECOG, SCRIPTS, noise_seed
from four_policy.sim.recog import aligned
from four_policy.sim.recog_io import check_evidence, check_inputs
from paper_nf.A.contract import SPLIT
from recog07_freeze_report_trace import arrays, clipping, preprocess, trace_checks
from recog07_freeze_rollout_archive import JOINTS, SCENE_KEYS, STATES, check_commands
from recog07_freeze_rollout_io import SENSORS, SHAPES, VAL, raw_arrays, sha_array
from recog07_freeze_rollout_static import SOURCE, UPSTREAM
from tacmind_rollout import PREFIX, checksum, read, require

REGISTRY = "dfdcd1d8b82cf52f8e37b889a7c99699844cddf0b7ffd0f871637fda44941bc3"


def preflight(proof):
    require(proof["passed"] is True and proof["episode"] == VAL
            and [x["t"] for x in proof["requests"]] == [0, 4], "unverified Recog worker")
    for item in proof["requests"]:
        t = item["t"]
        rng = noise_seed(RECOG, VAL, t)
        require(item["indices"] == [max(t-1, 0), t] and item["noise_seed"] == rng
                and item["noise_equal"] is item["inputs_equal"] is item["native_close"] is True,
                "different deployment inputs, noise or predictions")
        check_evidence(item["evidence"], rng)
        expected, actual = (np.asarray(item[k], "f") for k in ("expected", "actual"))
        require(expected.shape == actual.shape == (16, 8) and np.isfinite(actual).all()
                and np.allclose(actual, expected, rtol=1e-5, atol=2e-5), "deployment tolerance")


def geometry(receipt, tr):
    record = receipt["layout"]
    require(tr["layout"] == record and record["scene"] == receipt["scene"]
            and record["group"] == receipt["group"] and tr["upstream"] == receipt["upstream"]
            and tr["upstream"]["upstream"] == UPSTREAM and tr["upstream"]["benchmark_sha256"] == SOURCE
            and tr["scenes_sha256"] == receipt["scenes_sha256"] == REGISTRY
            and tr["split_sha256"] == receipt["split_sha256"] == SPLIT, "wrong native scene registry")
    # The archived registry is available in a checkout. Scripts-only deployments use its pinned
    # digest and independently recover the permutation from the authored and measured world poses.
    catalog = SCRIPTS.parent / "docs/results/adaptive_20261229_013742/data/scenes.json"
    if catalog.is_file():
        require(checksum(catalog) == REGISTRY and record in read(catalog)["scenes"], "changed scene")
    slots = layout(xy(record["poses"]), [[.05, -.05], [.17, -.05], [.11, .08], [.04, -.24]])
    measured = compare_reset(record, tr["reset"])
    require(all(record[k] == slots[k] for k in ("slots", "permutation", "target_slot"))
            and measured == receipt["geometry"] and measured["matches"], "wrong target slot or reset")
    return measured


def trace(path, ids, receipt, report, row):
    n = row["steps"]
    terminal, entered, reset, tr = (read(path / f"{k}.json") for k in
                                    ("terminal", "reset_entered", "reset", "trace"))
    require(identity(terminal) == identity(entered) == identity(reset) == identity(tr) == ids
            and terminal["official_valid"] is entered["consumed"] is True
            and all(receipt[k] == row[k] == terminal[k] for k in ("steps", "success", "reason"))
            and all(tr[k] == v for k, v in reset.items()) and tr["steps"] == n
            and tr["goal"] == row["goal_status"] and tr["score"] == report["success_contract"]
            and tr["pre_reset"] is bool(row["terminated"] or row["truncated"]), "inconsistent terminal")
    require(tr["dt"] == .05 and tr["physics_dt"] == .01 and tr["decimation"] == 5
            and tr["alignment"]["matching_control_and_camera_episodes"] == 80
            and tuple(tr["joint_names"]) == JOINTS and tuple(tr["object_names"]) == OBJECTS[:3]
            and tuple(tr["scene_keys"]) == SCENE_KEYS and tr["quaternion"] == "wxyz"
            and tuple(Path(k).name for k in tr["filters"]) == OBJECTS[:3] and tr["destination"] == "bowl"
            and tr["shapes"] == {k: list(v) for k, v in SHAPES.items()}, "wrong recording contract")
    goals = read(path / "goals.json")
    z = arrays(path / "trajectory.npz", n)
    for name in ("joints", "velocity", "robot_base", "ee", "objects", "destination"):
        a = np.asarray(tr["reset"][name])
        require(a.shape == STATES[name] and np.isfinite(a).all(), "invalid reset " + name)
    view = aligned(z)
    trace_checks(view, tr, goals)
    check_commands(path, view, tr, row)
    clipping(path, z, row)
    return tr, goals, z, geometry(receipt, tr)


def plans(path, ids, z, raw):
    records = read(path / "requests.json")
    n = len(z["raw_targets"])
    ticks = range(0, n, PREFIX)
    with np.load(path / "plans.npz", allow_pickle=False) as f:
        book = dict(f)
    require(set(book) == {"t", "rng", "target", "latency_ms", "roundtrip_ms"}
            and len(records) == len(ticks) and book["t"].tolist() == list(ticks)
            and all(x.shape == (len(ticks),) for k, x in book.items() if k != "target")
            and book["target"].dtype == np.float32 and np.array_equal(book["target"], z["predicted_chunks"]),
            "wrong full DP plans or clock")
    for i, (t, r) in enumerate(zip(ticks, records)):
        ix = [max(0, t-1), t]
        rng = noise_seed(RECOG, ids["scene"], t)
        require(identity(r) == ids and r["t"] == t and r["time_s"] == t*.05
                and r["executed"] == min(PREFIX, n-t) and r["uses_touch"] is True
                and r["rgb_indices"] == r["touch_indices"] == ix and r["rng"] == book["rng"][i] == rng
                and r["prediction_sha256"] == sha_array(book["target"][i])
                and 0 <= r["latency_ms"] == book["latency_ms"][i] <= r["roundtrip_ms"]
                and r["roundtrip_ms"] == book["roundtrip_ms"][i] < float("inf"), "invalid DP request")
        data = dict(state=z["joints"][ix], **{k: raw[k][ix] for k in SENSORS})
        require(r["input_sha256"] == check_inputs(data, t), "wrong two-frame VT history")
        check_evidence(r["worker"], rng)
    return dict(zip(ticks, records))


def sensors(path, ids, row, tr, raw, movie):
    n = row["steps"]
    frames = read(path / "frames.json")
    require(len(frames) == n+1, "missing native boundary")
    touch = []
    for t, f in enumerate(frames):
        images = {k: raw[k][t] for k in SENSORS}
        require(f["scene_seed"] == ids["scene"] and f["sim_step"] == tr["first_counter"]+t
                and f["t"] == t and f["time_s"] == t*.05
                and f["request_t"] == (t//PREFIX*PREFIX if t < n else None)
                and f["sha256"] == {k: sha_array(x) for k, x in images.items()}, f"sensor mismatch at {t}")
        # Grayscale is an archived stage diagnostic only. The policy always sees RGB.
        touch.append(preprocess(images)[1])
        if movie:
            details = ["Target    horizontal", f'Slot    {tr["layout"]["target_slot"]}',
                       f'Layout    {tr["layout"]["permutation"]}']
            movie.frame(panel(list(images.values()), ids, t, n, row, details))
    return np.stack(touch), frames[0]["sha256"]


def inspect(path, ids, receipt, model, movie):
    preflight(model["preflight"])
    report = read(path / "results.json")
    row = official(report, ids)
    tr, goals, z, geo = trace(path, ids, receipt, report, row)
    raw = raw_arrays(path, row["steps"]+1)
    requests = plans(path, ids, z, raw)
    touch, first = sensors(path, ids, row, tr, raw, movie)
    result = stages(aligned(z), goals, ids["mode"], requests, touch)
    episode = result["episode"]
    episode.update(ids, **{k: row[k] for k in ("steps", "success", "reason", "terminated", "truncated")})
    result.update(reset=tr["reset"], initial=tr["initial"], geometry=geo,
                  first=dict(input=requests[0]["input_sha256"], raw=first, counter=tr["first_counter"]),
                  planning=dict(n=len(requests), window_ms=200, synchronous=True, prefix_start=1))
    result["checks"].update(frames=len(touch), verified_input_packets=len(requests), pixels_verified=True)
    return result, dict(target_slot=geo["target_slot"], permutation=geo["permutation"],
                        noise_seed0=requests[0]["rng"], target_lift_i=episode["target_lift_i"],
                        correct_lift=episode["correct_lift"], placement_den=episode["placement_den"],
                        sensor_index_sha256=receipt["sha256"]["frames.json"])
