"""CPU verification of the official GSmini outcome, replay clock and all four native streams."""
from __future__ import annotations

import hashlib
import json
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
from recog07_freeze_report_events import CAPS, TARGET, states_with_load
from recog07_freeze_report_trace import arrays, clipping, preprocess, trace_checks
from recog07_freeze_rollout_archive import JOINTS, SCENE_KEYS, STATES, check_commands
from recog07_freeze_rollout_io import SENSORS, SHAPES, VAL, raw_arrays, sha_array
from recog07_freeze_rollout_static import SOURCE, UPSTREAM
from tacmind_rollout import PREFIX, checksum, read, require
from timeline_recog_audit import lift_masks
from timeline_recog_events import first

REGISTRY = "dfdcd1d8b82cf52f8e37b889a7c99699844cddf0b7ffd0f871637fda44941bc3"

# Canonical JSON of the unchanged native success_contract in all 55 archived single-scene VT reports.
SUCCESS_CONTRACT = "540468c665a1f4f8b61afe7a247a16d5d925e80c66e915a2aed2c843740e2cb1"


def native_checks(report, row):
    contract = json.dumps(report["success_contract"], sort_keys=True, allow_nan=False).encode()
    require(hashlib.sha256(contract).hexdigest() == SUCCESS_CONTRACT
            and report["success_timing"] == "first_satisfied_control_step"
            and report["development_only"] is True and report["catalog_max_steps"] == 552
            and report["video_mode"] == "none" and report["max_simulation_seconds"] == 552*.05
            and report["completed_episode_success_rate"] == report["success_rate"] == int(row["success"])
            and row["simulation_seconds"] == row["steps"]*.05 and row["perturbation"]["kinds"] == []
            and row["perturbation"]["object_scale"] == 1.0
            and type(row["terminated"]) is type(row["truncated"]) is bool, "wrong native score contract")
    if row["success"]:
        goal = row["goal_status"]
        require(goal["target_released"] is True and 0 <= goal["distance_error_m"] <= .018
                and goal["center_below_rim_m"] >= 0 and goal["stable_duration_s"] == .5
                and 0 <= goal["peak_position_drift_m"] <= .005
                and 0 <= goal["peak_orientation_drift_rad"] <= .1, "incomplete native success window")


def lift_evidence(z, goals, episode):
    """Use the historical loaded-root criterion, independent of final placement and policy mode."""
    j = CAPS.index(TARGET)
    loaded = states_with_load(z)[:, j]
    root = z["objects"][:, j]
    tcp_mm = z["ee"][:, :3]*1000
    hit, bottom = lift_masks(root, tcp_mm, loaded)
    i = first(hit, 3)
    lifted = int(i is not None)
    success = goals[-1]["success"]
    require(episode["target_lift_i"] == i and episode["target_bottom_lift_i"] == first(bottom, 3)
            and episode["correct_lift"] == episode["placement_den"] == lifted
            and episode["correct_lift_without_success"] == int(lifted and not success)
            and episode["placement"] == (int(success) if lifted else None), "wrong lift or placement denominator")
    # Keep the exact three boundary indices and evidence. No extrapolation from the final pose.
    window = []
    if i is not None:
        xyz = root[:, :3].astype(float)*1000
        for t in range(i, i+3):
            contacts = {name: np.flatnonzero((z[name][t, :, :, j] != 0).any((1, 2))).tolist()
                        for name in ("gel_force_w", "case_force_w")}
            window.append(dict(boundary=t, rise_mm=xyz[t, 2]-xyz[0, 2],
                               distance_mm=float(np.linalg.norm(xyz[t]-tcp_mm[t])), substeps=contacts))
    return dict(target=TARGET, initial_boundary=0, first_i=i, confirmed_i=i+2 if i is not None else None,
                consecutive_boundaries=3, min_root_rise_mm=15, max_tcp_distance_mm=60, window=window)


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
            and tr["alignment"] == row["recording_alignment"]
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
    clip = row["action_clipping"]
    delta = abs(z["raw_targets"]-z["applied_targets"])
    require(clip["max_arm_excess_rad"] == float(delta[:, :7].max())
            and clip["max_gripper_excess"] == float(delta[:, 7].max()), "wrong clipping magnitude")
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


def journal(path, tr, z, goals, requests):
    """Cross-check the passive observer's append-only records, including pre-reset snapshots."""
    frames = read(path / "frames.json")
    n = len(goals)
    require(len(frames) == n+1, "missing boundary in frame index")
    with (path / "events.jsonl").open("rb") as stream:
        def take(kind, t):
            data = json.loads(stream.readline())
            require(data["kind"] == kind and data["t"] == t, f"wrong event {kind} at {t}")
            return data

        init = take("initialized", 0)["metadata"]
        require(init["reset"] == tr["reset"] and init["score"] == tr["score"]
                and all(tr[k] == v for k, v in init.items()), "changed initialization in journal")
        for t in range(n+1):
            boundary = take("boundary", t)
            state = {k: z[k][t].tolist() for k in STATES if k != "time"}
            if t:
                state.update({k: z[k][t-1].tolist() for k in ("arm_processed", "finger_processed")})
            frame = {k: frames[t][k] for k in ("t", "time_s", "sim_step", "sha256")}
            require(boundary["state"] == state and boundary["frame"] == frame
                    and boundary["pre_reset"] is (t == n and tr["pre_reset"]), f"wrong boundary {t}")
            if t:
                require(take("goal", t)["goal"] == goals[t-1], f"wrong goal at {t}")
            if t == n:
                break
            if t % PREFIX == 0:
                item = take("prediction", t)
                # At issuance the prefix has zero executed commands. Recording increments it after each goal.
                require(item["request"] == dict(requests[t], executed=0)
                        and item["chunk"] == z["predicted_chunks"][t//PREFIX].tolist(),
                        f"changed prediction at {t}")
            command = [z[k][t].tolist() for k in ("raw_targets", "applied_targets", "controller_command")]
            require(take("command", t)["raw_applied_controller"] == command, f"wrong control at {t}")
        require(not stream.read(1), "extra events after terminal")
    return 2+3*n+len(requests)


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


def inspect(path, ids, receipt, model, movie, *, pixels=None):
    preflight(model["preflight"])
    report = read(path / "results.json")
    row = official(report, ids)
    native_checks(report, row)
    tr, goals, z, geo = trace(path, ids, receipt, report, row)
    raw = raw_arrays(pixels if pixels is not None else path, row["steps"]+1)
    requests = plans(path, ids, z, raw)
    event_count = journal(path, tr, z, goals, requests)
    touch, first = sensors(path, ids, row, tr, raw, movie)
    result = stages(aligned(z), goals, ids["mode"], requests, touch)
    episode = result["episode"]
    episode.update(ids, **{k: row[k] for k in ("steps", "success", "reason", "terminated", "truncated")})
    lift = lift_evidence(z, goals, episode)
    result.update(reset=tr["reset"], initial=tr["initial"], geometry=geo, lift=lift,
                  first=dict(input=requests[0]["input_sha256"], raw=first, counter=tr["first_counter"]),
                  planning=dict(n=len(requests), window_ms=200, synchronous=True, prefix_start=1))
    mismatches = result["checks"]["official_recheck_disagreements"]
    # Keep the native verdict in the summary even if the independent geometry needs review.
    result["checks"].update(frames=len(touch), verified_input_packets=len(requests), pixels_verified=True,
                            verified_events=event_count, terminal_before_reset=tr["pre_reset"],
                            success_contract_sha256=SUCCESS_CONTRACT, official_recomputed=not any(mismatches.values()))
    return result, dict(target_slot=geo["target_slot"], permutation=geo["permutation"],
                        noise_seed0=requests[0]["rng"], target_lift_i=episode["target_lift_i"],
                        correct_lift=episode["correct_lift"], target_lift_confirm_i=lift["confirmed_i"],
                        correct_lift_without_success=episode["correct_lift_without_success"],
                        placement_den=episode["placement_den"], placement=episode["placement"],
                        official_recheck_disagreements=mismatches,
                        sensor_index_sha256=receipt["sha256"]["frames.json"])
