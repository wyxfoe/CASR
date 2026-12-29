"""Physical checks from native state arrays and the independent event journal."""
from contextlib import ExitStack

import numpy as np

from scripts.paper_nf.F.native import CAPS, check_trace, tac_states

from ..identity import TASK, digest, require, sha
from .common import hex_id, match, parse_json, present, read

CAMERAS = ("agentview", "wristview")
STREAMS = (*CAMERAS, "gsmini_left", "gsmini_right")
STATES = dict(joints=(9,), velocity=(9,), robot_base=(13,), ee=(7,), objects=(3, 13), destination=(13,),
              sim_step=(), actual_opening_m=(), gel_force_w=(5, 2, 3, 3), case_force_w=(5, 2, 3, 3),
              gel_net_w=(5, 2, 3), case_net_w=(5, 2, 3))
ACTIONS = dict(arm_processed=(7,), finger_processed=(2,), raw_targets=(8,),
               applied_targets=(8,), controller_command=(8,), success=())


def pose_hashes(state):
    """Use quaternions up to sign, raw joint angles and pose components without velocities."""
    result = {}
    for k in ("joints", "objects", "destination"):
        data = np.array(state[k], dtype="<f8")
        require(data.shape == STATES[k] and np.isfinite(data).all(), f"pose {k}")
        if k != "joints":
            data = data[..., :7].reshape(-1, 7).copy()
            for pose in data:
                q = pose[3:]
                require(abs(np.linalg.norm(q) - 1) < 1e-5, "invalid quaternion")
                if q[np.argmax(abs(q))] < 0:
                    q *= -1
        data[data == 0] = 0
        result[k] = sha(data.tobytes())
    return result


def geometry(reset, layout, recorded):
    match(reset, layout=layout, object_names=CAPS, destination="bowl", quaternion="wxyz",
          dt=.05, physics_dt=.01, decimation=5)
    expected = np.array([layout["poses"][k]["position"][:2] for k in (*CAPS, "bowl")])
    initial = reset["reset"]
    measured = np.vstack((np.asarray(initial["objects"])[:, :2], initial["destination"][:2]))
    error = float(np.max(np.abs(expected - measured)))
    match(recorded, target_slot=layout["target_slot"], permutation=layout["permutation"],
          reset_xy_m=measured.tolist(), matches=error <= .0001)
    require(abs(recorded["reset_linf_m"] - error) < 1e-14, "nominal layout distance")
    out = dict(layout_sha256=digest(layout["poses"]), reset_linf_m=error, target_slot=layout["target_slot"])
    for when in ("initial", "reset"):
        for k, h in pose_hashes(reset[when]).items():
            out[f"{when}_{k}_sha256"] = h
    return out


def arrays(path, count):
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate trajectory array")
        data = dict(z)
    for n, fields in ((count+1, dict(STATES, time=())), (count, ACTIONS),
                      ((count+3)//4, dict(predicted_chunks=(16, 8)))):
        for k, shape in fields.items():
            dtype = {"sim_step": np.int64, "time": np.float64, "success": np.bool_}.get(k, np.float32)
            a = data[k]
            require(a.shape == (n, *shape) and a.dtype == dtype and np.isfinite(a).all(), f"trajectory {k}")
    return data


def commands(folder, z, tr, end):
    raw, applied, control = (z[k] for k in ("raw_targets", "applied_targets", "controller_command"))
    contract = tr["contract"]["joint_action"]
    match(contract, arm_position_limits=tr["arm_limits"])
    limits = np.array(tr["arm_limits"] + [[-1, 1]], dtype=np.float32)
    require(limits.shape == (8, 2) and np.array_equal(np.clip(raw, *limits.T), applied), "clipped commands")
    decoded = control[:, :7]*np.float32(contract["arm_scale"]) + np.float32(contract["arm_offset"])
    require(np.array_equal(control[:, 7], applied[:, 7]) and
            all(np.allclose(q, applied[:, :7], rtol=0, atol=3e-6) for q in (decoded, z["arm_processed"])),
            "arm controller units")
    hand = tr["contract"]["gripper_action"]
    low, high = np.float32(hand["closed"]), np.float32(hand["open"])
    fingers = low + .5*(applied[:, 7:]+1)*(high-low)
    require(np.allclose(fingers, z["finger_processed"], rtol=0, atol=1e-7), "gripper units")
    changed = raw != applied
    idx = np.flatnonzero(changed.any(axis=1))
    match(end["action_clipping"], clipped_steps=len(idx), arm_steps=int(changed[:, :7].any(1).sum()),
          gripper_steps=int(changed[:, 7].sum()))
    if idx.size:
        with np.load(folder / f"seed{end['seed']:05d}_clipped_actions.npz", allow_pickle=False) as x:
            require(np.array_equal(x["steps"], idx + 1) and all(
                np.array_equal(x[k], z[k][idx]) for k in ("raw_targets", "applied_targets")), "clip log")


def journal(path, z, reset, frames, goals, requests):
    """A prediction is journaled before execution. The final request records its realized length."""
    with path.open("rb") as f:
        def event(kind, t):
            line = parse_json(f.readline())
            require(line["kind"] == kind and type(line["t"]) is int and line["t"] == t,
                    f"event order {kind} {t}")
            return line

        meta = event("initialized", 0)["metadata"]
        require(meta == {k: v for k, v in reset.items() if k not in ("first_counter", "initial", "arm_limits")},
                "initial journal metadata")
        for t, frame in enumerate(frames):
            boundary = event("boundary", t)
            require(boundary["frame"] == {k: v for k, v in frame.items() if k not in ("scene_seed", "request_t")},
                    "frame journal")
            state = {k: z[k][t].tolist() for k in STATES}
            if t:
                state.update({k: z[k][t-1].tolist() for k in ("arm_processed", "finger_processed")})
            require(state == boundary["state"], "state journal")
            if t:
                require(event("goal", t)["goal"] == goals[t-1], "goal journal")
            if t == len(goals):
                break
            if t % 4 == 0:
                block = event("prediction", t)
                require(block["chunk"] == z["predicted_chunks"][t//4].tolist()
                        and block["request"] == dict(requests[t//4], executed=0), "prediction journal")
            require(event("command", t)["raw_applied_controller"] == [
                z[k][t].tolist() for k in ("raw_targets", "applied_targets", "controller_command")],
                "command journal")
        require(not f.read(), "extra journal event")


def frame_index(frames, tr, scene, n):
    require(len(frames) == n+1, "frame count")
    for t, frame in enumerate(frames):
        require(frame["scene_seed"] == scene and frame["t"] == t and frame["sim_step"] == tr["first_counter"]+t
                and abs(frame["time_s"]-t/20) < 1e-10 and frame["request_t"] == (None if t == n else t//4*4)
                and set(frame["sha256"]) == set(STREAMS), "frame alignment")
        for h in frame["sha256"].values():
            hex_id(h)
    return sha(b"".join(bytes.fromhex(frames[0]["sha256"][k]) for k in CAMERAS))


def physical(folder, end, receipt, requests, report, identity):
    n = end["steps"]
    tr, reset, entered, goals, frames = [read(folder / f"{name}.json") for name in
                                        ("trace", "reset", "reset_entered", "goals", "frames")]
    for doc in (tr, reset):
        match(doc, **identity, train_seed=receipt["seed"], scene_seed=receipt["scene"], group=receipt["group"],
              **{k: receipt[k] for k in ("layout", "upstream", "scenes_sha256", "code_sha256", "dispatched")})
    match(entered, consumed=True, train_seed=receipt["seed"], scene_seed=receipt["scene"],
          **{k: v for k, v in identity.items() if k in entered or k in ("mode", "seed", "scene", "checkpoint_sha256")})
    require(all(tr[k] == v for k, v in reset.items()), "changed reset metadata")
    match(tr, steps=n, score=report["success_contract"], goal=end["goal_status"],
          pre_reset=end["terminated"] or end["truncated"])
    poses = geometry(reset, receipt["layout"], receipt["geometry"])
    first_cameras = frame_index(frames, tr, end["seed"], n)
    z = arrays(folder / "trajectory.npz", n)
    check_trace(z, n, end["success"], TASK)
    require(np.array_equal(z["time"], np.arange(n+1)*.05) and z["sim_step"][0] == tr["first_counter"],
            "control ticks")
    require(len(goals) == n and goals[-1] == end["goal_status"] and all(g["success"] is False for g in goals[:-1])
            and goals[-1]["success"] is end["success"], "native goals")
    for k in ("joints", "objects", "destination", "ee", "velocity", "robot_base"):
        require(np.array_equal(z[k][0], reset["initial"][k]), f"observed initial {k}")
    commands(folder, z, tr, end)
    journal(folder / "events.jsonl", z, reset, frames, goals, requests)
    lift = tac_states(z, goals)
    times = {k: next((i for i, g in enumerate(goals, 1) if test(g)), None)
             for k, test in (("geometry_i", lambda g: "target_released" in g),
                             ("released_i", lambda g: g.get("target_released")),
                             ("stable_i", lambda g: g["success"]))}
    values = dict(**times, target_lift_i=lift, correct_lift=int(lift is not None),
                  correct_lift_without_success=int(lift is not None and not end["success"]),
                  placement=None if lift is None else int(end["success"] and n >= lift+2))
    return z, frames, dict(**values, **poses, first_cameras_sha256=first_cameras)


def pixels(folder, frames, requests):
    """Verify any native RGB still on disk, independently of score.json or the display movie."""
    import cv2

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    # Keep a bounded ring. Every planned frame must be in the last 32 observations.
    ring, pads = {}, []
    with ExitStack() as stack:
        files = {}
        for k in STREAMS:
            path = folder / "raw" / (k+".rgb")
            if present(path):
                files[k] = stack.enter_context(path.open("rb"))
        for i, frame in enumerate(frames):
            converted = {}
            for k, stream in files.items():
                shape = (448, 448, 3) if k in CAMERAS else (240, 320, 3)
                n = int(np.prod(shape))
                payload = stream.read(n)
                require(len(payload) == n and sha(payload) == frame["sha256"][k], "raw frame hash")
                array = np.frombuffer(payload, dtype=np.uint8).reshape(shape)
                if k in CAMERAS:
                    image = cv2.resize(array, (256, 256), interpolation=cv2.INTER_AREA)
                else:
                    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
                    image = cv2.resize(gray, (16, 28), interpolation=cv2.INTER_AREA)
                converted[k] = image.tobytes()
            if set(STREAMS[2:]) <= converted.keys():
                pads.append(b"".join(converted[k] for k in STREAMS[2:]))
            ring[i] = converted
            ring.pop(i-32, None)
            if i == len(frames)-1 or i % 4:
                continue
            request = requests[i//4]
            for name, streams in (("rgb", CAMERAS), ("touch", STREAMS[2:])):
                if not set(streams) <= files.keys():
                    continue
                for prefix in ("", "wire_"):
                    ticks = request.get(prefix+name+"_indices")
                    if ticks:
                        value = sha(b"".join(ring[t][k] for t in ticks for k in streams))
                        source = request["wire_sha256" if prefix else "input_sha256"]
                        match(source, **{name: value})
        require(not any(stream.read(1) for stream in files.values()), "trailing RGB bytes")
    if pads:
        return np.frombuffer(b"".join(pads), dtype=np.uint8).reshape(len(frames), 2, 28, 16)
