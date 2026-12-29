"""Independent physical checks using the archived control traces, without sensor pixels."""
import hashlib
import json
from functools import lru_cache

import numpy as np

from .common import OLD, digest, encoded, group, hex_id, match, parent, require

CAPS = ["cap_smooth", "cap_horizontal", "cap_crosshatch"]
GOAL = CAPS.index("cap_horizontal")


def lift_time(z, steps):
    """First state of a three-state, loaded root lift of the target (frozen criterion)."""
    count = steps + 1
    arrays = {}
    for key, shape in (("objects", (count, 3, 13)), ("ee", (count, 7)),
                       ("gel_force_w", (count, 5, 2, 3, 3)), ("case_force_w", (count, 5, 2, 3, 3))):
        a = z[key]
        require(a.shape == shape and np.isfinite(a).all(), f"bad trajectory {key}")
        arrays[key] = a
    xyz = arrays["objects"][:, GOAL, :3].astype(float) * 1000
    tcp = arrays["ee"][:, :3] * 1000
    loaded = np.zeros(count, dtype=bool)
    for key in ("gel_force_w", "case_force_w"):
        loaded |= np.any(arrays[key][:, :, :, GOAL, :] != 0, axis=(1, 2, 3))
    loaded[0] = False
    held = loaded & (np.linalg.norm(xyz - tcp, axis=1) <= 60)
    raised = held & (xyz[:, 2] - xyz[0, 2] >= 15)
    at = np.flatnonzero(raised[:-2] & raised[1:-1] & raised[2:])
    return int(at[0]) if len(at) else None


def pose_hashes(state):
    """Exact joints and object/goal poses only, canonicalizing q and -q and signed zero."""
    result = {}
    for k, shape in (("joints", (9,)), ("objects", (3, 13)), ("destination", (13,))):
        a = np.array(state[k], dtype="<f8")
        require(a.shape == shape and np.isfinite(a).all(), f"bad reset {k}")
        if k != "joints":
            a = a[..., :7].reshape(-1, 7).copy()
            for pose in a:
                quat = pose[3:7]
                require(abs(np.linalg.norm(quat) - 1) < 1e-5, "invalid reset quaternion")
                if quat[np.argmax(abs(quat))] < 0:
                    quat *= -1
        a[a == 0] = 0
        result[k] = digest(a.tobytes())
    return result


def geometry(reset):
    match(reset, object_names=CAPS, destination="bowl", quaternion="wxyz", decimation=5,
          physics_dt=.01, dt=.05)
    values = {}
    for phase in ("reset", "initial"):
        for key, value in pose_hashes(reset[phase]).items():
            values[f"{phase}_{key}_sha256"] = value
    layout = reset["layout"]
    match(layout, scene=reset["scene"], group=group(reset["scene"]))
    positions = np.array([layout["poses"][k]["position"][:2] for k in (*CAPS, "bowl")])
    require(positions.shape == (4, 2) and np.isfinite(positions).all(), "nominal reset")
    measured = np.vstack((np.asarray(reset["reset"]["objects"])[:, :2], reset["reset"]["destination"][:2]))
    values.update(layout_sha256=digest(encoded(layout["poses"])),
                  reset_xy_sha256=digest(measured.astype("<f8").tobytes()),
                  reset_linf_m=float(np.max(abs(measured - positions))))
    return values


def noise_bytes(scene, t):
    import torch

    key = json.dumps([0, "recog/07", scene, t, "sample"]).encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    sample = torch.randn((16, 8), device="cpu", dtype=torch.float32, generator=rng)
    return sample.numpy().tobytes()


@lru_cache(maxsize=20 * 138)
def noise_sha(scene, t):
    return digest(noise_bytes(scene, t))


def verify_plans(requests, plans, trajectory, identity, steps):
    ticks = list(range(0, steps, 4))
    require(len(requests) == len(ticks) and np.array_equal(plans["t"], ticks), "planning clock")
    mode = identity["mode"]
    current = mode in ("V_CUR", "NF_CUR")
    for key, shape in (("target", (16, 8)), ("noise", (16, 8)), ("gates", (20, 16, 3))):
        a = plans[key]
        require(a.shape == (len(ticks), *shape) and a.dtype == np.float32 and np.isfinite(a).all(),
                f"invalid {key} plans")
    require(np.array_equal(plans["target"], trajectory["predicted_chunks"]), "actions vs plans")
    raw = plans["target"][:, :4].reshape(-1, 8)[:steps]
    require(np.array_equal(raw, trajectory["raw_targets"]), "executed action prefix")
    vision = parent(mode) == "V"
    gf, gq, gh = np.moveaxis(plans["gates"], -1, 0)
    require((gf == -1).all(), "unexpected direct gate")
    require((gq == -1).all() if vision else ((gq >= 0) & (gq <= 1)).all(), "query gate")
    require(((gh >= 0) & (gh <= 1)).all(), "history gate")
    joints = trajectory["joints"]
    for j, (t, r) in enumerate(zip(ticks, requests)):
        past = [max(0, k) for k in range(t - 31, t, 2)]
        touch = [max(0, k) for k in range(t - 31, t + 1)]
        match(r, **identity, t=t, executed=min(4, steps - t), length=min(t, 31),
              group=group(identity["scene"]), time_s=t * .05,
              rgb_indices=[t] * 17 if current else past + [t],
              current_indices=[t] * 4, history_source_indices=[t] * 4 if current else past,
              uses_touch=not vision, noise_sha256=noise_sha(identity["scene"], t),
              prediction_sha256=digest(plans["target"][j].tobytes()),
              gates_sha256=digest(plans["gates"][j].tobytes()))
        require(digest(plans["noise"][j].tobytes()) == r["noise_sha256"], "noise bytes")
        if r["uses_touch"]:
            match(r, touch_indices=touch)
        match(r["input_sha256"], state=digest(joints[t].tobytes()),
              length=digest(np.int64(min(t, 31)).tobytes()))
        if mode not in OLD:
            match(r, parent_mode=parent(mode), ablation_id=mode,
                  noise_key=[0, "recog/07", identity["scene"], t, "sample"],
                  wire_rgb_indices=[t] if current else past + [t],
                  wire_touch_indices=[] if vision else touch)
            wire = r["wire_sha256"]
            fields = {"length", "state", "rgb"} if vision else {"length", "state", "rgb", "touch"}
            require(wire.keys() == fields, "wrong wire inputs")
            # Current sends one RGB pair. Its expanded array has a different byte digest.
            for name in fields:
                value = hex_id(r["input_sha256"][name])
                if current and name == "rgb":
                    hex_id(wire[name])
                else:
                    match(wire, **{name: value})
    return dict(requests=len(ticks), first_noise_sha256=requests[0]["noise_sha256"],
                first_rgb_sha256=hex_id(requests[0]["input_sha256"]["rgb"]))
