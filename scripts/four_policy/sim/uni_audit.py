"""Recompute the official clean51 pose gates, clocks, controller readback and encoder inputs."""
from __future__ import annotations

from zipfile import ZipFile

import numpy as np

from audit_univtac_vt import CHANNELS, decode, distance_text, load
from eval_univtac_vt import OFFICIAL_DIGESTS
from four_policy.sim.audit import identity, panel
from four_policy.sim.contract import UNI, noise_seed
from report_univtac import assess
from tacmind_rollout import checksum, read, require
from uni_eval_protocol import CLEAN51, OFFICIAL
from univtac_data import EXEC, REV
from univtac_vt_data import RECIPE, executed, resize, scale, start
from univtac_vt_protocol import check_reply, indices, unpack


def check_terminal(result, ok):
    n, success, reason = (result[k] for k in ("steps", "success", "reason"))
    require(0 < n <= 300 and len(ok) == n+1 and not ok[:-1].any() and bool(ok[-1]) is success
            and ((success and reason == "success") or
                 (not success and (reason == "early_stop" or (reason == "step_limit" and n == 300)))),
            "wrong official verdict")


def trace(path, result):
    n, arm = result["steps"], result["policy"].removesuffix("_tactile")
    require(result["task"] == UNI and result["clock_hz"] == 60 and result["physical_hz"] == 120
            and result["max_steps"] == 300 and result["force"] is False and 0 < n <= 300
            and result["replans"] == (n+7)//8 and result["prefix_start"] == start(arm)
            and result["contact_initialization"] == "official pre_move", "non-native trial")
    ctrl = read(path / "controller.json")
    require(ctrl["result"] == checksum(path / "result.json")
            and ctrl["file"] == checksum(path / "controller.npz"), "controller receipt")
    z, pd = load(path / "trajectory.npz"), load(path / "controller.npz")
    reset = read(path / "reset.json")
    for k, shape in (("q", (9,)), ("ee", (7,)), ("item", (7,)), ("green", (7,)), ("orange", (7,)),
                     ("physical", ()), ("success", ())):
        require(z[k].shape == (n+1, *shape) and np.isfinite(z[k]).all(), "invalid " + k)
        np.testing.assert_array_equal(z[k][0], reset[k])
    np.testing.assert_array_equal(z["physical"], pd["physics"])
    np.testing.assert_array_equal(np.diff(z["physical"]), np.full(n, 2))
    np.testing.assert_array_equal(z["time"], np.arange(n+1)/60)
    require(z["predicted"].shape == ((n+7)//8, 16, 8) and z["target"].shape == (n, 8)
            and np.isfinite(z["predicted"]).all(), "prediction clock")
    np.testing.assert_array_equal(z["target"], executed(z["predicted"], arm).reshape(-1, 8)[:n])
    issued = z["target"][:, [0, 1, 2, 3, 4, 5, 6, 7, 7]]
    joints = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
    require(pd["joint_names"].tolist() == joints and pd["press_mm"].shape == (n+1, 2),
            "wrong controller order or clock")
    for name in ("receiver", "sim_buffer", "adopted", "velocity_target", "stiffness", "damping", "velocity"):
        require(pd[name].shape == (n+1, 9) and np.isfinite(pd[name]).all(), "bad readback " + name)
    delta = abs(pd["adopted"][1:]-issued)
    np.testing.assert_array_equal([delta[:, :7].max(), delta[:, 7:].max()], [ctrl["arm_rad"], ctrl["finger_m"]])
    goal = result["goal"]
    require(reset["choice"] == result["choice"] in ("rough", "plain")
            and goal == ("orange" if reset["choice"] == "rough" else "green"), "wrong pad")
    other = "orange" if goal == "green" else "green"
    ok, metrics, distance = assess(z["item"], z[goal][0], z[other][0])
    np.testing.assert_array_equal(ok, z["success"])
    check_terminal(result, ok)
    native = read(path / "native/metadata.json")[str(result["scene"])]
    require(native["result"] == ("success" if result["success"] else "failed")
            and native["cost_physics_step"] == pd["physics"][-1], "wrong native metadata or last tick")
    metrics.update(tracking_mae_mrad=float(np.mean(abs(z["q"][1:, :7]-issued[:, :7]))*1000))
    return z, reset, ctrl, metrics, distance


def request(path, case, result, t, z, history, stats, digest):
    require(checksum(path) == digest, "worker request hash mismatch")
    packet = load(path)
    d = {k: packet[k] for k in ("raw", "images", "key")}
    response = {k: v for k, v in packet.items() if k not in ("raw", "images", "worker_ms", "normalized_touch")}
    full, _, markers = check_reply(d, response, case, t, result["checkpoint"])
    arm = result["policy"].removesuffix("_tactile")
    ix = indices(arm, t)
    np.testing.assert_array_equal(full, z["predicted"][t//EXEC])
    np.testing.assert_array_equal(markers, packet["normalized_touch"])
    np.testing.assert_array_equal(d["raw"], z["q"][ix, :8])
    np.testing.assert_array_equal(d["images"], np.stack([history[i] for i in ix]))
    for k in ("compute_ms", "worker_ms"):
        require(float(packet[k]) == z[k][t//EXEC] and 0 < float(packet[k]) < float("inf"), "request timing")

    def normalized(k, x):
        stat = stats["observation." + k]
        return (x-np.asarray(stat["mean"], "f")) / (np.asarray(stat["std"], "f")+np.float32(1e-8))

    np.testing.assert_allclose(packet["normalized_state"], normalized("state", scale(d["raw"])),
                               rtol=1e-6, atol=1e-6)
    actual = unpack(d["images"], packet["lut"])
    for i, view in enumerate(RECIPE["image_order"]):
        scaled = np.moveaxis(d["images"][:, i], -1, 1).astype("f") / 255
        np.testing.assert_allclose(actual[:, i], normalized("images."+view, scaled), rtol=1e-6, atol=1e-6)
    return dict(t=t, executed=min(EXEC, result["steps"]-t), rgb_indices=ix, touch_indices=ix,
                rng=int(packet["rng"]), request_sha256=digest)


def sensors(path, ids, result, stats, z, distance, movie):
    n = result["steps"]
    case = f'{result["scene"]}_{result["policy"]}'
    book = read(path / "requests.json")
    require(set(book) == {f"{t:04d}.npz" for t in range(0, n, EXEC)} ==
            {p.name for p in (path / "requests").iterdir()}, "incomplete requests")
    history, clock = {}, []
    with ZipFile(path / "rgb.zip") as archive:
        names = archive.namelist()
        expected = {f"{t:04d}/{k}.png" for k in CHANNELS for t in range(n+1)}
        require(len(names) == len(expected) and set(names) == expected, "wrong PNG inventory")
        for t in range(n+1):
            frames = decode(archive, t)
            history[t] = resize(frames)
            history.pop(t-2, None)
            if t < n and t % EXEC == 0:
                name = f"{t:04d}.npz"
                clock.append(request(path / "requests" / name, case, result, t, z, history, stats, book[name]))
            if movie:
                detail = [f'Surface    {result["choice"]}', f'Goal pad    {result["goal"]}',
                          distance_text(distance[t])]
                movie.frame(panel(frames, ids, t, n, result, detail))
    return clock


def inspect(path, ids, receipt, model, movie):
    result, claim, terminal = (read(path / f"{k}.json") for k in ("result", "claimed", "terminal"))
    require(identity(claim) == identity(terminal) == identity(result) == ids and claim["upstream"] == REV
            and claim["config"] == CLEAN51 and claim["recipe"] == RECIPE and claim["no_retry"] is True
            and all(claim["simulator"][k] == v for k, v in zip(OFFICIAL, OFFICIAL_DIGESTS, strict=True))
            and result["policy"] == ids["method"]+"_tactile" and result["checkpoint"] == ids["checkpoint_sha256"]
            and all(result[k] == terminal[k] == receipt[k] for k in ("success", "steps", "reason"))
            and all(result[k] == receipt[k] for k in ("choice", "goal")), "inconsistent U1 identity")
    expected = {"trajectory.npz", "rgb.zip", "requests.json", "reset.json", "claimed.json",
                "request_clock.json", "terminal.json"}
    require(result["files"] == {k: receipt["sha256"][k] for k in expected}, "U1 files")
    proof = model["preflight"]
    require(proof["passed"] is True and proof["task"] == UNI and proof["method"] == ids["method"]
            and proof["weights_sha256"] == ids["checkpoint_sha256"] and proof["train_seed"] == ids["seed"]
            and [(r["episode"], r["t"]) for r in proof["checks"]] == [(83, 0), (83, 1), (83, 8)]
            and all(r["rng"] == noise_seed(UNI, 83, r["t"]) and r["prefix"]["passed"] and r["full"]["passed"]
                    for r in proof["checks"]), "invalid worker preflight")
    z, reset, controller, metrics, distance = trace(path, result)
    clock = sensors(path, ids, result, model["stats"], z, distance, movie)
    require(clock == read(path / "request_clock.json"), "U1 request clock mismatch")
    aux = dict(choice=result["choice"], goal=result["goal"],
               noise_seed0=clock[0]["rng"] if ids["method"] == "diffusion" else None)
    episode = dict(ids, **aux, **metrics, **{k: result[k] for k in ("steps", "success", "reason")})
    return dict(episode=episode, reset=reset, controller=controller,
                checks=dict(official_recomputed=True, pixels_verified=True, verified_input_packets=len(clock))), aux
