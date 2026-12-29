"""Verify original external weights and training-only normalizers without importing a policy."""
from __future__ import annotations

import os

import numpy as np
from safetensors import safe_open

from adaptive_tac_scenes import NATIVE_TASK
from paper_nf.A.contract import MODE, SPLIT, folder, model_record
from paper_nf.A.legacy import BENCH, DEV, RUNS, rows
from recog07_freeze_report_scale import manifest
from scripts import report_vt_baselines_uni as uni
from scripts.report_vt_baselines_common import audit_training, digest, match_orders, moments, verify
from tacmind_rollout import checksum, read, require

VT = "vt_baselines_20261228_173154"


def training(root):
    """Load only the two numeric fields on the pinned 80 training recordings."""
    import h5py

    base = root.resolve() / "hdf5" / NATIVE_TASK
    spec, records = manifest(base)
    xs, ys = [], []
    # Use the collection's existing compression filter for these read-only opens.
    index = h5py.h5pl.size()
    h5py.h5pl.append(os.fsencode(root / "deps/hdf5plugin/plugins"))
    try:
        for r in records:
            name = f'episodes/recog7_seed{r["seed"]}.hdf5'
            path = base / name
            require(r["file"] == name and path.resolve() == path and path.stat().st_size == r["bytes"],
                    "changed training source")
            with h5py.File(path, "r") as f:
                demo = f["data/demo_0"]
                x, y = demo["obs/joint_pos"][:], demo["actions"][:]
                require(demo.attrs["seed"] == r["seed"] and x.shape == (r["frames"], 9)
                        and y.shape == (len(x), 8) and x.dtype == y.dtype == np.float32
                        and np.isfinite(x).all() and np.isfinite(y).all(), "bad joint/action data")
            y[:, :7] = y[:, :7]*np.float32(spec["arm_scale"]) + np.float32(spec["arm_offset"])
            xs.append(x)
            ys.append(y)
    finally:
        h5py.h5pl.remove(index)
    require(len(xs) == 80 and sum(map(len, xs)) == 22133, "wrong training support")
    return dict(zip(("observation.state", "action"), map(np.concatenate, (xs, ys))))


def stats(data, native):
    result = {}
    for key, x in data.items():
        a = x if native else x.astype("d")
        result[key] = dict(mean=a.mean(0).astype("f"), std=np.maximum(a.std(0), .01 if native else 1e-6).astype("f"))
    return result


def native_weights(path, expected):
    with np.load(path / "normalization.npz", allow_pickle=False) as f:
        for k, values in expected.items():
            for op, value in values.items():
                np.testing.assert_array_equal(f[k.split(".")[-1]+"_"+op], value)
    with safe_open(path / "model.safetensors", framework="np") as f:
        require({"vision_input_proj.weight", "tactile_input_proj.weight"} <= set(f.keys())
                and {"backbones.0.0.body.conv1.weight", "backbones.1.backbone.conv1.weight"} <= set(f.keys()),
                "missing native vision/touch weights")


def lerobot_weights(path, m, expected, vt):
    config = read(path / "config.json")
    dp, u1 = m["policy"] == "diffusion", m["task"] == uni.TASK
    views = ("front", "wrist", "left", "right") if vt else ("agentview", "wristview")
    edge = 256 if u1 else 448
    inputs = {"observation.images."+k: [3, edge, edge] for k in views}
    inputs["observation.state"] = [8 if u1 else 9]
    require(config["type"] == m["policy"] and config["n_obs_steps"] == 1+dp
            and config["n_action_steps"] == (8 if u1 else 4) and m["config"]["action_offset"] == int(u1)
            and {k: v["shape"] for k, v in config["input_features"].items()} == inputs
            and config["output_features"]["action"]["shape"] == [8], "wrong input or action contract")
    if dp:
        require(config["horizon"] == 16 and config["noise_scheduler_type"] == "DDIM"
                and config["num_train_timesteps"] == 100 and config["num_inference_steps"] == 20
                and config["clip_sample"] is False and m["config"]["ema"], "wrong diffusion sampler")
    else:
        require(config["temporal_ensemble_coeff"] is None and config["chunk_size"] == 16
                and m["config"]["sampling"] == "zero latent", "wrong ACT sampler")
    with safe_open(path / "model.safetensors", framework="np") as f:
        for k, ref in (("normalize_inputs.buffer_observation_state", expected["observation.state"]),
                       ("normalize_targets.buffer_action", expected["action"]),
                       ("unnormalize_outputs.buffer_action", expected["action"])):
            for op, value in ref.items():
                np.testing.assert_allclose(f.get_tensor(k+"."+op), value, rtol=2e-7, atol=1e-8)
        for view in views:
            prefix = "normalize_inputs.buffer_observation_images_"+view
            for op, ref in (("mean", [.485, .456, .406]), ("std", [.229, .224, .225])):
                np.testing.assert_array_equal(f.get_tensor(prefix+"."+op).ravel(), np.array(ref, "f"))
        if vt and not dp:
            require(all(any(k.startswith("model.backbone."+v+".") for k in f.keys())
                        for v in ("rgb", "left", "right")), "missing U1 tactile backbones")


def describe(runs, path, m, method, config_hash, split):
    u1, dp, vt = m["task"] == uni.TASK, method.startswith("DP"), method.endswith("Tactile")
    receipt = read(path / "completed.json")
    files = receipt["sha256"]
    return dict(task="grasp_classify" if u1 else "recog07", method=method, cohort="VT" if vt else "RGB",
                seed=m["seed"], uses_touch=int(vt), train=m["train"], val=m["val"], steps=8000, batch=128,
                params=m["params"], state_dim=8 if u1 else 9, observations=1+dp, streams=4 if vt else 2,
                input_edge=448 if not u1 and not vt else 256, tactile_imagenet=int(u1) if vt else None,
                stats_floor=.01 if vt and not u1 else 1e-6, horizon=16, prefix_start=int(dp),
                prefix_length=8 if u1 else 4, control_hz=60 if u1 else 20, physics_hz=120 if u1 else 100,
                label_first_offset=int(u1)-int(dp), sampling=m["config"].get("sampling", "zero latent"),
                train_revision=m["git"], adapter_or_lerobot=m.get("adapter", m.get("lerobot")),
                path=path.relative_to(runs).as_posix(), weights_sha256=files["model.safetensors"],
                manifest_sha256=files["manifest.json"], completed_sha256=checksum(path / "completed.json"),
                normalization_sha256=files.get("normalization.npz"), config_sha256=config_hash,
                split_sha256=split, predictions_sha256=files["val.npz"], order_sha256=receipt["order_sha256"])


def recog_models(runs, results):
    root = runs / BENCH
    data = training(root)
    inventory = [r for r in rows(results / DEV / "model_inventory.csv") if r["task"] == NATIVE_TASK]
    require(not any(r["mode"] in ("diffusion_tactile", "dp_tactile") for r in inventory),
            "recatalog newly available Recog 07 DP-Tactile")
    models = []
    for item in inventory:
        mode, seed = item["mode"], int(item["seed"])
        if mode not in RUNS:
            continue
        vt = mode == MODE
        if vt:
            path = folder(root, seed)
            model_record(root, seed)
            native_weights(path, stats(data, True))
        else:
            path = root / "policy/rgb01" / NATIVE_TASK / f"{mode}_s{seed}"
            verify(path, read(path / "completed.json")["sha256"])
        m = read(path / "manifest.json")
        if not vt:
            require(m["policy"] == mode and m["config"]["steps"] == 8000 and m["config"]["batch"] == 128
                    and m["observation"] == "agentview+wristview RGB 448, joint_pos 9", "wrong RGB source")
            lerobot_weights(path, m, stats(data, False), False)
        model = describe(runs, path, m, "ACT-Tactile" if vt else uni.RGB[mode], digest(m["config"]), SPLIT)
        require(m["task"] == NATIVE_TASK and m["seed"] == seed and m["split_sha256"] == item["split"] == SPLIT
                and m["git"] == item["git"] and m["params"] == int(item["params"])
                and (m["train"], m["val"]) == (20933, 2318) and item["path"] == "runs/"+model["path"]
                and model["weights_sha256"] == item["checkpoint"] and model["config_sha256"] == item["config_sha256"]
                and model["completed_sha256"] == item["completion"] and model["predictions_sha256"] == item["validation"],
                "wrong historical model reference")
        models.append(model)
    return models


def uni_models(runs, results):
    catalog = rows(results / VT / "uni_training.csv")
    _, pairs = uni.development(runs / "univtac_20261223")
    ref = moments(np.concatenate([x[:-1] for _, _, x, _ in pairs[:16]]),
                  np.concatenate([x[1:] for _, _, x, _ in pairs[:16]]))
    models, training_rows = [], []
    for cohort, mode, name, path, _ in uni.jobs(runs, runs / VT):
        if cohort not in ("VT", "RGB"):
            continue
        vt = cohort == "VT"
        m, proof = audit_training(path, uni.TASK, mode, 0, 515, 65, new=vt, stats=ref)
        uni.validation(pairs, path, mode, vt)
        lerobot_weights(path, m, ref, vt)
        item, = [r for r in catalog if r["method"] == name and r["cohort"] == cohort]
        split = m["data"]["split_sha256"] if vt else m["split_sha256"]
        model = describe(runs, path, m, name, proof["config_sha256"], split)
        require(split == uni.SPLIT and all(str(model[k]) == item[k] for k in
                ("path", "weights_sha256", "completed_sha256", "manifest_sha256", "config_sha256",
                 "predictions_sha256", "order_sha256", "seed", "params")), "wrong U1 weight reference")
        models.append(model)
        training_rows.append(proof)
    match_orders(training_rows)
    return models
