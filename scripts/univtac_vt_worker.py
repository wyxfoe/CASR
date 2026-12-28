"""H200 worker for the two external VT policies. Receives no environment state or labels."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from casr_stdio import Channel
from openvitac_transfer import receive, send
from tacmind_rollout import read, require
from train_univtac_vt import example, load_bank, online, sample_seed
from uni_eval_protocol import binary, match
from univtac_vt_data import ARMS, EXEC, H, NTRAIN, NVAL, ORDER, TASK, executed, start
from univtac_vt_protocol import CASES, cases_for, check_packet, lookup, peer, seed_for, sha_array
from vt_baselines.common import KEYS, digest
from vt_baselines.models import block, reload_model


def check_checkpoint(folder, arm, bank):
    meta, stamp = read(folder / "manifest.json"), read(folder / "completed.json")
    config = meta["config"]
    require(stamp["steps"] == 8000 and stamp["order_sha256"] == meta["order_sha256"] == ORDER and
            meta["task"] == TASK and meta["policy"] == arm and meta["seed"] == 0 and
            (meta["train"], meta["val"]) == (NTRAIN, NVAL) and meta["data"] == bank["meta"] and
            meta["data_sha256"] == digest(bank["meta"]) and config["prefix"] == EXEC and
            config["prefix_start"] == start(arm) and config["state_dim"] == 8 and
            config["label_offsets"] == list(range(1-start(arm), H+1-start(arm))) and
            config["n_obs_steps"] == 1+start(arm) and config["action_offset"] == 1,
            "wrong trained model, timing, order, cache, or preprocessing")
    evidence = read(folder / "preflight.json")["evidence"]
    for k in KEYS:
        row = evidence["streams"][k]
        require(all(row[field] > 0 for field in ("input_var", "feature_var", "feature_grad_l2", "param_grad_l2")),
                "missing training dependency for " + k)
    return stamp["sha256"]["model.safetensors"]


def check_stats(net, bank):
    for module, keys in [(net.normalize_inputs, ("observation.state", *KEYS)),
                         (net.normalize_targets, ("action",)), (net.unnormalize_outputs, ("action",))]:
        for k in keys:
            norm = getattr(module, "buffer_" + k.replace(".", "_"))
            for stat in ("mean", "std"):
                np.testing.assert_array_equal(norm[stat].detach().cpu().numpy(), bank["stats"][k][stat])


@torch.inference_mode()
def predict(net, arm, weight, scene, t, raw, images, dev):
    """Capture exactly what each image encoder received, with no extra model calls."""
    rng = sample_seed(TASK, scene, t)
    require(rng == seed_for(scene, t), "deployment RNG drift")
    torch.manual_seed(rng)
    data = online(arm, raw, images, dev)
    normal, views, features = [], [], []

    def observe(module, args, result):
        if arm == "act":
            views.append(args[0].pixels)
            features.append(result["feature_map"])
        else:
            # LeRobot flattens batch, history and camera in this order.
            views.append(args[0])
            features.append(result)

    enc = net.model.backbone if arm == "act" else net.diffusion.rgb_encoder
    with ExitStack() as hooks:
        hooks.enter_context(enc.register_forward_hook(observe))
        hooks.enter_context(net.normalize_inputs.register_forward_hook(lambda m, a, out: normal.append(out)))
        torch.cuda.synchronize(dev)
        tic = time.perf_counter()
        output = block(net, arm, data)
        torch.cuda.synchronize(dev)
        ms = (time.perf_counter()-tic)*1000
    require(len(views) == (4 if arm == "act" else 1) and len(normal) == 1, "wrong encoder calls")
    values = normal[0]
    enc_inputs = torch.cat(views, dim=0).reshape(len(raw), 4, 3, 256, 256)
    require(torch.equal(enc_inputs, torch.stack([values[k].reshape(-1, 3, 256, 256) for k in KEYS], 1)),
            "encoder camera order differs from the normalized observations")
    fv = torch.cat(features, dim=0).float().reshape(len(raw), 4, -1).var(-1, unbiased=False)
    received = enc_inputs.cpu().numpy()
    return dict(weight=binary(weight), raw_sha=sha_array(raw), images_sha=sha_array(images),
                lut=lookup(images, received), normalized_sha=sha_array(received),
                normalized_state=values["observation.state"].reshape(-1, 8).cpu().numpy(),
                features_var=fv.cpu().numpy(), block=output[0].cpu().numpy(), compute_ms=ms, rng=rng)


def load(folder, arm, bank, dev):
    weight = check_checkpoint(folder, arm, bank)
    net = reload_model(folder, dev)
    check_stats(net, bank)
    diffs = []
    with np.load(folder / "val.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], bank["ids"][NTRAIN:])
        np.testing.assert_array_equal(z["target"], bank["target"][NTRAIN:].cpu().numpy())
        np.testing.assert_array_equal(z["native"], executed(z["predicted"], arm))
        for i in (0, 1, 8):
            scene, t = map(int, z["ids"][i])
            require(start(arm) == int(z["prefix_start"]) and t == i and scene == 83, "wrong preflight key")
            answer = predict(net, arm, weight, scene, t, **example(bank, arm, i+NTRAIN), dev=dev)
            require(answer["rng"] == z["noise_seed"][i] and (answer["features_var"] > 0).all(),
                    "missing real-sample forward evidence")
            np.testing.assert_allclose(answer["block"], z["predicted"][i], rtol=1e-4, atol=1e-5)
            diffs.append(float(abs(answer["block"]-z["predicted"][i]).max()))
    print("VERIFIED", arm, weight, "first, adjacent and second plan", diffs, flush=True)
    return net, weight, diffs


def serve(ch, cases, peer_id, policies, dev):
    arms = list(policies)
    send(ch, **peer_id, modes=np.array([ARMS.index(a) for a in arms], "i8"),
         weights=np.stack([binary(policies[a][1]) for a in arms]),
         checks=np.array([policies[a][2] for a in arms]))
    calls = 0
    for case in cases:
        scene, arm = CASES[case]
        net, weight, _ = policies[arm]
        i = 0
        while True:
            d = receive(ch)
            if "end" in d:
                require(0 < i <= 38, "missing episode")
                match(d, dict(end=np.array([ARMS.index(arm), scene, i], "i8")))
                send(ch, **d)
                break
            t = i * EXEC
            check_packet(d, case, t)
            reply = predict(net, arm, weight, scene, t, d["raw"], d["images"], dev)
            send(ch, key=d["key"], **reply)
            print(json.dumps(dict(case=case, t=t, rng=reply["rng"], ms=reply["compute_ms"],
                              marker_var=reply["features_var"][:, 2:].tolist())), flush=True)
            calls += 1
            i += 1
    match(receive(ch), {})
    send(ch, **peer_id, calls=calls)
    print("COMPLETE", cases, calls, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--archive", required=True, help="deployment source tar SHA-256")
    p.add_argument("--cases", nargs="+", default=["all"])
    p.add_argument("--check", action="store_true", help="read validation keys only, no simulator or connection")
    args = p.parse_args()
    cases = cases_for(args.cases)
    peer_id = peer(args.archive, cases)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    bank = load_bank(args.cache, dev)
    policies = {a: load(args.models / TASK / (a + "_s0"), a, bank, dev)
                for a in ARMS if any(CASES[k][1] == a for k in cases)}
    print("READY", TASK, cases, args.archive, flush=True)
    if not args.check:
        serve(Channel(timeout=2400), cases, peer_id, policies, dev)


if __name__ == "__main__":
    main()
