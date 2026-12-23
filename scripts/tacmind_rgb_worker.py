"""LeRobot RGB-only development worker, receives sensor samples over the two authenticated pipes."""
import argparse
import inspect
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model

from casr_stdio import Channel
from train_rgb_baseline import ARM, network, observation, predict, sample_seed
from tacmind_rollout import CAMERAS, PREFIX, SEEDS, TASKS, checksum, read, receive, require, send, valid_request


def restore(root, task, arm, group):
    folder = root / "policy" / group / task / (arm + "_s0")
    stamp = read(folder / "completed.json")
    for key in ("model.safetensors", "manifest.json", "val.npz", "config.json"):
        require(checksum(folder/key) == stamp["sha256"][key], "changed baseline")
    info = read(folder / "manifest.json")
    require(stamp["steps"] == 8000 and info["task"] == task and info["policy"] == arm and info["seed"] == 0
            and info["source"] == checksum(Path(__file__).with_name("train_rgb_baseline.py"))
            and info["split_sha256"] == read(root/"hdf5"/task/"verified.json")["split_sha256"],
            "training contract mismatch")
    net = network(arm, (448,448), 9)
    require(info["lerobot"] == checksum(inspect.getfile(type(net))), "LeRobot version mismatch")
    load_model(net, str(folder / "model.safetensors"), strict=True)
    with np.load(folder / "val.npz") as z:
        key = z["ids"][0].tolist()
        reference = z["singleton"]
    return net.eval(), stamp["sha256"]["model.safetensors"], key, reference


@torch.inference_mode()
def serve(root, task, arm, group):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    net, digest, key, expected = restore(root, task, arm, group)
    ch = Channel()
    send(ch, digest=np.frombuffer(bytes.fromhex(digest),dtype="u1"), task=TASKS.index(task))
    calls = 0
    last = None
    checked = False
    while True:
        packet = receive(ch)
        if not packet:
            break
        seed, t = map(int, packet.pop("key"))
        if checked:
            require(valid_request(root,task,seed,t) and
                    ((t == 0 and seed == (SEEDS[0] if last is None else last[0]+1))
                     or (last is not None and (seed,t) == (last[0],last[1]+PREFIX))),
                    "out-of-order or non-development request")
            last = (seed,t)
            calls += 1
        else:
            require([seed,t] == key and not t, "wrong reference")
        obs = (2,) if arm == "diffusion" and t else ()
        state = packet.pop("state")
        views = np.stack([packet[k] for k in CAMERAS], axis=-4)
        require(state.shape == obs+(9,) and views.shape == obs+(2,448,448,3)
                and np.isfinite(state).all() and views.dtype == np.uint8, "bad packet")
        if arm == "diffusion" and not obs:
            state, views = (np.stack([x,x]) for x in (state,views))
        batch = observation(torch.as_tensor(state.copy()[None],device="cuda"),
                            torch.as_tensor(views[None],device="cuda"))
        torch.manual_seed(sample_seed(task,seed,t))
        target = predict(net, arm, batch)[0].cpu().numpy()
        require(np.isfinite(target).all(), "nonfinite output")
        if not checked:
            np.testing.assert_allclose(target, expected, rtol=1e-5, atol=2e-5)
            checked = True
            print("PREFLIGHT", task, arm, digest, float(abs(target-expected).max()), flush=True)
        send(ch,target=target)
    require(checked, "no validation frame")
    send(ch,replans=calls)
    print("COMPLETED", task, arm, calls, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--policy", choices=ARM, required=True)
    p.add_argument("--group", required=True)
    args = p.parse_args()
    serve(args.root,args.task,args.policy,args.group)
