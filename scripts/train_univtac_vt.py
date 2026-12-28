"""UniVTAC VT baselines. Use only clean51's canonical 515 + 65 windows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tacmind_rollout import checksum, require
from train_rgb_baseline import sample_seed
from univtac_vt_data import (ARMS, EXEC, H, NTRAIN, NVAL, ORDER, RECIPE, TASK, cached,
                             executed, physical, save, scale, start)
from vt_baselines.common import KEYS, fit, observation, statistics
from vt_baselines.models import block


def load_bank(cache, dev):
    data, meta = cached(cache)
    require([k.rsplit(".", 1)[-1] for k in KEYS] == RECIPE["image_order"], "changed camera order")
    # Use all one-step training pairs once, not the repeated labels from overlapping chunks.
    stats = statistics(data["xtrain"], data["ytrain"])
    arrays = {k: torch.as_tensor(data[k], device=dev) for k in ("images", "prev", "state", "target")}
    return dict(**arrays, ids=data["ids"], raw=data["raw"], nt=NTRAIN, n=NTRAIN+NVAL,
                stats=stats, reference=ORDER, meta=dict(cache_sha256=checksum(cache / "manifest.json"),
                adapter=checksum(__file__), **meta))


def batch(bank, arm, idx):
    prev = bank["prev"][idx]
    dp = start(arm) == 1
    at = torch.stack([prev, idx], 1) if dp else idx
    inputs = observation(bank["state"][at], bank["images"][at])
    y = bank["target"][idx]
    mask = torch.zeros((len(idx), H), dtype=torch.bool, device=idx.device)
    if dp:
        # Slot 0 is the target from the previous observation, i.e. q[t].
        # The first window's padded past action is masked exactly as in native RGB.
        y = torch.cat((bank["target"][prev, :1], y[:, :-1]), 1)
        mask[:, 0] = prev == idx
    return {**inputs, "action": y, "action_is_pad": mask}


def online(arm, raw, images, dev):
    count = start(arm) + 1
    require(raw.shape == (count, 8) and raw.dtype == np.float32 and
            images.shape == (count, 4, 256, 256, 3) and images.dtype == np.uint8, "bad VT history")
    x, v = scale(raw), images
    if arm == "diffusion":
        x, v = x[None], v[None]
    return observation(torch.as_tensor(x, device=dev), torch.as_tensor(v, device=dev))


def example(bank, arm, i):
    """Extract exactly the raw packet that the model would receive at this observation."""
    ix = [int(bank["prev"][i]), i] if start(arm) else [i]
    return dict(raw=bank["raw"][ix], images=bank["images"][ix].cpu().numpy())


def check_adapter(bank, arm, dev):
    """Pre-update sensor consistency and label alignment at all 18 resets and adjacent frames."""
    starts = np.flatnonzero(bank["ids"][:, 1] == 0)
    require(len(starts) == 18 and starts[16] == NTRAIN, "wrong episode breaks")
    for pos in starts:
        for rel in (0, 1, EXEC):
            i = int(pos + rel)
            data = batch(bank, arm, torch.tensor([i], device=dev))
            deployed = online(arm, **example(bank, arm, i), dev=dev)
            for key in ("observation.state", *KEYS):
                require(torch.equal(data[key], deployed[key]), "mismatched online preprocessing " + key)
            active = data["action"][0, start(arm):]
            require(torch.equal(active, bank["target"][i, :len(active)]) and
                    data["action_is_pad"].sum().item() == int(start(arm) and not rel),
                    "future action offset")
            if start(arm) and rel:
                require(torch.equal(data["action"][0, 0], bank["state"][i]), "invalid past target")
            target = physical(data["action"].cpu().numpy())
            expected = physical(bank["target"][i:i+1].cpu().numpy())[:, :EXEC]
            np.testing.assert_array_equal(executed(target, arm), expected)
    print("ADAPTER OK", arm, "18 episodes x 3 boundaries. Includes observation, prefix, mask, scale.", flush=True)


@torch.inference_mode()
def validate(net, bank, arm, folder, dev):
    net.eval()
    ids = bank["ids"][NTRAIN:]
    seeds = np.array([sample_seed(TASK, scene, t) for scene, t in ids], "i8")
    outputs, actions, masks = [], [], []
    # Match deployment batch size and use one deterministic native inference per validation key.
    for i, rng in enumerate(seeds, NTRAIN):
        data = batch(bank, arm, torch.tensor([i], device=dev))
        torch.manual_seed(int(rng))
        out = block(net, arm, data)
        outputs.append(out[0].cpu().numpy())
        actions.append(data["action"][0].cpu().numpy())
        masks.append(data["action_is_pad"][0].cpu().numpy())
    predicted = np.stack(outputs)
    target = bank["target"][NTRAIN:].cpu().numpy()
    native = executed(predicted, arm)
    require(predicted.shape == target.shape == (NVAL, H, 8) and
            np.isfinite(predicted).all() and native.shape == (NVAL, EXEC, 8), "invalid validation outputs")
    training_target = np.stack(actions)
    np.testing.assert_array_equal(executed(training_target, arm), target[:, :EXEC])
    with (folder / "val.npz").open("xb") as f:
        np.savez(f, ids=ids, target=target, predicted=predicted, native=native, noise_seed=seeds,
                 prefix_start=start(arm), training_target=training_target, pad=np.stack(masks))
    delta = native.astype(np.float64) - target[:, :EXEC]
    save(folder / "eval_val.json", dict(n=NVAL, prefix=EXEC, prefix_start=start(arm),
         horizon=H, label="q[t+1:t+9] executed prefix", all_future_slots=H-start(arm),
         joint_mrad=float(np.sqrt(np.mean(delta[..., :7]**2))*1000),
         gripper_rmse=float(np.sqrt(np.mean(delta[..., 7]**2))),
         gripper_rmse_m=float(np.sqrt(np.mean(delta[..., 7]**2))*.04)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=[TASK])
    parser.add_argument("--policy", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int, choices=[0])
    parser.add_argument("--phase", required=True, choices=["check", "train", "validate"])
    args = parser.parse_args()
    dev = torch.device("cuda:0")
    bank = load_bank(args.cache, dev)
    check_adapter(bank, args.policy, dev)
    fit(bank=bank, batch=batch, validate=validate, out=args.out, task=args.task, arm=args.policy,
        seed=args.seed, phase=args.phase)


if __name__ == "__main__":
    main()
