"""Matched-development RGB ACT and Diffusion Policy using the local LeRobot checkout.

Training indexes match FM. Diffusion's native two-frame history and action index
n_obs_steps-1 are both honored, including the mask on the first padded past action.
Only the first four predicted actions are compared and executed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from tacmind_features import CAMERAS, H, TASKS, TacMindDataset, check_catalog, stream
from tacmind_rollout import PREFIX, checksum, internal_run, read, require

ARM = ("act", "diffusion")
BATCH = 128
KEYS = tuple("observation.images." + k for k in CAMERAS)
RESNET = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def statistics(x, y):
    def moments(rows):
        a = np.concatenate(rows).astype("d")
        return {"mean": a.mean(0).astype("f"), "std": np.maximum(a.std(0), 1e-6).astype("f")}
    stats = {"observation.state": moments(x), "action": moments(y)}
    for key in KEYS:
        stats[key] = dict(mean=np.asarray([.485, .456, .406], "f")[:, None, None],
                          std=np.asarray([.229, .224, .225], "f")[:, None, None])
    return stats


def network(arm, hw, state_dim, stats=None, *, training=False, device="cuda"):
    from lerobot.configs.types import FeatureType as F, PolicyFeature, NormalizationMode
    features = {"observation.state": PolicyFeature(F.STATE, (state_dim,))}
    features.update({key: PolicyFeature(F.VISUAL, (3, *hw)) for key in KEYS})
    cfg = dict(device=device, input_features=features, output_features={"action": PolicyFeature(F.ACTION, (8,))},
               normalization_mapping={k: NormalizationMode.MEAN_STD for k in ("VISUAL", "STATE", "ACTION")},
               n_action_steps=PREFIX)
    if arm == "act":
        from lerobot.common.policies.act.configuration_act import ACTConfig
        from lerobot.common.policies.act.modeling_act import ACTPolicy
        if training:
            require(checksum(Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth") == RESNET,
                    "incorrect ResNet initialization")
        params = ACTConfig(**cfg, chunk_size=H, temporal_ensemble_coeff=None,
                           pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if training else None)
        net = ACTPolicy(params, dataset_stats=stats)
    else:
        from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
        require(arm == "diffusion", "unknown baseline")
        params = DiffusionConfig(**cfg, n_obs_steps=2, horizon=H, crop_shape=None, crop_is_random=False,
                                 noise_scheduler_type="DDIM", num_train_timesteps=100, num_inference_steps=20,
                                 do_mask_loss_for_padding=True, clip_sample=False, drop_n_last_frames=0)
        net = DiffusionPolicy(params, dataset_stats=stats)
    return net.to(device)


def episode(ds, name):
    from tacloop.datasets.tacmind import _h264_rows
    with ds.open_episode(name) as ep:
        size = len(ep.demo["actions"])
        rows = slice(0, size)
        imgs = np.stack([_h264_rows(ep.demo["obs"][k], slice(0, size-H+1)) for k in CAMERAS], 1)
        return ep.proprio(rows), ep.action(rows), imgs


def offsets(size):
    require(size >= H, "short episode")
    t = np.arange(size-H+1)
    previous = np.maximum(t-1, 0)
    return t, previous, t[:, None] + np.arange(H)


def load_bank(root, task, dev):
    spec = check_catalog(root, task)
    train, val = (spec["split"][k] for k in ("train", "val"))
    names = train + val
    n = sum(spec["frames"][k] for k in ("train", "val")) - (H-1) * len(names)
    reference = root / "policy" / internal_run(task) / task / "vision_s0"
    ds = TacMindDataset(root / "hdf5" / task / "episodes", cam_size=None)
    require(ds.episode_splits()["train"] == tuple(train), "split order")
    catalog = read(root / "hdf5" / task / "collection.json")
    lookup = {str(r["seed"]): r for r in catalog["episodes"]}
    def checked(name):
        row = lookup[name.split("/")[-1]]
        require(checksum(root / "hdf5" / task / row["file"]) == row["sha256"], "changed episode")
        return episode(ds, name)
    label, state, prev, xtr, ytr, ids = [], [], [], [], [], []
    pos = nt = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (x, y, views) in enumerate(stream(pool, checked, names)):
            t, before, index = offsets(len(x))
            require(x.shape == (len(x), 9) and y.shape == (len(x), 8)
                    and views.shape == (len(t), 2, 448, 448, 3), "observation mismatch")
            if not i:
                images = torch.empty((n, *views.shape[1:]), dtype=torch.uint8, device=dev)
            images[pos:pos+len(t)].copy_(torch.from_numpy(views))
            state.append(x[t])
            label.append(y[index])
            prev.append(pos + before)
            pos += len(t)
            if i < len(train):
                nt = pos
                xtr.append(x)
                ytr.append(y)
            else:
                ids.extend((int(names[i].split("/")[-1]), int(j)) for j in t)
            if (i+1) % 20 == 0:
                print("DECODED", i+1, pos, flush=True)
    require(pos == n == nt + len(ids), "miscounted windows")
    targets = np.concatenate(label)
    with np.load(reference / "val.npz") as old:
        np.testing.assert_array_equal(ids, old["ids"])
        np.testing.assert_array_equal(targets[nt:], old["target"])
    return dict(n=n, nt=nt, images=images, state=torch.as_tensor(np.concatenate(state), device=dev),
                target=torch.as_tensor(targets, device=dev), prev=torch.as_tensor(np.concatenate(prev), device=dev),
                stats=statistics(xtr, ytr), ids=np.asarray(ids), split=spec["split_sha256"],
                reference=read(reference / "completed.json")["order_sha256"])


def observation(state, images):
    # Arbitrary batch and optional history dimensions, last four are V,H,W,C.
    return {"observation.state": state, **{k: images[..., i, :, :, :].movedim(-1, -3).float().div_(255)
                                          for i, k in enumerate(KEYS)}}


def batch(bank, arm, idx):
    prev = bank["prev"][idx]
    indices = torch.stack((prev, idx), 1) if arm == "diffusion" else idx
    data = observation(bank["state"][indices], bank["images"][indices])
    data["action"] = bank["target"][idx]
    pad = torch.zeros((len(idx), H), device=idx.device, dtype=torch.bool)
    if arm == "diffusion":
        # At episode start the missing previous command is padded and masked, not shifted into t.
        first = prev == idx
        y = data["action"]
        data["action"] = torch.cat((bank["target"][prev, :1], y[:, :-1]), dim=1)
        pad[:, 0] = first
    data["action_is_pad"] = pad
    return data


@torch.inference_mode()
def predict(net, arm, data):
    net.eval()
    values = net.normalize_inputs({k: v for k, v in data.items() if k.startswith("observation")})
    views = [values[k] for k in KEYS]
    if arm == "act":
        values["observation.images"] = views
        out = net.model(values)[0][:, :PREFIX]
    else:
        values["observation.images"] = torch.stack(views, dim=-4)
        out = net.diffusion.generate_actions(values)
    out = net.unnormalize_outputs({"action": out})["action"]
    require(out.shape[1:] == (PREFIX, 8), "prefix layout")
    return out


def sample_seed(task, scene, t):
    key = f"0/{task}/{scene}/{t}/rgb_dev".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


@torch.inference_mode()
def validate(net, bank, task, arm, folder, dev):
    chunks = []
    for idx in torch.arange(bank["nt"], bank["n"], device=dev).split(64):
        torch.manual_seed(sample_seed(task, *bank["ids"][int(idx[0])-bank["nt"]]))
        chunks.append(predict(net, arm, batch(bank, arm, idx)).cpu().numpy())
    pred = np.concatenate(chunks)
    y = bank["target"][bank["nt"]:, :PREFIX].cpu().numpy()
    require(np.isfinite(pred).all() and pred.shape == y.shape, "bad predictions")
    torch.manual_seed(sample_seed(task, *bank["ids"][0]))
    first = predict(net, arm, batch(bank, arm, torch.tensor([bank["nt"]], device=dev)))[0].cpu().numpy()
    save_arrays(folder / "val.npz", ids=bank["ids"], target=y, native=pred, singleton=first)
    save_json(folder / "eval_val.json", dict(prefix=PREFIX, n=len(y),
              joint_mrad=float(np.sqrt(np.mean((y[..., :7]-pred[..., :7])**2))*1000),
              gripper_rmse=float(np.sqrt(np.mean((y[..., 7]-pred[..., 7])**2)))))


def train(root, out, task, arm, steps):
    from safetensors.torch import save_model
    from diffusers.optimization import get_cosine_schedule_with_warmup
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda:0")
    bank = load_bank(root, task, dev)
    folder = out / task / (arm + "_s0")
    folder.mkdir(parents=True, exist_ok=False)
    net = network(arm, (448, 448), 9, bank["stats"], training=True)
    cfg = net.config
    dp = arm == "diffusion"
    optim = torch.optim.AdamW(net.get_optim_params(), lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay,
                             betas=cfg.optimizer_betas if dp else (.9, .999), fused=True)
    if dp:
        sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=500, num_training_steps=steps)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
    info = dict(task=task, seed=0, policy=arm, git=os.environ["CASR_GIT_REVISION"],
                source=checksum(__file__), archive=os.environ["CASR_ARCHIVE"], lerobot=checksum(inspect.getfile(type(net))),
                split_sha256=bank["split"], train=bank["nt"], val=len(bank["ids"]),
                params=sum(p.numel() for p in net.parameters()), device=torch.cuda.get_device_name(dev),
                pretrained=None if dp else RESNET, observation="agentview+wristview RGB 448, joint_pos 9",
                config=dict(batch=BATCH, steps=steps, action_offset=0, n_obs_steps=cfg.n_obs_steps,
                            horizon=H, prefix=PREFIX, lr=cfg.optimizer_lr, precision="bf16", seed=0,
                            sampling="DDIM20" if dp else "zero latent", temporal_ensemble=False,
                            ema="min(0.9999,1-(1+n)^-0.75)" if dp else None),
                scope="matched development budget. No augmentations. No official test rows.")
    save_json(folder / "manifest.json", info)
    cfg.save_pretrained(folder)
    start = time.monotonic()
    generator = torch.Generator(device=dev).manual_seed(1000)
    order = hashlib.sha256()
    net.train()
    with (folder / "progress.jsonl").open("x") as log:
        for step in range(1, steps+1):
            idx = torch.randint(bank["nt"], (BATCH,), generator=generator, device=dev)
            order.update(idx.cpu().numpy().astype("<i8").tobytes())
            data = batch(bank, arm, idx)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = net(data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
            optim.step()
            if dp:
                sched.step()
                with torch.no_grad():
                    decay = min(.9999, 1-step**(-.75))
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1-decay)
            if step in (1, 10, steps) or step % 250 == 0:
                entry = dict(step=step, loss=float(loss.detach()), seconds=round(time.monotonic()-start, 2),
                             peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                print(json.dumps(entry, allow_nan=False), file=log, flush=True)
                print(entry, flush=True)
    if steps == 8000:
        require(order.hexdigest() == bank["reference"], "different train windows")
    model = ema if dp else net
    save_model(model, str(folder / "model.safetensors"))
    validate(model, bank, task, arm, folder, dev)
    record = dict(steps=steps, order_sha256=order.hexdigest(), seconds=time.monotonic()-start,
                  sha256={f.name: checksum(f) for f in folder.iterdir() if f.is_file()})
    save_json(folder / "completed.json", record)
    print("FINISHED", task, arm, steps, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--policy", choices=ARM, required=True)
    p.add_argument("--steps", type=int, choices=[10, 8000], default=8000)
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    train(args.root, args.out, args.task, args.policy, args.steps)
